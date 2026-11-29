"""Database access for retrieval: candidate search and chunk loading.

Every query is limited to one owner and to sources whose ingestion is COMPLETED.
PostgreSQL uses full-text search and pgvector. SQLite (tests and local experiments only) uses a
small BM25 and cosine implementation in Python, so its keyword results are not identical to
PostgreSQL's (no stemming there).
"""
import math
import re
import uuid
from collections import Counter
from collections.abc import Sequence
from typing import Any

from sqlalchemy import Select, and_, select, text
from sqlalchemy.orm import Session

from app.db.enums import IngestionStatus, SourceType
from app.db.models import DocumentChunk, Source
from app.retrieval.types import Candidate, RetrievedChunk

STOPWORDS = frozenset(
    "a an and are as at be by can could do does for from how i in into is it of on or "
    "should that the to was we what when which why with you my our your".split()
)
_SPLIT = re.compile(r"[\s.,;:!?\"'()\[\]{}<>।|/\\-]+")  # keeps Devanagari words whole
K1 = 1.2
B = 0.75


def tokenize(value: str) -> list[str]:
    return [token for token in _SPLIT.split(value.lower()) if token]


_WEBSEARCH_OPERATORS = re.compile(r'"|(?:^|\s)-\S|\bor\b', re.IGNORECASE)


def relax_query(query: str) -> str:
    """Turn a plain-language question into an OR query for PostgreSQL.

    websearch_to_tsquery() ANDs every word, so a long question matches nothing unless a chunk
    contains all of them. Quoted phrases, -exclusions and an explicit "or" are left untouched.
    """
    if _WEBSEARCH_OPERATORS.search(query):
        return query
    terms = [term for term in tokenize(query) if term not in STOPWORDS]
    if not terms:
        return query
    return " or ".join(terms)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _vector_literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(format(float(x), ".8g") for x in vector) + "]"


def _type_filter(source_types: Sequence[SourceType] | None, params: dict[str, Any]) -> str:
    """SQL fragment for an optional source-type filter. Only generated keys go into the SQL text."""
    if not source_types:
        return ""
    names: list[str] = []
    for index, source_type in enumerate(source_types):
        key = f"type{index}"
        params[key] = source_type.value
        names.append(f":{key}")
    return f" AND s.source_type IN ({', '.join(names)})"


class ChunkRepository:
    def __init__(self, session: Session) -> None:
        self.session = session
        self.is_postgres = session.get_bind().dialect.name == "postgresql"

    # ---------------------------------------------------------------- keyword search
    def lexical(
        self,
        owner_id: uuid.UUID,
        query: str,
        limit: int,
        source_types: Sequence[SourceType] | None = None,
    ) -> list[Candidate]:
        if self.is_postgres:
            return self._lexical_postgres(owner_id, query, limit, source_types)
        return self._lexical_python(owner_id, query, limit, source_types)

    def _lexical_postgres(
        self,
        owner_id: uuid.UUID,
        query: str,
        limit: int,
        source_types: Sequence[SourceType] | None,
    ) -> list[Candidate]:
        params: dict[str, Any] = {"owner": owner_id, "q": relax_query(query), "limit": limit}
        sql = (
            "WITH q AS (SELECT websearch_to_tsquery('english', :q) AS tsq) "
            "SELECT c.id, ts_rank_cd(c.search_vector, q.tsq) AS score "
            "FROM document_chunks c "
            "JOIN sources s ON s.id = c.source_id AND s.owner_id = c.owner_id "
            "CROSS JOIN q "
            "WHERE c.owner_id = :owner AND s.status = 'completed' "
            "AND c.search_vector @@ q.tsq"
            + _type_filter(source_types, params)
            + " ORDER BY score DESC, c.id LIMIT :limit"
        )
        rows = self.session.execute(text(sql), params).all()
        return [Candidate(row[0], float(row[1])) for row in rows]

    def _lexical_python(
        self,
        owner_id: uuid.UUID,
        query: str,
        limit: int,
        source_types: Sequence[SourceType] | None,
    ) -> list[Candidate]:
        unique = {term for term in tokenize(query) if term not in STOPWORDS}
        if not unique:
            return []
        rows = self.session.execute(
            self._scoped([DocumentChunk.id, DocumentChunk.content], owner_id, source_types)
        ).all()
        if not rows:
            return []
        documents = []
        for chunk_id, content in rows:
            tokens = tokenize(content)
            documents.append((chunk_id, Counter(tokens), len(tokens)))
        average = sum(length for _, _, length in documents) / len(documents) or 1.0
        doc_freq = {
            term: sum(1 for _, counts, _ in documents if term in counts) for term in unique
        }
        scored: list[Candidate] = []
        for chunk_id, counts, length in documents:
            score = 0.0
            for term in unique:
                freq = counts.get(term, 0)
                if not freq:
                    continue
                idf = math.log(1 + (len(documents) - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
                score += idf * (freq * (K1 + 1)) / (freq + K1 * (1 - B + B * length / average))
            if score > 0:
                scored.append(Candidate(chunk_id, score))
        scored.sort(key=lambda c: (-c.score, str(c.chunk_id)))
        return scored[:limit]

    # ------------------------------------------------------------------ vector search
    def semantic(
        self,
        owner_id: uuid.UUID,
        vector: Sequence[float],
        model_id: str,
        limit: int,
        source_types: Sequence[SourceType] | None = None,
    ) -> list[Candidate]:
        """Nearest chunks by cosine similarity. Only chunks embedded by `model_id` are compared."""
        if self.is_postgres:
            params: dict[str, Any] = {
                "owner": owner_id,
                "v": _vector_literal(vector),
                "model": model_id,
                "limit": limit,
            }
            sql = (
                "SELECT c.id, c.embedding <=> CAST(:v AS vector) AS distance "
                "FROM document_chunks c "
                "JOIN sources s ON s.id = c.source_id AND s.owner_id = c.owner_id "
                "WHERE c.owner_id = :owner AND s.status = 'completed' "
                "AND c.embedding IS NOT NULL AND c.embedding_model = :model"
                + _type_filter(source_types, params)
                + " ORDER BY c.embedding <=> CAST(:v AS vector) LIMIT :limit"
            )
            rows = self.session.execute(text(sql), params).all()
            return [Candidate(row[0], 1.0 - float(row[1])) for row in rows]
        rows = self.session.execute(
            self._scoped([DocumentChunk.id, DocumentChunk.embedding], owner_id, source_types).where(
                DocumentChunk.embedding_model == model_id, DocumentChunk.embedding.is_not(None)
            )
        ).all()
        scored = [
            Candidate(chunk_id, _cosine(vector, embedding))
            for chunk_id, embedding in rows
            if embedding is not None
        ]
        scored.sort(key=lambda c: (-c.score, str(c.chunk_id)))
        return scored[:limit]

    # ------------------------------------------------------------------ chunk loading
    def load_chunks(
        self, owner_id: uuid.UUID, chunk_ids: Sequence[uuid.UUID]
    ) -> dict[uuid.UUID, RetrievedChunk]:
        """Chunks with their source details. Anything not owned or not completed is simply absent."""
        if not chunk_ids:
            return {}
        columns = [
            DocumentChunk.id,
            DocumentChunk.source_id,
            Source.title,
            Source.source_type,
            DocumentChunk.sequence,
            DocumentChunk.content,
            DocumentChunk.content_hash,
            DocumentChunk.page_number,
            DocumentChunk.section_heading,
            DocumentChunk.char_start,
            DocumentChunk.char_end,
        ]
        rows = self.session.execute(
            self._scoped(columns, owner_id, None).where(DocumentChunk.id.in_(list(chunk_ids)))
        ).all()
        return {
            row.id: RetrievedChunk(
                chunk_id=row.id,
                source_id=row.source_id,
                source_title=row.title,
                source_type=row.source_type,
                sequence=row.sequence,
                content=row.content,
                content_hash=row.content_hash,
                page_number=row.page_number,
                section_heading=row.section_heading,
                char_start=row.char_start,
                char_end=row.char_end,
            )
            for row in rows
        }

    # ---------------------------------------------------------------------- internals
    @staticmethod
    def _scoped(
        columns: Sequence[Any], owner_id: uuid.UUID, source_types: Sequence[SourceType] | None
    ) -> Select[Any]:
        stmt = (
            select(*columns)
            .select_from(DocumentChunk)
            .join(
                Source,
                and_(Source.id == DocumentChunk.source_id, Source.owner_id == DocumentChunk.owner_id),
            )
            .where(
                DocumentChunk.owner_id == owner_id,
                Source.status == IngestionStatus.COMPLETED,
            )
        )
        if source_types:
            stmt = stmt.where(Source.source_type.in_(list(source_types)))
        return stmt