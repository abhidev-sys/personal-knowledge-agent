"""Hybrid search: keyword + semantic candidates, fused, loaded and (optionally) reranked."""
import logging
import time
import uuid
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import InvalidInputError, ProviderUnavailableError
from app.db.enums import SourceType
from app.ingestion.text import normalize_text
from app.providers.embeddings import EmbeddingProvider, embed_in_batches
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.repository import ChunkRepository
from app.retrieval.types import (
    Candidate,
    RetrievedChunk,
    SearchMode,
    SearchResponse,
)

log = logging.getLogger("pka.retrieval")

MAX_LIMIT = 50
LEXICAL_ONLY_WARNING = (
    "Semantic search was unavailable, so only keyword matching was used for this search."
)


class Reranker(Protocol):
    """Optional second stage. Receives results best first and returns them re-ordered."""

    def rerank(self, query: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


class SearchService:
    def __init__(
        self,
        session: Session,
        settings: Settings,
        *,
        embedder: EmbeddingProvider | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.reranker = reranker
        self.repo = ChunkRepository(session)

    def search(
        self,
        owner_id: uuid.UUID,
        query: str,
        *,
        mode: SearchMode = SearchMode.HYBRID,
        limit: int = 10,
        source_types: Sequence[SourceType] | None = None,
    ) -> SearchResponse:
        started = time.perf_counter()
        cleaned = self._clean_query(query)
        limit = max(1, min(limit, MAX_LIMIT))
        pool = max(self.settings.retrieval_candidates, limit)
        warnings: list[str] = []
        timings: dict[str, float] = {}
        lexical: list[Candidate] = []
        semantic: list[Candidate] = []
        mode_used = mode

        if mode in (SearchMode.HYBRID, SearchMode.LEXICAL):
            stage = time.perf_counter()
            lexical = self.repo.lexical(owner_id, cleaned, pool, source_types)
            timings["lexical"] = _ms(stage)

        if mode in (SearchMode.HYBRID, SearchMode.SEMANTIC):
            stage = time.perf_counter()
            vector = self._embed_query(cleaned)
            timings["embed_query"] = _ms(stage)
            if vector is None or self.embedder is None:
                if mode is SearchMode.SEMANTIC:
                    raise ProviderUnavailableError(
                        "Semantic search is unavailable: no embedding model could be used."
                    )
                warnings.append(LEXICAL_ONLY_WARNING)
                mode_used = SearchMode.LEXICAL
            else:
                stage = time.perf_counter()
                semantic = self.repo.semantic(
                    owner_id, vector, self.embedder.model_id, pool, source_types
                )
                timings["semantic"] = _ms(stage)

        fused = reciprocal_rank_fusion(
            {"lexical": lexical, "semantic": semantic}, k=self.settings.retrieval_rrf_k
        )[:limit]
        stage = time.perf_counter()
        loaded = self.repo.load_chunks(owner_id, [item.chunk_id for item in fused])
        timings["load"] = _ms(stage)

        results: list[RetrievedChunk] = []
        for item in fused:
            base = loaded.get(item.chunk_id)
            if base is None:  # removed or no longer completed since the search ran
                continue
            results.append(
                replace(
                    base,
                    fused_score=item.fused_score,
                    lexical_rank=item.lexical_rank,
                    semantic_rank=item.semantic_rank,
                    lexical_score=item.lexical_score,
                    semantic_score=item.semantic_score,
                )
            )
        if self.reranker is not None and results:
            stage = time.perf_counter()
            results = self.reranker.rerank(cleaned, results)
            timings["rerank"] = _ms(stage)
        timings["total"] = _ms(started)

        # Counts and timings only: the query text itself is never logged.
        log.info(
            "search",
            extra={
                "ctx": {
                    "mode": mode_used.value,
                    "results": len(results),
                    "lexical_candidates": len(lexical),
                    "semantic_candidates": len(semantic),
                    "total_ms": timings["total"],
                }
            },
        )
        return SearchResponse(
            results=results,
            mode_requested=mode,
            mode_used=mode_used,
            warnings=warnings,
            candidate_counts={"lexical": len(lexical), "semantic": len(semantic)},
            timings_ms=timings,
        )

    # ---------------------------------------------------------------------- internals
    def _clean_query(self, query: str) -> str:
        cleaned = " ".join(normalize_text(query or "").split())
        if not cleaned:
            raise InvalidInputError("The search query is empty.")
        if len(cleaned) > self.settings.search_query_max_chars:
            raise InvalidInputError(
                f"The search query is longer than {self.settings.search_query_max_chars} characters."
            )
        return cleaned

    def _embed_query(self, query: str) -> list[float] | None:
        if self.embedder is None:
            return None
        try:
            return embed_in_batches(self.embedder, [query], 1)[0]
        except Exception as exc:  # provider down, wrong dimension, ...
            log.warning("query_embedding_failed", extra={"ctx": {"error_type": type(exc).__name__}})
            return None


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 1)