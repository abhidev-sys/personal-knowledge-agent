"""Pick the memories relevant to a question. Only ACTIVE memories of the caller are ever considered.

Relevance: the share of the question's content words found in the memory's statement and scope.
A preference like "The user prefers concise answers" is relevant to almost any question, so
general memories (no scope) are included only when the question is about how to answer.
"""
import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.answering.terms import content_terms, split_matches, vocabulary
from app.core.config import Settings
from app.db.enums import MemoryStatus, MemoryType
from app.db.models import Memory

ANSWER_STYLE_TERMS = frozenset({"answer", "answers", "explain", "concise", "detailed", "format", "style"})


@dataclass(frozen=True)
class RelevantMemory:
    memory_id: uuid.UUID
    memory_type: MemoryType
    statement: str
    scope: str | None
    relevance: float


def relevant_memories(
    session: Session,
    settings: Settings,
    owner_id: uuid.UUID,
    question: str,
    *,
    limit: int | None = None,
) -> list[RelevantMemory]:
    limit = settings.memory_max_in_answer if limit is None else limit
    if limit <= 0:
        return []
    terms = content_terms(question)
    if not terms:
        return []
    active = session.scalars(
        select(Memory).where(Memory.owner_id == owner_id, Memory.status == MemoryStatus.ACTIVE)
    ).all()
    question_is_about_style = bool(ANSWER_STYLE_TERMS & set(terms))

    scored: list[RelevantMemory] = []
    for memory in active:
        text = f"{memory.statement} {memory.scope or ''}"
        vocab = vocabulary(text)
        matched, _ = split_matches(terms, vocab)
        relevance = len(matched) / len(terms)
        if memory.scope is None and memory.memory_type is MemoryType.PREFERENCE and question_is_about_style:
            relevance = max(relevance, settings.memory_min_relevance)
        if relevance < settings.memory_min_relevance:
            continue
        scored.append(
            RelevantMemory(
                memory_id=memory.id,
                memory_type=memory.memory_type,
                statement=memory.statement,
                scope=memory.scope,
                relevance=round(relevance, 3),
            )
        )
    scored.sort(key=lambda m: (-m.relevance, str(m.memory_id)))
    return scored[:limit]