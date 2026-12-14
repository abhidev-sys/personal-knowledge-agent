"""Find candidate 'related_to' links between sources. Pure logic: no database, no model.

score = 0.6 * Jaccard(content terms) + 0.4 * Jaccard(named entities)

A pair is a candidate when score >= threshold AND they share at least `min_shared_terms` content
words. Candidates are SUGGESTIONS: nothing is stored or shown as confirmed until the user accepts.
"""
import itertools
import re
import uuid
from dataclasses import dataclass

from app.answering.terms import content_terms

TERM_WEIGHT = 0.6
ENTITY_WEIGHT = 0.4
DEFAULT_THRESHOLD = 0.25
DEFAULT_MIN_SHARED_TERMS = 3
MAX_TERMS_PER_SOURCE = 300
MIN_ENTITY_CHARS = 3

# Capitalized words, multi-word names ("Ada Lovelace") and acronyms ("RAG", "PKA").
_ENTITY = re.compile(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*\b|\b[A-Z]{2,}\b")


@dataclass(frozen=True)
class SourceProfile:
    source_id: uuid.UUID
    title: str
    terms: frozenset[str]
    entities: frozenset[str]


@dataclass(frozen=True)
class RelationCandidate:
    source_a: uuid.UUID
    source_b: uuid.UUID
    kind: str  # always "related_to" in this phase
    score: float
    shared_terms: tuple[str, ...]
    shared_entities: tuple[str, ...]


def build_profile(source_id: uuid.UUID, title: str, text: str) -> SourceProfile:
    terms = frozenset(content_terms(text)[:MAX_TERMS_PER_SOURCE])
    entities = frozenset(
        match.lower() for match in _ENTITY.findall(text or "") if len(match) >= MIN_ENTITY_CHARS
    )
    return SourceProfile(source_id=source_id, title=title, terms=terms, entities=entities)


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def score_pair(a: SourceProfile, b: SourceProfile) -> float:
    return round(
        TERM_WEIGHT * jaccard(a.terms, b.terms) + ENTITY_WEIGHT * jaccard(a.entities, b.entities),
        4,
    )


def find_candidates(
    profiles: list[SourceProfile],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    min_shared_terms: int = DEFAULT_MIN_SHARED_TERMS,
) -> list[RelationCandidate]:
    """Every qualifying pair once, best score first. Output is deterministic."""
    candidates: list[RelationCandidate] = []
    for a, b in itertools.combinations(profiles, 2):
        if a.source_id == b.source_id:
            continue
        shared_terms = a.terms & b.terms
        if len(shared_terms) < min_shared_terms:
            continue
        score = score_pair(a, b)
        if score < threshold:
            continue
        first, second = sorted((a, b), key=lambda p: str(p.source_id))
        candidates.append(
            RelationCandidate(
                source_a=first.source_id,
                source_b=second.source_id,
                kind="related_to",
                score=score,
                shared_terms=tuple(sorted(shared_terms)[:10]),
                shared_entities=tuple(sorted(a.entities & b.entities)[:10]),
            )
        )
    candidates.sort(key=lambda c: (-c.score, str(c.source_a), str(c.source_b)))
    return candidates