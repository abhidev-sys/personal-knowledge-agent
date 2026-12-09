"""Decide what a new memory means relative to existing active memories of the same type.

Outcomes:
  NEW        no overlapping memory: create an active memory (or a candidate, per memory_mode)
  DUPLICATE  the same statement already exists: do nothing, return the existing one
  REFINE     same statement, different wording or more detail: update the existing memory
  SUPERSEDE  the new statement clearly replaces an old one on the same scope: new version,
             old one marked superseded (history kept)
  CLARIFY    scopes overlap but the meaning is unclear: save as a candidate and ask the user

Scope overlap is word-based: two scopes overlap when they share a content word, or when one of
them is empty (a general statement overlaps every scope). This is a heuristic, not semantics.
"""
import enum
from dataclasses import dataclass

from app.answering.terms import content_terms, terms_match
from app.db.models import Memory


class Outcome(str, enum.Enum):
    NEW = "new"
    DUPLICATE = "duplicate"
    REFINE = "refine"
    SUPERSEDE = "supersede"
    CLARIFY = "clarify"


@dataclass(frozen=True)
class ConflictDecision:
    outcome: Outcome
    target: Memory | None  # the existing memory the decision refers to
    reason: str


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def scopes_overlap(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return True  # a general statement applies everywhere, so it overlaps every scope
    left, right = content_terms(a), content_terms(b)
    if not left or not right:
        return True
    return any(terms_match(x, y) for x in left for y in right)


def _opposed(a: str, b: str) -> bool:
    """Crude polarity check: one says "prefers X" and the other "dislikes X" about the same thing."""
    pos = ("prefers", "likes", "loves", "enjoys")
    neg = ("dislikes", "hates", "avoids")
    a_pos, b_pos = any(w in a for w in pos), any(w in b for w in pos)
    a_neg, b_neg = any(w in a for w in neg), any(w in b for w in neg)
    return (a_pos and b_neg) or (a_neg and b_pos)


def decide(
    *,
    memory_type: str,
    statement: str,
    scope: str | None,
    existing: list[Memory],
) -> ConflictDecision:
    """`existing` must be active memories of the same owner (the caller filters)."""
    wanted = _norm(statement)
    same_type = [m for m in existing if m.memory_type.value == memory_type]

    for memory in same_type:
        if _norm(memory.statement) == wanted:
            return ConflictDecision(Outcome.DUPLICATE, memory, "The same statement is already saved.")

    overlapping = [m for m in same_type if scopes_overlap(scope, m.scope)]
    if not overlapping:
        return ConflictDecision(Outcome.NEW, None, "No related memory exists.")

    for memory in overlapping:
        if _norm(memory.statement) != wanted and _subject_and_object_match(wanted, _norm(memory.statement)):
            if _opposed(wanted, _norm(memory.statement)) or (scope and memory.scope and _norm(scope) == _norm(memory.scope)):
                return ConflictDecision(
                    Outcome.SUPERSEDE, memory, "A newer statement on the same scope replaces it."
                )
            return ConflictDecision(Outcome.REFINE, memory, "The same topic is restated with more detail.")

    # Overlapping scope, different topic: it is probably a second, compatible preference.
    unrelated = [m for m in overlapping if not _subject_and_object_match(wanted, _norm(m.statement))]
    if unrelated and all(scope and m.scope and not scopes_overlap(scope, m.scope) for m in unrelated):
        return ConflictDecision(Outcome.NEW, None, "A different scope, so both can stand.")
    return ConflictDecision(
        Outcome.CLARIFY,
        overlapping[0],
        "This may conflict with an existing memory. Which one should the assistant use?",
    )


def _subject_and_object_match(a: str, b: str) -> bool:
    """Same topic: their content words share at least half of the shorter list."""
    left, right = set(content_terms(a)), set(content_terms(b))
    if not left or not right:
        return False
    shared = sum(1 for x in left if any(terms_match(x, y) for y in right))
    return shared >= max(1, min(len(left), len(right)) // 2 + (min(len(left), len(right)) % 2))