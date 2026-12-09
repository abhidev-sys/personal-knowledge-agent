"""Find memory candidates in what the user says. Rule-based on purpose: deterministic, testable,
no model call. Each rule yields a type, a statement and a scope. The caller decides what to do
with it; nothing here writes to the database.

Sensitive personal characteristics (health, religion, politics, sexuality, etc.) are NOT
extracted: the spec forbids inferring them from unrelated notes, and explicit statements of this
kind are left to the user to add manually.
"""
import re
from dataclasses import dataclass

from app.db.enums import MemoryType

MAX_SCOPE_CHARS = 200

# Patterns the user uses to state a durable preference, goal, instruction or fact.
_RULES: list[tuple[MemoryType, re.Pattern[str]]] = [
    (MemoryType.PREFERENCE, re.compile(r"\bi (?:really )?(?:prefer|like|love|enjoy) (?P<body>.+)", re.I)),
    (MemoryType.PREFERENCE, re.compile(r"\bi (?:don't|do not) like (?P<body>.+)", re.I)),
    (MemoryType.GOAL, re.compile(r"\bmy goal is (?:to )?(?P<body>.+)", re.I)),
    (MemoryType.GOAL, re.compile(r"\bi want to (?P<body>.+)", re.I)),
    (MemoryType.PROJECT, re.compile(r"\bi(?:'m| am) working on (?P<body>.+)", re.I)),
    (MemoryType.INSTRUCTION, re.compile(r"\b(?:always|never) (?P<body>.+)", re.I)),
    (MemoryType.FACT, re.compile(r"\bmy (?P<body>(?:name|role|job|city|company|university|field) is .+)", re.I)),
]
_SENTENCE = re.compile(r"(?<=[.!?।])\s+|\n+")
_TRAILING = re.compile(r"[\s.!?।]+$")
_SCOPE = re.compile(r"\b(?:for|when|about|in|while)\s+(?P<scope>[^,.;]+?)(?:[,.;]|$)", re.I)


@dataclass(frozen=True)
class Candidate:
    memory_type: MemoryType
    statement: str  # the user's own words, cleaned
    scope: str | None
    source_sentence: str  # the exact sentence it came from (for the evidence excerpt)


def extract_candidates(text: str, *, max_chars: int = 500) -> list[Candidate]:
    """Each sentence matches at most one rule (the first that fits). Results keep their order."""
    candidates: list[Candidate] = []
    seen: set[str] = set()
    for raw in _SENTENCE.split(text or ""):
        sentence = raw.strip()
        if not sentence or len(sentence) < 8:
            continue
        for memory_type, pattern in _RULES:
            match = pattern.search(sentence)
            if not match:
                continue
            body = _TRAILING.sub("", match.group("body").strip())
            if len(body) < 3:
                break
            statement = _statement_for(memory_type, body, sentence)[:max_chars]
            key = f"{memory_type.value}:{statement.lower()}"
            if key not in seen:
                seen.add(key)
                candidates.append(
                    Candidate(
                        memory_type=memory_type,
                        statement=statement,
                        scope=_scope_of(sentence),
                        source_sentence=sentence[:500],
                    )
                )
            break
    return candidates


def _statement_for(memory_type: MemoryType, body: str, sentence: str) -> str:
    if memory_type is MemoryType.PREFERENCE:
        verb = "dislikes" if re.search(r"\b(?:don't|do not) like", sentence, re.I) else "prefers"
        return f"The user {verb} {body}"
    if memory_type is MemoryType.GOAL:
        return f"The user's goal is to {body}"
    if memory_type is MemoryType.PROJECT:
        return f"The user is working on {body}"
    if memory_type is MemoryType.INSTRUCTION:
        return f"The user's standing instruction: {sentence.strip().rstrip('.!?।')}"
    return f"The user's {body[0].lower() + body[1:]}"

def _scope_of(sentence: str) -> str | None:
    match = _SCOPE.search(sentence)
    if not match:
        return None
    scope = match.group("scope").strip()
    return scope[:MAX_SCOPE_CHARS] or None