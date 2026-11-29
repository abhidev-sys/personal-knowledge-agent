"""Validate the [n] markers of a generated answer against the context that was actually supplied.

Nothing here invents data: every field of a Citation is copied from the context bundle.
"""
import re
import uuid
from dataclasses import dataclass, field

from app.db.enums import SourceType
from app.retrieval.context import ContextBundle, ContextEntry

CITATION_RE = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]")
QUOTE_RE = re.compile(r'"([^"\n]{12,300})"|“([^”\n]{12,300})”')
EXCERPT_CHARS = 300


@dataclass(frozen=True)
class Citation:
    label: int
    source_id: uuid.UUID
    chunk_id: uuid.UUID
    source_title: str
    source_type: SourceType
    page_number: int | None
    section_heading: str | None
    char_start: int | None
    char_end: int | None
    excerpt: str


@dataclass(frozen=True)
class CitationCheck:
    citations: list[Citation]  # valid labels, in order of first use
    invalid_labels: list[int]  # cited numbers that do not exist in the context
    unsupported_quotes: list[str]  # quoted text that is not in the context
    cleaned_text: str  # the answer with invalid markers removed

    @property
    def ok(self) -> bool:
        """No invented labels and no quoted text missing from the context.

        An answer without any citation is also "ok" here; whether claims need one is judged by
        the answer service (Phase 6B).
        """
        return not self.invalid_labels and not self.unsupported_quotes


def extract_labels(answer: str) -> list[int]:
    """Cited numbers in order of first use, without repeats. Handles [1], [1, 3] and [1][2]."""
    labels: list[int] = []
    for match in CITATION_RE.finditer(answer):
        for part in match.group(1).split(","):
            number = int(part.strip())
            if number not in labels:
                labels.append(number)
    return labels


def validate_citations(
    answer: str, bundle: ContextBundle, *, excerpt_chars: int = EXCERPT_CHARS
) -> CitationCheck:
    by_label = bundle.by_label()
    used = extract_labels(answer)
    valid = [label for label in used if label in by_label]
    invalid = [label for label in used if label not in by_label]
    return CitationCheck(
        citations=[_citation(by_label[label], excerpt_chars) for label in valid],
        invalid_labels=invalid,
        unsupported_quotes=unsupported_quotes(answer, bundle),
        cleaned_text=_strip_invalid(answer, set(by_label)),
    )


def unsupported_quotes(answer: str, bundle: ContextBundle) -> list[str]:
    """Quoted passages (12+ characters) that do not appear in any supplied source text."""
    haystack = _squash(" ".join(entry.text for entry in bundle.entries))
    missing: list[str] = []
    for match in QUOTE_RE.finditer(answer):
        quote = match.group(1) or match.group(2)
        if _squash(quote) not in haystack:
            missing.append(quote)
    return missing


def _citation(entry: ContextEntry, excerpt_chars: int) -> Citation:
    chunk = entry.chunk
    excerpt = " ".join(entry.text.split())
    if len(excerpt) > excerpt_chars:
        excerpt = excerpt[: excerpt_chars - 1].rstrip() + "…"
    return Citation(
        label=entry.label,
        source_id=chunk.source_id,
        chunk_id=chunk.chunk_id,
        source_title=chunk.source_title,
        source_type=chunk.source_type,
        page_number=chunk.page_number,
        section_heading=chunk.section_heading,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        excerpt=excerpt,
    )


def _strip_invalid(answer: str, valid: set[int]) -> str:
    removed = False

    def replace(match: re.Match[str]) -> str:
        nonlocal removed
        numbers = [int(part.strip()) for part in match.group(1).split(",")]
        kept = [n for n in numbers if n in valid]
        if len(kept) == len(numbers):
            return match.group(0)
        removed = True
        if not kept:
            return ""
        return "[" + ", ".join(str(n) for n in kept) + "]"

    cleaned = CITATION_RE.sub(replace, answer)
    if removed:  # tidy only when something was taken out
        cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned


def _squash(value: str) -> str:
    return " ".join(value.split()).casefold()