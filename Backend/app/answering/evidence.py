"""Decide, before any model is called, whether the retrieved context can answer the question.

Method: the share of the question's content words that appear (loosely matched) anywhere in the
supplied context, including source titles and section headings.
"""
import enum
from dataclasses import dataclass, field

from app.answering.terms import content_terms, split_matches, vocabulary
from app.retrieval.context import ContextBundle

REASON_NO_MATERIAL = "no_saved_material"
REASON_VAGUE = "vague_question"
REASON_LOW = "low_term_coverage"
REASON_PARTIAL = "partial_term_coverage"


class Verdict(str, enum.Enum):
    SUFFICIENT = "sufficient"
    WEAK = "weak"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class EvidenceAssessment:
    verdict: Verdict
    coverage: float
    matched_terms: list[str]
    missing_terms: list[str]
    source_count: int
    chunk_count: int
    reasons: list[str] = field(default_factory=list)


def context_vocabulary(bundle: ContextBundle) -> set[str]:
    texts: list[str] = []
    for entry in bundle.entries:
        texts.append(entry.text)
        texts.append(entry.chunk.source_title)
        if entry.chunk.section_heading:
            texts.append(entry.chunk.section_heading)
    return vocabulary(*texts)


def assess_evidence(
    question: str,
    bundle: ContextBundle,
    *,
    min_coverage: float = 0.34,
    strong_coverage: float = 0.6,
) -> EvidenceAssessment:
    chunk_count = len(bundle.entries)
    source_count = len({entry.chunk.source_id for entry in bundle.entries})
    terms = content_terms(question)

    if chunk_count == 0:
        return EvidenceAssessment(
            Verdict.INSUFFICIENT, 0.0, [], terms, source_count, chunk_count, [REASON_NO_MATERIAL]
        )
    if not terms:
        return EvidenceAssessment(
            Verdict.INSUFFICIENT, 0.0, [], [], source_count, chunk_count, [REASON_VAGUE]
        )

    matched, missing = split_matches(terms, context_vocabulary(bundle))
    coverage = len(matched) / len(terms)
    if coverage < min_coverage:
        verdict, reasons = Verdict.INSUFFICIENT, [REASON_LOW]
    elif coverage < strong_coverage:
        verdict, reasons = Verdict.WEAK, [REASON_PARTIAL]
    else:
        verdict, reasons = Verdict.SUFFICIENT, []
    return EvidenceAssessment(
        verdict, round(coverage, 3), matched, missing, source_count, chunk_count, reasons
    )


def insufficient_message(assessment: EvidenceAssessment) -> str:
    """What the user is told when there is not enough evidence, and what would help."""
    if REASON_NO_MATERIAL in assessment.reasons:
        return (
            "I couldn't find any saved material related to this question. "
            "Save a note, document or bookmark about it and ask again."
        )
    if REASON_VAGUE in assessment.reasons:
        return (
            "The question is too general to search your saved sources. "
            "Add a specific topic or keyword."
        )
    missing = ", ".join(assessment.missing_terms[:5])
    return (
        "Your saved sources don't seem to cover this. "
        f"I found no evidence about: {missing}. "
        "Add a note, document or article about it, or rephrase the question."
    )


def partial_warning(assessment: EvidenceAssessment) -> str:
    missing = ", ".join(assessment.missing_terms[:5])
    return f"Your saved sources only partly cover this question. Nothing was found about: {missing}."