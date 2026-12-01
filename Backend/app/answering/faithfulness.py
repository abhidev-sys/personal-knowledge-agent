"""Faithfulness check: is each claim in an answer supported by the sources it cites?

Method (lexical support, documented): split the answer into sentences. A sentence is a CLAIM when
it has at least 3 content words and does not start with "Inference:". A claim is SUPPORTED when it
cites at least one real source and at least `min_support` of its content words appear (loosely
matched) in the cited sources' text. Score = supported claims / all claims, so uncited claims
count against it. This catches invented content and wrong citations; it does NOT understand
meaning, so a model can still paraphrase wrongly and pass. An LLM judge arrives in Phase 16.
"""
import re
from dataclasses import dataclass, field

from app.answering.terms import content_terms, split_matches, vocabulary
from app.retrieval.citations import CITATION_RE, extract_labels
from app.retrieval.context import ContextBundle

SENTENCE_SPLIT = re.compile(r"(?<=[.!?।])\s+")
INFERENCE_PREFIX = re.compile(r"^\s*inference\s*:", re.IGNORECASE)
MIN_CLAIM_TERMS = 3


@dataclass(frozen=True)
class SentenceCheck:
    text: str
    labels: list[int]
    support: float | None
    status: str  # supported | unsupported | uncited | inference | skipped


@dataclass(frozen=True)
class FaithfulnessReport:
    claims: int
    supported: int
    unsupported: int
    uncited: int
    inferences: int
    score: float | None  # None when the answer contains no claims
    details: list[SentenceCheck] = field(default_factory=list)


def check_faithfulness(
    answer: str, bundle: ContextBundle, *, min_support: float = 0.5
) -> FaithfulnessReport:
    by_label = bundle.by_label()
    details: list[SentenceCheck] = []
    claims = supported = unsupported = uncited = inferences = 0

    for raw in SENTENCE_SPLIT.split(answer.strip()):
        sentence = raw.strip()
        if not sentence:
            continue
        labels = extract_labels(sentence)
        terms = content_terms(CITATION_RE.sub(" ", sentence))
        if INFERENCE_PREFIX.match(sentence):
            inferences += 1
            details.append(SentenceCheck(sentence, labels, None, "inference"))
            continue
        if len(terms) < MIN_CLAIM_TERMS:
            details.append(SentenceCheck(sentence, labels, None, "skipped"))
            continue

        claims += 1
        if not labels:
            uncited += 1
            details.append(SentenceCheck(sentence, labels, None, "uncited"))
            continue
        cited = [by_label[label] for label in labels if label in by_label]
        if not cited:
            unsupported += 1
            details.append(SentenceCheck(sentence, labels, 0.0, "unsupported"))
            continue
        matched, _ = split_matches(terms, vocabulary(*[entry.text for entry in cited]))
        support = len(matched) / len(terms)
        if support >= min_support:
            supported += 1
            details.append(SentenceCheck(sentence, labels, round(support, 3), "supported"))
        else:
            unsupported += 1
            details.append(SentenceCheck(sentence, labels, round(support, 3), "unsupported"))

    score = supported / claims if claims else None
    return FaithfulnessReport(claims, supported, unsupported, uncited, inferences, score, details)