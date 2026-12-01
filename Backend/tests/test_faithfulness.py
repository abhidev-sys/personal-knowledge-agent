import uuid

from app.answering.faithfulness import check_faithfulness
from app.db.enums import SourceType
from app.retrieval.context import build_context
from app.retrieval.types import RetrievedChunk

SRC = "Hybrid search merges keyword and semantic results."


def bundle(*texts: str):
    chunks = [
        RetrievedChunk(
            chunk_id=uuid.UUID(int=n),
            source_id=uuid.UUID(int=1000 + n),
            source_title=f"Source {n}",
            source_type=SourceType.NOTE,
            sequence=n,
            content=text,
            content_hash=f"h{n}",
        )
        for n, text in enumerate(texts, start=1)
    ]
    return build_context(chunks, max_chars=10_000, max_chunks=10, max_per_source=5)


def report(answer: str, *texts: str, min_support: float = 0.5):
    return check_faithfulness(answer, bundle(*texts), min_support=min_support)


def test_a_claim_supported_by_its_source():
    result = report("Hybrid search merges keyword and semantic results [1].", SRC)
    assert (result.claims, result.supported, result.unsupported, result.uncited) == (1, 1, 0, 0)
    assert result.score == 1.0


def test_an_invented_claim_is_unsupported():
    result = report("Quantum computers factor primes using entanglement gates [1].", SRC)
    assert (result.supported, result.unsupported) == (0, 1) and result.score == 0.0


def test_a_claim_without_a_citation_counts_against_the_score():
    result = report("Hybrid search merges keyword and semantic results.", SRC)
    assert (result.claims, result.uncited, result.supported) == (1, 1, 0)
    assert result.score == 0.0


def test_inference_sentences_are_reported_but_not_judged():
    result = report("Inference: keyword and semantic results could be merged together [1].", SRC)
    assert result.inferences == 1 and result.claims == 0 and result.score is None


def test_very_short_sentences_are_skipped():
    result = report("Yes. See [1].", SRC)
    assert result.claims == 0 and result.score is None


def test_a_citation_to_a_nonexistent_source_does_not_support_anything():
    result = report("Hybrid search merges keyword results [9].", SRC)
    assert (result.unsupported, result.supported) == (1, 0)


def test_the_support_threshold_is_adjustable():
    answer = "Hybrid search quantum entanglement gates [1]."  # 2 of 5 words are in the source
    assert report(answer, SRC).unsupported == 1
    assert report(answer, SRC, min_support=0.4).supported == 1


def test_mixed_answers_get_a_fractional_score():
    result = report(
        "Hybrid search merges keyword and semantic results [1]. Quantum computers factor primes [1].", SRC
    )
    assert (result.claims, result.supported, result.unsupported) == (2, 1, 1)
    assert result.score == 0.5


def test_a_claim_can_be_supported_by_several_sources_together():
    result = report(
        "Vector databases and keyword search store embeddings and match words [1][2].",
        "Vector databases store embeddings.",
        "Keyword search matches exact words.",
    )
    assert result.supported == 1 and result.score == 1.0