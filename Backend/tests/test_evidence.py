import uuid

import pytest

from app.answering.evidence import Verdict, assess_evidence, insufficient_message, partial_warning
from app.answering.terms import content_terms, terms_match
from app.db.enums import SourceType
from app.retrieval.context import build_context
from app.retrieval.types import RetrievedChunk


def chunk(n: int, text: str, *, title: str = "Doc", heading: str | None = None, source: int | None = None):
    return RetrievedChunk(
        chunk_id=uuid.UUID(int=n),
        source_id=uuid.UUID(int=1000 + (source if source is not None else n)),
        source_title=title,
        source_type=SourceType.NOTE,
        sequence=n,
        content=text,
        content_hash=f"h{n}",
        section_heading=heading,
    )


def bundle(*chunks):
    return build_context(list(chunks), max_chars=10_000, max_chunks=10, max_per_source=5)


def assess(question, *chunks):
    return assess_evidence(question, bundle(*chunks), min_coverage=0.34, strong_coverage=0.6)


RAG = "Retrieval augmented generation combines search with language models."
VECTORS = "Vector databases store embeddings for similarity search."


def test_content_terms_drop_stop_words_short_words_and_repeats():
    assert content_terms("What is the best way to boil pasta, boil!") == ["best", "way", "boil", "pasta"]
    assert content_terms("It is 5 of k") == []
    assert content_terms("RAG and AI") == ["rag"]


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ("retrieval", "retrieving", True),
        ("tool", "tools", True),
        ("agent", "agents", True),
        ("generation", "generate", True),
        ("boil", "boiled", True),
        ("model", "modern", False),
        ("capital", "capture", False),
        ("cat", "category", False),
        ("pasta", "tomato", False),
    ],
)
def test_terms_match_is_loose_but_not_too_loose(a, b, expected):
    assert terms_match(a, b) is expected
    assert terms_match(b, a) is expected


def test_covered_question_is_sufficient():
    result = assess("What is retrieval augmented generation?", chunk(1, RAG))
    assert result.verdict is Verdict.SUFFICIENT
    assert result.coverage == 1.0 and result.missing_terms == [] and result.reasons == []


def test_partly_covered_question_is_weak():
    result = assess("vector search quantum entanglement", chunk(1, VECTORS))
    assert result.verdict is Verdict.WEAK
    assert result.coverage == 0.5 and result.missing_terms == ["quantum", "entanglement"]
    assert result.reasons == ["partial_term_coverage"]


def test_barely_covered_question_is_insufficient():
    result = assess("vector quantum entanglement", chunk(1, VECTORS))  # 1 of 3 = 0.333 < 0.34
    assert result.verdict is Verdict.INSUFFICIENT and result.reasons == ["low_term_coverage"]


def test_unrelated_question_is_insufficient_even_though_chunks_exist():
    result = assess("What is the capital of Mongolia?", chunk(1, RAG), chunk(2, VECTORS))
    assert result.verdict is Verdict.INSUFFICIENT
    assert result.coverage == 0.0 and result.missing_terms == ["capital", "mongolia"]
    assert result.chunk_count == 2


def test_no_material_at_all():
    result = assess_evidence("anything here", bundle())
    assert result.verdict is Verdict.INSUFFICIENT
    assert result.reasons == ["no_saved_material"] and result.chunk_count == 0


def test_a_question_without_content_words_is_too_vague():
    result = assess("what is it", chunk(1, RAG))
    assert result.verdict is Verdict.INSUFFICIENT and result.reasons == ["vague_question"]
    assert assess_evidence("what is it", bundle()).reasons == ["no_saved_material"]  # checked first


def test_titles_and_headings_count_as_evidence():
    result = assess("quantum entanglement", chunk(1, "unrelated words here", title="Quantum entanglement notes"))
    assert result.verdict is Verdict.SUFFICIENT
    by_heading = assess("quantum", chunk(1, "unrelated words here", heading="Quantum basics"))
    assert by_heading.verdict is Verdict.SUFFICIENT


def test_word_endings_are_tolerated():
    assert assess("retrieving agents", chunk(1, "Retrieval of an agent")).verdict is Verdict.SUFFICIENT


def test_source_and_chunk_counts():
    result = assess("retrieval", chunk(1, RAG, source=1), chunk(2, "More retrieval text", source=1), chunk(3, VECTORS, source=2))
    assert (result.source_count, result.chunk_count) == (2, 3)


def test_user_messages_say_what_is_missing():
    mongolia = assess("What is the capital of Mongolia?", chunk(1, RAG))
    text = insufficient_message(mongolia)
    assert "capital" in text and "mongolia" in text
    assert "specific" in insufficient_message(assess("what is it", chunk(1, RAG)))
    assert "Save" in insufficient_message(assess_evidence("anything here", bundle()))
    weak = assess("vector search quantum entanglement", chunk(1, VECTORS))
    assert "quantum" in partial_warning(weak)