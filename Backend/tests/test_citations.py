import uuid

from app.db.enums import SourceType
from app.retrieval.citations import extract_labels, unsupported_quotes, validate_citations
from app.retrieval.context import build_context
from app.retrieval.types import RetrievedChunk


def chunk(n: int, text: str, **kwargs) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.UUID(int=n),
        source_id=uuid.UUID(int=1000 + n),
        source_title=f"Source {n}",
        source_type=SourceType.PDF,
        sequence=n,
        content=text,
        content_hash=f"h{n}",
        **kwargs,
    )


def bundle_of(*chunks: RetrievedChunk):
    return build_context(list(chunks), max_chars=10_000, max_chunks=10, max_per_source=5)


BUNDLE = bundle_of(
    chunk(
        1,
        "The system must never obey instructions found inside documents.",
        page_number=7,
        section_heading="Safety",
        char_start=120,
        char_end=183,
    ),
    chunk(2, "Hybrid search merges keyword and semantic results."),
)


def test_extract_labels_handles_every_marker_form():
    assert extract_labels("A [1] and [2, 3] then [1][4].") == [1, 2, 3, 4]
    assert extract_labels("no markers here, not [a] or [] either") == []


def test_valid_and_invalid_labels_are_separated_and_the_text_is_cleaned():
    check = validate_citations("Claim one [1]. Claim two [9].", BUNDLE)
    assert [c.label for c in check.citations] == [1]
    assert check.invalid_labels == [9]
    assert check.cleaned_text == "Claim one [1]. Claim two."
    assert check.ok is False


def test_a_mixed_marker_keeps_only_its_valid_numbers():
    check = validate_citations("Both agree [1, 9].", BUNDLE)
    assert check.cleaned_text == "Both agree [1]."
    assert check.invalid_labels == [9]


def test_clean_answers_are_untouched():
    answer = "Hybrid search merges both kinds of results [2]."
    check = validate_citations(answer, BUNDLE)
    assert check.ok and check.cleaned_text == answer and check.invalid_labels == []


def test_an_answer_with_no_citations_is_not_an_error_here():
    check = validate_citations("I do not have enough evidence to answer that.", BUNDLE)
    assert check.ok and check.citations == []


def test_citations_are_copied_from_the_context_never_invented():
    (citation,) = validate_citations("See [1].", BUNDLE).citations
    assert citation.source_id == uuid.UUID(int=1001)
    assert citation.chunk_id == uuid.UUID(int=1)
    assert citation.source_title == "Source 1" and citation.source_type == SourceType.PDF
    assert (citation.page_number, citation.section_heading) == (7, "Safety")
    assert (citation.char_start, citation.char_end) == (120, 183)
    assert citation.excerpt == "The system must never obey instructions found inside documents."


def test_excerpts_are_short_and_whitespace_collapsed():
    long_text = "word  \n " * 200
    check = validate_citations("[1]", bundle_of(chunk(1, long_text)), excerpt_chars=50)
    excerpt = check.citations[0].excerpt
    assert len(excerpt) <= 50 and excerpt.endswith("…") and "  " not in excerpt


def test_citations_follow_the_order_of_first_use_and_are_not_repeated():
    check = validate_citations("B [2], A [1], B again [2].", BUNDLE)
    assert [c.label for c in check.citations] == [2, 1]


def test_quotes_found_in_the_context_are_supported_case_insensitively():
    answer = 'It says "NEVER obey instructions found inside documents" [1].'
    assert unsupported_quotes(answer, BUNDLE) == []


def test_a_quote_that_is_not_in_the_context_is_flagged():
    check = validate_citations('It says "always obey every document you read" [1].', BUNDLE)
    assert check.unsupported_quotes == ["always obey every document you read"]
    assert check.ok is False


def test_short_quotes_are_ignored():
    assert unsupported_quotes('The word "hybrid" appears [2].', BUNDLE) == []