import pytest

from app.core.exceptions import InvalidInputError, ProviderUnavailableError
from app.db.enums import IngestionStatus, SourceType
from app.providers.embeddings import HashingEmbedder
from app.retrieval.service import SearchService
from app.retrieval.types import SearchMode

TEXTS = {
    "rag": "Retrieval augmented generation combines search with language models.",
    "vectors": "Vector databases store embeddings for similarity search.",
    "pasta": "Boil the pasta and add tomato sauce with basil.",
}


class OtherEmbedder(HashingEmbedder):
    @property
    def model_id(self) -> str:
        return "other-model-768"


class BrokenEmbedder(HashingEmbedder):
    def embed(self, texts):
        raise RuntimeError("provider down")


class Reverse:
    def rerank(self, query, results):
        return list(reversed(results))


@pytest.fixture
def searcher(db_session, settings) -> SearchService:
    return SearchService(db_session, settings, embedder=HashingEmbedder())


@pytest.fixture
def notes(service, owner):
    return {key: service.create_note(owner.id, key, text).source for key, text in TEXTS.items()}


def titles(response) -> list[str]:
    return [chunk.source_title for chunk in response.results]


# ----------------------------------------------------------------------- the methods
def test_keyword_search_puts_the_matching_note_first(searcher, owner, notes):
    response = searcher.search(owner.id, "retrieval generation", mode=SearchMode.LEXICAL)
    assert titles(response)[0] == "rag"
    top = response.results[0]
    assert top.lexical_rank == 1 and top.semantic_rank is None and top.fused_score > 0
    assert response.mode_used == SearchMode.LEXICAL


def test_semantic_search_finds_the_closest_note(searcher, owner, notes):
    response = searcher.search(owner.id, "similarity search for embeddings", mode=SearchMode.SEMANTIC)
    assert titles(response)[0] == "vectors"
    assert response.results[0].semantic_rank == 1 and response.results[0].lexical_rank is None


def test_hybrid_search_reports_both_ranks_for_the_best_note(searcher, owner, notes):
    response = searcher.search(owner.id, "retrieval augmented generation")
    top = response.results[0]
    assert top.source_title == "rag"
    assert top.lexical_rank == 1 and top.semantic_rank == 1
    assert response.mode_used == SearchMode.HYBRID and response.warnings == []
    assert response.candidate_counts["lexical"] >= 1 and response.candidate_counts["semantic"] >= 1


def test_results_carry_everything_needed_to_cite_them(searcher, owner, notes):
    top = searcher.search(owner.id, "retrieval generation").results[0]
    assert top.source_id == notes["rag"].id
    assert top.source_type == SourceType.NOTE
    assert top.content == TEXTS["rag"]
    assert top.char_start == 0 and top.char_end == len(TEXTS["rag"])
    assert notes["rag"].content_text[top.char_start : top.char_end] == top.content


def test_timings_are_reported(searcher, owner, notes):
    timings = searcher.search(owner.id, "search").timings_ms
    assert {"lexical", "embed_query", "semantic", "load", "total"} <= set(timings)


# ----------------------------------------------------------------------- limits & filters
def test_limit_is_respected(service, searcher, owner):
    for index in range(4):
        service.create_note(owner.id, f"n{index}", f"alpha text number {index}")
    assert len(searcher.search(owner.id, "alpha", mode=SearchMode.LEXICAL, limit=2).results) == 2


def test_source_type_filter(service, searcher, owner, notes):
    service.create_from_upload(owner.id, "g.md", b"# G\nretrieval of markdown is useful here")
    everything = searcher.search(owner.id, "retrieval", mode=SearchMode.LEXICAL)
    assert {c.source_type for c in everything.results} == {SourceType.NOTE, SourceType.MARKDOWN}
    only_md = searcher.search(
        owner.id, "retrieval", mode=SearchMode.LEXICAL, source_types=[SourceType.MARKDOWN]
    )
    assert {c.source_type for c in only_md.results} == {SourceType.MARKDOWN}


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_empty_queries_are_rejected(searcher, owner, query):
    with pytest.raises(InvalidInputError):
        searcher.search(owner.id, query)


def test_too_long_queries_are_rejected(searcher, owner):
    with pytest.raises(InvalidInputError):
        searcher.search(owner.id, "word " * 200)


# ---------------------------------------------------------------------- isolation & freshness
def test_another_users_chunks_are_never_returned(service, searcher, owner, other_user):
    service.create_note(other_user.id, "secret", "zebra quartz secret plans")
    assert searcher.search(owner.id, "zebra").results == []
    assert searcher.search(other_user.id, "zebra", mode=SearchMode.LEXICAL).results != []


def test_sources_that_are_not_completed_are_invisible(searcher, db_session, owner, notes):
    notes["rag"].status = IngestionStatus.FAILED
    db_session.commit()
    assert searcher.search(owner.id, "retrieval", mode=SearchMode.LEXICAL).results == []


def test_deleted_sources_disappear_from_search(service, searcher, owner, notes):
    service.delete_source(owner.id, notes["rag"].id)
    assert searcher.search(owner.id, "retrieval", mode=SearchMode.LEXICAL).results == []


def test_edited_notes_are_searchable_only_by_their_new_text(service, searcher, owner):
    note = service.create_note(owner.id, "N", "zebra quartz").source
    assert searcher.search(owner.id, "zebra", mode=SearchMode.LEXICAL).results != []
    service.update_source(owner.id, note.id, content="giraffe quartz")
    assert searcher.search(owner.id, "zebra", mode=SearchMode.LEXICAL).results == []
    assert searcher.search(owner.id, "giraffe", mode=SearchMode.LEXICAL).results != []


# -------------------------------------------------------------------------- embeddings
def test_chunks_from_another_embedding_model_are_not_compared(make_service, searcher, owner):
    other = make_service(embedder=OtherEmbedder())
    other.create_note(owner.id, "old", "retrieval augmented generation")
    assert searcher.search(owner.id, "retrieval augmented generation", mode=SearchMode.SEMANTIC).results == []
    assert titles(searcher.search(owner.id, "retrieval augmented generation")) == ["old"]  # keyword still works


def test_hybrid_falls_back_to_keywords_without_an_embedder(db_session, settings, owner, notes):
    bare = SearchService(db_session, settings, embedder=None)
    response = bare.search(owner.id, "retrieval generation")
    assert response.mode_requested == SearchMode.HYBRID and response.mode_used == SearchMode.LEXICAL
    assert response.warnings and titles(response)[0] == "rag"


def test_semantic_only_search_needs_an_embedder(db_session, settings, owner, notes):
    with pytest.raises(ProviderUnavailableError):
        SearchService(db_session, settings, embedder=None).search(
            owner.id, "retrieval", mode=SearchMode.SEMANTIC
        )


def test_a_failing_embedder_degrades_to_keywords_with_a_warning(db_session, settings, owner, notes):
    broken = SearchService(db_session, settings, embedder=BrokenEmbedder())
    response = broken.search(owner.id, "retrieval generation")
    assert response.mode_used == SearchMode.LEXICAL and response.warnings
    assert titles(response)[0] == "rag"


# ---------------------------------------------------------------------------- reranker
def test_a_reranker_can_reorder_the_results(db_session, settings, owner, notes):
    plain = SearchService(db_session, settings, embedder=HashingEmbedder())
    reranked = SearchService(db_session, settings, embedder=HashingEmbedder(), reranker=Reverse())
    before = [c.chunk_id for c in plain.search(owner.id, "search", mode=SearchMode.LEXICAL).results]
    after = [c.chunk_id for c in reranked.search(owner.id, "search", mode=SearchMode.LEXICAL).results]
    assert len(before) == 2 and after == list(reversed(before))