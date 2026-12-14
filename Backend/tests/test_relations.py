import uuid

import pytest

from app.graph.relations import build_profile, find_candidates, jaccard, score_pair

RAG_A = "Retrieval augmented generation combines search with language models. RAG reduces hallucination."
RAG_B = "A RAG pipeline uses retrieval to feed language models. Retrieval quality decides RAG answers."
PASTA = "Boil the pasta in salted water and add tomato sauce with fresh basil."


def profile(text, title="t"):
    return build_profile(uuid.uuid4(), title, text)


def test_jaccard_basics():
    assert jaccard(frozenset({"a", "b"}), frozenset({"b", "c"})) == pytest.approx(1 / 3)
    assert jaccard(frozenset(), frozenset()) == 0.0
    assert jaccard(frozenset({"a"}), frozenset({"a"})) == 1.0


def test_same_topic_scores_higher_than_unrelated():
    a, b, c = profile(RAG_A), profile(RAG_B), profile(PASTA)
    assert score_pair(a, b) > score_pair(a, c)


def test_related_sources_become_a_candidate():
    a, b = profile(RAG_A), profile(RAG_B)
    (candidate,) = find_candidates([a, b], threshold=0.1, min_shared_terms=2)
    assert candidate.kind == "related_to"
    assert "retrieval" in candidate.shared_terms
    assert 0.0 < candidate.score <= 1.0


def test_unrelated_sources_produce_nothing():
    assert find_candidates([profile(RAG_A), profile(PASTA)]) == []


def test_shared_names_alone_are_not_enough():
    a = profile("Ada Lovelace wrote notes on engines.")
    b = profile("Ada Lovelace was fond of gardens and music.")
    assert find_candidates([a, b], min_shared_terms=3) == []


def test_a_source_is_never_paired_with_itself():
    a = profile(RAG_A)
    assert find_candidates([a, a]) == []


def test_output_is_deterministic_and_each_pair_appears_once():
    profiles = [profile(RAG_A, "a"), profile(RAG_B, "b"), profile(RAG_A + " extra", "c")]
    first = find_candidates(profiles, threshold=0.05, min_shared_terms=2)
    second = find_candidates(list(reversed(profiles)), threshold=0.05, min_shared_terms=2)
    assert [(c.source_a, c.source_b) for c in first] == [(c.source_a, c.source_b) for c in second]
    pairs = [(c.source_a, c.source_b) for c in first]
    assert len(pairs) == len(set(pairs))


def test_evidence_is_words_only_not_sentences():
    a, b = profile(RAG_A), profile(RAG_B)
    (candidate,) = find_candidates([a, b], threshold=0.1, min_shared_terms=2)
    assert all(" " not in term for term in candidate.shared_terms)
    assert all(len(term) <= 40 for term in candidate.shared_entities)


def test_empty_text_gives_an_empty_profile():
    empty = profile("")
    assert empty.terms == frozenset() and empty.entities == frozenset()
    assert find_candidates([empty, profile(RAG_A)]) == []