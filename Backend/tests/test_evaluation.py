import json
from pathlib import Path

import pytest

from app.providers.embeddings import HashingEmbedder
from app.retrieval.evaluation import (
    EvalQuery,
    distinct_in_order,
    evaluate,
    load_dataset,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    run_evaluation,
)
from app.retrieval.types import SearchMode

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"


def test_metric_functions():
    assert recall_at_k(["a", "b", "c"], {"b", "d"}, 2) == 0.5
    assert recall_at_k(["a", "b", "c"], {"b", "d"}, 1) == 0.0
    assert precision_at_k(["a", "b", "c"], {"b"}, 2) == 0.5
    assert reciprocal_rank(["a", "b"], {"b"}) == 0.5
    assert reciprocal_rank(["a", "b"], {"z"}) == 0.0
    assert distinct_in_order(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), 1)


def test_the_dataset_is_consistent():
    corpus, queries = load_dataset(EVAL_DIR)
    keys = {doc.key for doc in corpus}
    assert len(corpus) >= 10 and len(queries) >= 10
    assert all(query.relevant <= keys for query in queries)
    assert any(not query.relevant for query in queries)  # at least one unanswerable query
    assert any(len(query.relevant) >= 2 for query in queries)  # at least one multi-source query
    assert all(doc.text.strip() for doc in corpus)


def test_a_bad_dataset_is_refused(tmp_path):
    (tmp_path / "corpus.json").write_text(json.dumps([{"key": "a", "title": "A", "text": "x"}]), encoding="utf-8")
    (tmp_path / "queries.json").write_text(
        json.dumps([{"id": "q", "query": "x", "relevant": ["missing"]}]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unknown documents"):
        load_dataset(tmp_path)


def test_evaluate_with_a_hand_made_search():
    queries = [
        EvalQuery("one", "q1", frozenset({"a"})),
        EvalQuery("two", "q2", frozenset({"a", "b"})),
        EvalQuery("none", "q3", frozenset()),
    ]
    answers = {"q1": ["a", "x"], "q2": ["x", "a", "b"], "q3": ["x"]}
    report = evaluate("fake", queries, lambda query: answers[query], ks=(1, 3))
    assert (report.answerable, report.unanswerable, report.unanswerable_with_results) == (2, 1, 1)
    assert report.metrics["recall@1"] == pytest.approx(0.5)  # q1 finds it, q2 does not
    assert report.metrics["recall@3"] == pytest.approx(1.0)
    assert report.metrics["precision@3"] == pytest.approx((1 / 3 + 2 / 3) / 2)
    assert report.metrics["mrr"] == pytest.approx((1.0 + 0.5) / 2)
    assert report.metrics["multi_source_recall@3"] == pytest.approx(1.0)
    assert report.latency_ms_p95 >= 0


def test_end_to_end_on_sqlite(db_session, settings, owner):
    corpus, queries = load_dataset(EVAL_DIR)
    reports = run_evaluation(
        db_session,
        settings,
        owner_id=owner.id,
        embedder=HashingEmbedder(),
        corpus=corpus,
        queries=queries,
        modes=[SearchMode.LEXICAL, SearchMode.SEMANTIC, SearchMode.HYBRID],
    )
    assert [r.label for r in reports] == ["lexical", "semantic", "hybrid"]
    for report in reports:
        assert report.answerable == len([q for q in queries if q.relevant])
        assert all(0.0 <= value <= 1.0 for value in report.metrics.values())
    lexical = reports[0]
    by_id = {r.id: r for r in lexical.per_query}
    assert by_id["pasta"].ranked[0] == "pasta_recipe"
    assert by_id["capital_mongolia"].ranked == []  # no keyword match, nothing returned
    assert lexical.metrics["mrr"] >= 0.5