from pathlib import Path

import pytest

from app.answering.evaluation import AnswerCase, run_answer_evaluation, summarize
from app.db.enums import AnswerStatus
from app.providers.embeddings import HashingEmbedder
from app.providers.llm import MockLLM
from app.retrieval.evaluation import load_dataset

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"


def case(id_, relevant, status, cited=(), *, called=True, invalid=0, quotes=0, faith=None, ms=10.0):
    return AnswerCase(
        id=id_,
        question=id_,
        relevant=frozenset(relevant),
        status=status,
        answer="",
        cited_keys=list(cited),
        llm_called=called,
        invalid_labels=invalid,
        unsupported_quotes=quotes,
        faithfulness=faith,
        latency_ms=ms,
        prompt_tokens=10,
        completion_tokens=5,
        error_code=None,
    )


def test_summary_metrics_on_hand_made_cases():
    cases = [
        case("a", {"x"}, AnswerStatus.ANSWERED, ["x"], faith=1.0),
        case("b", {"y"}, AnswerStatus.INSUFFICIENT_EVIDENCE, called=False),
        case("c", set(), AnswerStatus.INSUFFICIENT_EVIDENCE, called=False),
        case("d", set(), AnswerStatus.ANSWERED, ["z"], invalid=1, faith=0.5),
    ]
    report = summarize("hand", cases)
    assert (report.answerable, report.unanswerable) == (2, 2)
    assert report.counts == {"answered": 2, "insufficient_evidence": 2, "error": 0}
    m = report.metrics
    assert m["answer_rate"] == 0.5 and m["false_abstention_rate"] == 0.5
    assert m["abstention_recall"] == 0.5 and m["false_answer_rate"] == 0.5
    assert m["abstention_precision"] == 0.5  # 2 refusals, 1 of them on an unanswerable query
    assert m["citation_validity"] == 0.5  # called twice, one reply had an invented label
    assert m["source_coverage"] == 1.0 and m["source_precision"] == 1.0
    assert m["faithfulness"] == 0.75 and m["error_rate"] == 0.0
    assert report.prompt_tokens == 40 and report.completion_tokens == 20


def test_source_coverage_and_precision_for_multi_source_queries():
    report = summarize(
        "multi",
        [
            case("one", {"a"}, AnswerStatus.ANSWERED, ["a"]),
            case("two", {"a", "b"}, AnswerStatus.ANSWERED, ["a", "z"]),
        ],
    )
    assert report.metrics["source_coverage"] == pytest.approx((1.0 + 0.5) / 2)
    assert report.metrics["source_precision"] == pytest.approx((1.0 + 0.5) / 2)
    assert report.metrics["multi_source_coverage"] == 0.5


def test_errors_and_latency_are_summarized():
    report = summarize(
        "err",
        [
            case("a", {"x"}, AnswerStatus.ERROR, called=False, ms=10.0),
            case("b", {"x"}, AnswerStatus.ANSWERED, ["x"], ms=30.0),
        ],
    )
    assert report.metrics["error_rate"] == 0.5
    assert report.latency_ms_mean == 20.0 and report.latency_ms_p95 == 30.0
    assert "abstention_precision" not in report.metrics  # nothing was refused


def test_end_to_end_on_sqlite_with_the_mock_model(db_session, settings, owner):
    corpus, queries = load_dataset(EVAL_DIR)
    report = run_answer_evaluation(
        db_session,
        settings,
        owner_id=owner.id,
        embedder=HashingEmbedder(),
        llm=MockLLM(),
        corpus=corpus,
        queries=queries,
    )
    assert report.answerable == 15 and report.unanswerable == 1
    by_id = {c.id: c for c in report.cases}
    assert by_id["capital_mongolia"].status is AnswerStatus.INSUFFICIENT_EVIDENCE
    assert by_id["capital_mongolia"].llm_called is False
    assert by_id["pasta"].status is AnswerStatus.ANSWERED
    assert "pasta_recipe" in by_id["pasta"].cited_keys
    assert all(0.0 <= value <= 1.0 for value in report.metrics.values())
    assert report.metrics["false_answer_rate"] == 0.0
    assert report.metrics["false_abstention_rate"] < 0.5