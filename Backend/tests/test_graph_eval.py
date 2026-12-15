from pathlib import Path

from app.graph.evaluation import evaluate, load

DATA = Path(__file__).resolve().parents[1] / "eval" / "relations.json"


def test_dataset_is_consistent():
    data = load(DATA)
    assert len(data["pairs"]) >= 5
    assert any(p["related"] for p in data["pairs"])
    assert any(not p["related"] for p in data["pairs"])


def test_report_numbers_are_probabilities():
    report = evaluate(load(DATA))
    assert 0.0 <= report.precision <= 1.0
    assert 0.0 <= report.recall <= 1.0
    assert report.true_positive + report.false_negative == sum(1 for p in load(DATA)["pairs"] if p["related"])


def test_unrelated_pairs_are_not_suggested_for_pasta_and_rag():
    report = evaluate(load(DATA))
    assert "rag - pasta" not in report.spurious