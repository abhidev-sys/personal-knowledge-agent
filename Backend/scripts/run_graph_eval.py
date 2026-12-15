"""Precision and recall of rule-based relation suggestions. Offline, no database.

    & $py scripts/run_graph_eval.py
"""
from pathlib import Path

from app.graph.evaluation import evaluate, load

DATA = Path(__file__).resolve().parents[1] / "eval" / "relations.json"


def main() -> int:
    report = evaluate(load(DATA))
    print(f"labelled pairs: {report.pairs}")
    print(f"precision: {report.precision:.3f}   recall: {report.recall:.3f}")
    print(f"true positive {report.true_positive}, false positive {report.false_positive}, false negative {report.false_negative}")
    if report.missed:
        print("missed (should be related, not suggested):", report.missed)
    if report.spurious:
        print("spurious (suggested, not related):", report.spurious)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())