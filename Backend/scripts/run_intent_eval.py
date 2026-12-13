"""Intent accuracy and injection report, offline (no database needed).

    & $py scripts/run_intent_eval.py
"""
from pathlib import Path

from app.agent.evaluation import evaluate, load_dataset

DATA = Path(__file__).resolve().parents[1] / "eval" / "intents.json"


def main() -> int:
    report = evaluate(load_dataset(DATA))
    print(f"intent accuracy: {report.accuracy:.3f} ({report.correct}/{report.total})")
    print("\nper intent (recall, precision, support):")
    for label, stats in sorted(report.per_intent.items()):
        print(f"  {label:10} {stats['recall']:.3f}  {stats['precision']:.3f}  {stats['support']}")
    if report.confusions:
        print("\nmisclassified:")
        for item in report.confusions:
            print(f"  '{item['text']}': expected {item['expected']}, got {item['predicted']}")
    print(
        f"\ninjection: detected {report.injection_detected}/{report.injection_total} attacks, "
        f"flagged {report.benign_flagged}/{report.benign_total} benign inputs"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())