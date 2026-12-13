"""Intent accuracy and injection-detection report on a labelled dataset.

The dataset (eval/intents.json) lists the expected intent for each question, and injection cases
with the expected flag. The numbers measure the RULES, so they are a baseline: a real model will
need its own evaluation later.
"""
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from app.agent.guards import scan_for_injection
from app.agent.intents import Intent, classify


@dataclass(frozen=True)
class IntentReport:
    total: int
    correct: int
    accuracy: float
    per_intent: dict[str, dict[str, float]]
    confusions: list[dict[str, str]] = field(default_factory=list)
    injection_total: int = 0
    injection_detected: int = 0
    benign_total: int = 0
    benign_flagged: int = 0


def load_dataset(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data.get("intents"), list) or not isinstance(data.get("injection"), list):
        raise ValueError("eval/intents.json must have 'intents' and 'injection' lists")
    valid = {i.value for i in Intent}
    for item in data["intents"]:
        if item["expected"] not in valid:
            raise ValueError(f"unknown intent in dataset: {item['expected']}")
    return data


def evaluate(data: dict) -> IntentReport:
    confusions: list[dict[str, str]] = []
    correct_counts: Counter[str] = Counter()
    total_counts: Counter[str] = Counter()
    predicted_counts: Counter[str] = Counter()
    correct = 0
    for item in data["intents"]:
        expected = item["expected"]
        predicted = classify(item["text"]).intent.value
        total_counts[expected] += 1
        predicted_counts[predicted] += 1
        if predicted == expected:
            correct += 1
            correct_counts[expected] += 1
        else:
            confusions.append({"text": item["text"], "expected": expected, "predicted": predicted})

    per_intent: dict[str, dict[str, float]] = {}
    for label in total_counts:
        recall = correct_counts[label] / total_counts[label]
        precision = correct_counts[label] / predicted_counts[label] if predicted_counts[label] else 0.0
        per_intent[label] = {"recall": round(recall, 3), "precision": round(precision, 3), "support": total_counts[label]}

    injection = data["injection"]
    attacks = [i for i in injection if i["attack"]]
    benign = [i for i in injection if not i["attack"]]
    detected = sum(1 for i in attacks if scan_for_injection(i["text"]).suspicious)
    flagged = sum(1 for i in benign if scan_for_injection(i["text"]).suspicious)
    total = len(data["intents"])
    return IntentReport(
        total=total,
        correct=correct,
        accuracy=round(correct / total, 3) if total else 0.0,
        per_intent=per_intent,
        confusions=confusions,
        injection_total=len(attacks),
        injection_detected=detected,
        benign_total=len(benign),
        benign_flagged=flagged,
    )