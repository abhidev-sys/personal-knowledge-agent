"""Precision and recall of the rule-based relation finder on a labelled set of source pairs."""
import json
from dataclasses import dataclass
from pathlib import Path

from app.graph.relations import build_profile, find_candidates
import uuid


@dataclass(frozen=True)
class GraphReport:
    pairs: int
    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    missed: list[str]
    spurious: list[str]


def load(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "sources" not in data or "pairs" not in data:
        raise ValueError("relations.json needs 'sources' and 'pairs'")
    for pair in data["pairs"]:
        for key in ("a", "b"):
            if pair[key] not in data["sources"]:
                raise ValueError(f"unknown source in pairs: {pair[key]}")
    return data


def evaluate(data: dict, *, threshold: float = 0.25, min_shared_terms: int = 3) -> GraphReport:
    ids = {key: uuid.uuid5(uuid.NAMESPACE_URL, key) for key in data["sources"]}
    profiles = [build_profile(ids[k], k, text) for k, text in data["sources"].items()]
    found = {
        frozenset((str(c.source_a), str(c.source_b)))
        for c in find_candidates(profiles, threshold=threshold, min_shared_terms=min_shared_terms)
    }
    tp = fp = fn = 0
    missed: list[str] = []
    spurious: list[str] = []
    expected_pairs = set()
    for pair in data["pairs"]:
        key = frozenset((str(ids[pair["a"]]), str(ids[pair["b"]])))
        label = f"{pair['a']} - {pair['b']}"
        if pair["related"]:
            expected_pairs.add(key)
            if key in found:
                tp += 1
            else:
                fn += 1
                missed.append(label)
        elif key in found:
            fp += 1
            spurious.append(label)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return GraphReport(
        pairs=len(data["pairs"]),
        true_positive=tp,
        false_positive=fp,
        false_negative=fn,
        precision=round(precision, 3),
        recall=round(recall, 3),
        missed=missed,
        spurious=spurious,
    )