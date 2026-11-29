"""Retrieval evaluation: dataset loading, metrics and a runner. Metrics are computed per SOURCE.

A query's ranked list is the sources of its results, each source counted once at its best rank.
Queries with no relevant source ("unanswerable") are left out of Recall/Precision/MRR and are
reported separately (how many of them still returned results).
"""
import json
import math
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.ingestion.storage import FileStorage
from app.providers.embeddings import EmbeddingProvider
from app.retrieval.service import SearchService
from app.retrieval.types import SearchMode
from app.services.ingestion_service import IngestionService


@dataclass(frozen=True)
class CorpusDoc:
    key: str
    title: str
    text: str


@dataclass(frozen=True)
class EvalQuery:
    id: str
    query: str
    relevant: frozenset[str]  # corpus keys; empty = unanswerable


@dataclass(frozen=True)
class QueryResult:
    id: str
    query: str
    ranked: list[str]
    relevant: frozenset[str]
    latency_ms: float
    reciprocal_rank: float | None


@dataclass(frozen=True)
class EvalReport:
    label: str
    answerable: int
    unanswerable: int
    unanswerable_with_results: int
    metrics: dict[str, float]
    latency_ms_mean: float
    latency_ms_p95: float
    per_query: list[QueryResult]


# --------------------------------------------------------------------------- dataset
def load_dataset(directory: Path) -> tuple[list[CorpusDoc], list[EvalQuery]]:
    corpus_raw = json.loads((directory / "corpus.json").read_text(encoding="utf-8"))
    queries_raw = json.loads((directory / "queries.json").read_text(encoding="utf-8"))
    corpus = [CorpusDoc(d["key"], d["title"], d["text"]) for d in corpus_raw]
    keys = [doc.key for doc in corpus]
    if len(set(keys)) != len(keys):
        raise ValueError("corpus.json has duplicate keys")
    queries = [EvalQuery(q["id"], q["query"], frozenset(q["relevant"])) for q in queries_raw]
    ids = [q.id for q in queries]
    if len(set(ids)) != len(ids):
        raise ValueError("queries.json has duplicate ids")
    for query in queries:
        unknown = query.relevant - set(keys)
        if unknown:
            raise ValueError(f"query '{query.id}' refers to unknown documents: {sorted(unknown)}")
    return corpus, queries


# --------------------------------------------------------------------------- metrics
def distinct_in_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def recall_at_k(ranked: Sequence[str], relevant: frozenset[str] | set[str], k: int) -> float:
    """Share of the relevant sources found in the top k."""
    if not relevant:
        raise ValueError("recall is undefined without relevant sources")
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def precision_at_k(ranked: Sequence[str], relevant: frozenset[str] | set[str], k: int) -> float:
    """Relevant sources in the top k, divided by k (so it cannot reach 1.0 when fewer than k are relevant)."""
    return len(set(ranked[:k]) & set(relevant)) / k


def reciprocal_rank(ranked: Sequence[str], relevant: frozenset[str] | set[str]) -> float:
    for position, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1.0 / position
    return 0.0


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate(
    label: str,
    queries: Sequence[EvalQuery],
    search: Callable[[str], list[str]],
    *,
    ks: Sequence[int] = (1, 3, 5),
) -> EvalReport:
    """`search(query)` must return source keys, best first, each source once."""
    per_query: list[QueryResult] = []
    for query in queries:
        started = time.perf_counter()
        ranked = list(search(query.query))
        latency = (time.perf_counter() - started) * 1000
        rr = reciprocal_rank(ranked, query.relevant) if query.relevant else None
        per_query.append(
            QueryResult(query.id, query.query, ranked, query.relevant, round(latency, 1), rr)
        )
    answerable = [r for r in per_query if r.relevant]
    unanswerable = [r for r in per_query if not r.relevant]
    metrics: dict[str, float] = {}
    for k in ks:
        metrics[f"recall@{k}"] = _mean([recall_at_k(r.ranked, r.relevant, k) for r in answerable])
        metrics[f"precision@{k}"] = _mean(
            [precision_at_k(r.ranked, r.relevant, k) for r in answerable]
        )
    metrics["mrr"] = _mean([r.reciprocal_rank or 0.0 for r in answerable])
    multi = [r for r in answerable if len(r.relevant) >= 2]
    if multi:
        top = max(ks)
        metrics[f"multi_source_recall@{top}"] = _mean(
            [recall_at_k(r.ranked, r.relevant, top) for r in multi]
        )
    latencies = sorted(r.latency_ms for r in per_query)
    p95 = latencies[max(0, math.ceil(0.95 * len(latencies)) - 1)] if latencies else 0.0
    return EvalReport(
        label=label,
        answerable=len(answerable),
        unanswerable=len(unanswerable),
        unanswerable_with_results=sum(1 for r in unanswerable if r.ranked),
        metrics=metrics,
        latency_ms_mean=round(_mean(latencies), 1),
        latency_ms_p95=p95,
        per_query=per_query,
    )


# ---------------------------------------------------------------------------- runner
def run_evaluation(
    session: Session,
    settings: Settings,
    *,
    owner_id: uuid.UUID,
    embedder: EmbeddingProvider | None,
    corpus: Sequence[CorpusDoc],
    queries: Sequence[EvalQuery],
    modes: Sequence[SearchMode],
    limit: int = 10,
) -> list[EvalReport]:
    """Ingest the corpus as notes for `owner_id`, then evaluate every requested search mode."""
    ingestion = IngestionService(
        session, settings, storage=FileStorage(settings.upload_dir), embedder=embedder
    )
    key_by_source: dict[uuid.UUID, str] = {}
    for doc in corpus:
        result = ingestion.create_note(owner_id, doc.title, doc.text)
        key_by_source[result.source.id] = doc.key
    searcher = SearchService(session, settings, embedder=embedder)

    reports: list[EvalReport] = []
    for mode in modes:

        def search(query: str, mode: SearchMode = mode) -> list[str]:
            response = searcher.search(owner_id, query, mode=mode, limit=limit)
            return distinct_in_order(key_by_source[chunk.source_id] for chunk in response.results)

        reports.append(evaluate(mode.value, queries, search))
    return reports