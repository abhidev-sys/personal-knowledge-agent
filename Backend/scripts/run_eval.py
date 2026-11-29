"""Run the retrieval evaluation against the configured database (needs a migrated database).

    & $py scripts/run_eval.py --embedder test-hashing
    & $py scripts/run_eval.py --embedder none          (keyword search only)
    & $py scripts/run_eval.py --json eval-results.json

It creates a temporary user, ingests eval/corpus.json as notes, runs every query in each search
mode, prints the metrics, and deletes the temporary user (and so all its data).
NOTE: with the test-hashing embedder, "semantic" means word overlap, NOT real meaning. Those
numbers only prove the harness works; judge semantic quality once a real embedding model exists.
"""
import argparse
import json
import uuid
from pathlib import Path

from sqlalchemy import delete

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.models import User
from app.db.session import build_engine, build_sessionmaker
from app.providers.embeddings import EmbeddingProvider, HashingEmbedder
from app.retrieval.evaluation import EvalReport, load_dataset, run_evaluation
from app.retrieval.types import SearchMode
from app.services.factory import build_embedder

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"


def _print(reports: list[EvalReport], embedder: EmbeddingProvider | None) -> None:
    label = embedder.model_id if embedder else "none"
    note = "word overlap only, NOT real semantics" if label.startswith("test-hashing") else ""
    print(f"embedder: {label} {note}".rstrip())
    first = reports[0]
    print(f"queries: {first.answerable} answerable, {first.unanswerable} unanswerable\n")
    columns = list(first.metrics)
    header = f"{'mode':10}" + "".join(f"{name:>22}" for name in columns)
    print(header + f"{'mean_ms':>10}{'p95_ms':>10}{'unans_hits':>12}")
    for report in reports:
        row = f"{report.label:10}" + "".join(f"{report.metrics[name]:>22.3f}" for name in columns)
        print(
            row
            + f"{report.latency_ms_mean:>10}{report.latency_ms_p95:>10}"
            f"{report.unanswerable_with_results:>12}"
        )
    print("\nunans_hits = unanswerable queries that still returned results (lower is better).")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder", choices=["settings", "test-hashing", "none"], default="settings")
    parser.add_argument("--json", dest="json_path", default=None)
    args = parser.parse_args()

    settings = get_settings()
    configure_logging("WARNING")
    embedder: EmbeddingProvider | None
    if args.embedder == "test-hashing":
        embedder = HashingEmbedder()
    elif args.embedder == "none":
        embedder = None
    else:
        embedder = build_embedder(settings)
    modes = [SearchMode.LEXICAL]
    if embedder is not None:
        modes += [SearchMode.SEMANTIC, SearchMode.HYBRID]

    corpus, queries = load_dataset(EVAL_DIR)
    engine = build_engine(settings.database_url)
    factory = build_sessionmaker(engine)
    with factory() as session:
        user = User(email=f"eval-{uuid.uuid4().hex[:8]}@example.com")
        session.add(user)
        session.commit()
        owner_id = user.id
    try:
        with factory() as session:
            reports = run_evaluation(
                session,
                settings,
                owner_id=owner_id,
                embedder=embedder,
                corpus=corpus,
                queries=queries,
                modes=modes,
            )
        _print(reports, embedder)
        if args.json_path:
            payload = [
                {
                    "mode": r.label,
                    "metrics": r.metrics,
                    "latency_ms_mean": r.latency_ms_mean,
                    "latency_ms_p95": r.latency_ms_p95,
                    "per_query": [
                        {"id": q.id, "ranked": q.ranked, "relevant": sorted(q.relevant)}
                        for q in r.per_query
                    ],
                }
                for r in reports
            ]
            Path(args.json_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"\nwrote {args.json_path}")
    finally:
        with factory() as session:
            session.execute(delete(User).where(User.id == owner_id))
            session.commit()
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())