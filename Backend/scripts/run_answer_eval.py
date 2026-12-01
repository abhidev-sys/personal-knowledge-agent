"""Answer-level evaluation against the configured (migrated) database.

    & $py scripts/run_answer_eval.py --embedder test-hashing
    & $py scripts/run_answer_eval.py --embedder none --json answer-eval.json

Creates a temporary user, ingests eval/corpus.json, asks every query in eval/queries.json with the
MOCK model, prints the metrics and per-query outcome, then deletes the temporary user.
The mock model copies sentences, so citation validity and faithfulness come out near perfect by
construction: they show the harness works, NOT that a real model is faithful. Abstention and
source-coverage numbers are the informative ones here.
"""
import argparse
import json
import uuid
from pathlib import Path

from sqlalchemy import delete

from app.answering.evaluation import AnswerEvalReport, run_answer_evaluation
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.models import User
from app.db.session import build_engine, build_sessionmaker
from app.providers.embeddings import EmbeddingProvider, HashingEmbedder
from app.providers.llm import MockLLM
from app.retrieval.evaluation import load_dataset
from app.services.factory import build_embedder

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"


def _print(report: AnswerEvalReport, embedder: EmbeddingProvider | None) -> None:
    label = embedder.model_id if embedder else "none"
    print(f"embedder: {label} | model: mock-extractive-1 (copies sentences, NOT a real LLM)")
    print(f"queries: {report.answerable} answerable, {report.unanswerable} unanswerable")
    print(f"outcomes: {report.counts}\n")
    for name, value in report.metrics.items():
        print(f"{name:26}{value:>8.3f}")
    print(
        f"\nlatency mean {report.latency_ms_mean} ms, p95 {report.latency_ms_p95} ms | "
        f"tokens prompt {report.prompt_tokens}, completion {report.completion_tokens} (estimates)"
    )
    print(f"\n{'query':20}{'expected':11}{'outcome':23}{'cited sources'}")
    for case in report.cases:
        expected = "answer" if case.relevant else "abstain"
        print(
            f"{case.id:20}{expected:11}{case.status.value:23}"
            f"{', '.join(case.cited_keys) or '-'}"
        )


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

    corpus, queries = load_dataset(EVAL_DIR)
    engine = build_engine(settings.database_url)
    factory = build_sessionmaker(engine)
    with factory() as session:
        user = User(email=f"anseval-{uuid.uuid4().hex[:8]}@example.com")
        session.add(user)
        session.commit()
        owner_id = user.id
    try:
        with factory() as session:
            report = run_answer_evaluation(
                session,
                settings,
                owner_id=owner_id,
                embedder=embedder,
                llm=MockLLM(),
                corpus=corpus,
                queries=queries,
            )
        _print(report, embedder)
        if args.json_path:
            payload = {
                "metrics": report.metrics,
                "counts": report.counts,
                "cases": [
                    {
                        "id": c.id,
                        "status": c.status.value,
                        "expected": sorted(c.relevant),
                        "cited": c.cited_keys,
                        "faithfulness": c.faithfulness,
                    }
                    for c in report.cases
                ],
            }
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