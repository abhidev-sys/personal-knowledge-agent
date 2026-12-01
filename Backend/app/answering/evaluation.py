"""Answer-level evaluation: abstention quality, citation validity, source coverage, faithfulness.

Definitions (per query; "answerable" = the dataset lists relevant sources, "unanswerable" = none):
  answer_rate            answerable queries that got an ANSWERED result
  false_abstention_rate  answerable queries that were refused for lack of evidence
  abstention_recall      unanswerable queries that were refused
  false_answer_rate      unanswerable queries that got an ANSWERED result
  abstention_precision   refusals that were on unanswerable queries (omitted if nothing was refused)
  citation_validity      model replies with no invented [n] and no invented quote
  source_coverage        mean share of the relevant sources that the answer cites
  source_precision       mean share of the cited sources that are relevant
  faithfulness           mean lexical-support score of answered queries (see faithfulness.py)
"""
import math
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.answering.service import AnswerService
from app.core.config import Settings
from app.db.enums import AnswerStatus
from app.ingestion.storage import FileStorage
from app.providers.embeddings import EmbeddingProvider
from app.providers.llm import LLMProvider
from app.retrieval.evaluation import CorpusDoc, EvalQuery, distinct_in_order
from app.retrieval.service import SearchService
from app.retrieval.types import SearchMode
from app.services.ingestion_service import IngestionService


@dataclass(frozen=True)
class AnswerCase:
    id: str
    question: str
    relevant: frozenset[str]
    status: AnswerStatus
    answer: str
    cited_keys: list[str]
    llm_called: bool
    invalid_labels: int
    unsupported_quotes: int
    faithfulness: float | None
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    error_code: str | None


@dataclass(frozen=True)
class AnswerEvalReport:
    label: str
    answerable: int
    unanswerable: int
    metrics: dict[str, float]
    counts: dict[str, int]
    cases: list[AnswerCase]
    latency_ms_mean: float
    latency_ms_p95: float
    prompt_tokens: int
    completion_tokens: int


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(label: str, cases: Sequence[AnswerCase]) -> AnswerEvalReport:
    answerable = [c for c in cases if c.relevant]
    unanswerable = [c for c in cases if not c.relevant]
    answered = [c for c in cases if c.status is AnswerStatus.ANSWERED]
    abstained = [c for c in cases if c.status is AnswerStatus.INSUFFICIENT_EVIDENCE]
    errors = [c for c in cases if c.status is AnswerStatus.ERROR]
    metrics: dict[str, float] = {}

    if answerable:
        metrics["answer_rate"] = sum(1 for c in answerable if c in answered) / len(answerable)
        metrics["false_abstention_rate"] = sum(
            1 for c in answerable if c in abstained
        ) / len(answerable)
    if unanswerable:
        metrics["abstention_recall"] = sum(1 for c in unanswerable if c in abstained) / len(
            unanswerable
        )
        metrics["false_answer_rate"] = sum(1 for c in unanswerable if c in answered) / len(
            unanswerable
        )
    if abstained:
        metrics["abstention_precision"] = sum(1 for c in abstained if not c.relevant) / len(
            abstained
        )
    called = [c for c in cases if c.llm_called]
    if called:
        metrics["citation_validity"] = sum(
            1 for c in called if c.invalid_labels == 0 and c.unsupported_quotes == 0
        ) / len(called)

    graded = [c for c in answerable if c in answered]
    if graded:
        metrics["source_coverage"] = _mean(
            [len(set(c.cited_keys) & c.relevant) / len(c.relevant) for c in graded]
        )
        metrics["source_precision"] = _mean(
            [
                (len(set(c.cited_keys) & c.relevant) / len(c.cited_keys)) if c.cited_keys else 0.0
                for c in graded
            ]
        )
        multi = [c for c in graded if len(c.relevant) >= 2]
        if multi:
            metrics["multi_source_coverage"] = _mean(
                [len(set(c.cited_keys) & c.relevant) / len(c.relevant) for c in multi]
            )
    scores = [c.faithfulness for c in answered if c.faithfulness is not None]
    if scores:
        metrics["faithfulness"] = _mean(scores)
    if cases:
        metrics["error_rate"] = len(errors) / len(cases)

    latencies = sorted(c.latency_ms for c in cases)
    p95 = latencies[max(0, math.ceil(0.95 * len(latencies)) - 1)] if latencies else 0.0
    return AnswerEvalReport(
        label=label,
        answerable=len(answerable),
        unanswerable=len(unanswerable),
        metrics=metrics,
        counts={
            "answered": len(answered),
            "insufficient_evidence": len(abstained),
            "error": len(errors),
        },
        cases=list(cases),
        latency_ms_mean=round(_mean(latencies), 1),
        latency_ms_p95=p95,
        prompt_tokens=sum(c.prompt_tokens for c in cases),
        completion_tokens=sum(c.completion_tokens for c in cases),
    )


def run_answer_evaluation(
    session: Session,
    settings: Settings,
    *,
    owner_id: uuid.UUID,
    embedder: EmbeddingProvider | None,
    llm: LLMProvider | None,
    corpus: Sequence[CorpusDoc],
    queries: Sequence[EvalQuery],
    mode: SearchMode = SearchMode.HYBRID,
    label: str = "answers",
) -> AnswerEvalReport:
    """Ingest the corpus as notes, ask every query, and summarize. History is not saved."""
    ingestion = IngestionService(
        session, settings, storage=FileStorage(settings.upload_dir), embedder=embedder
    )
    key_by_source: dict[uuid.UUID, str] = {}
    for doc in corpus:
        key_by_source[ingestion.create_note(owner_id, doc.title, doc.text).source.id] = doc.key
    answerer = AnswerService(
        session, settings, searcher=SearchService(session, settings, embedder=embedder), llm=llm
    )

    cases: list[AnswerCase] = []
    for query in queries:
        started = time.perf_counter()
        result = answerer.ask(owner_id, query.query, mode=mode, persist=False)
        latency = (time.perf_counter() - started) * 1000
        cases.append(
            AnswerCase(
                id=query.id,
                question=query.query,
                relevant=query.relevant,
                status=result.status,
                answer=result.answer,
                cited_keys=distinct_in_order(
                    key_by_source[c.source_id] for c in result.citations
                ),
                llm_called=bool(result.diagnostics.get("llm_called")),
                invalid_labels=result.diagnostics.get("invalid_labels", 0),
                unsupported_quotes=result.diagnostics.get("unsupported_quotes", 0),
                faithfulness=result.faithfulness.score if result.faithfulness else None,
                latency_ms=round(latency, 1),
                prompt_tokens=result.prompt_tokens or 0,
                completion_tokens=result.completion_tokens or 0,
                error_code=result.error_code,
            )
        )
    return summarize(label, cases)