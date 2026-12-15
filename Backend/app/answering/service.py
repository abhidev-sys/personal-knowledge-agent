"""Answer questions from the user's saved knowledge, with memory kept separate from evidence.

Order: validate -> privacy gate -> search -> build context -> assess evidence (abstain here when
there is none: no model call) -> pick relevant memories -> generate -> validate citations ->
check faithfulness -> save history and which memories were used.
"""
import logging
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.answering.evidence import (
    EvidenceAssessment,
    Verdict,
    assess_evidence,
    insufficient_message,
    partial_warning,
)
from app.answering.faithfulness import FaithfulnessReport, check_faithfulness
from app.answering.prompts import build_messages
from app.core.config import Settings
from app.core.exceptions import (
    InvalidInputError,
    NotFoundError,
    PermissionDeniedError,
    ProviderUnavailableError,
)
from app.db.enums import AnswerStatus, MemoryMode, MessageRole, SourceType
from app.db.models import Conversation, Message, MessageCitation, MessageMemory, UserSettings
from app.db.types import utcnow
from app.ingestion.text import normalize_text
from app.memory.retrieval import RelevantMemory, relevant_memories
from app.providers.llm import LLMProvider, LLMResponse
from app.retrieval.citations import CITATION_RE, Citation, validate_citations
from app.retrieval.context import ContextBundle, build_context
from app.retrieval.service import SearchService
from app.retrieval.types import SearchMode

log = logging.getLogger("pka.answering")

INSUFFICIENT_PREFIX = "INSUFFICIENT_EVIDENCE"
MAX_ANSWER_CHARS = 10_000
MAX_ABSTAIN_REASON_CHARS = 300

DEGRADED_TEXT = {
    "llm_not_configured": (
        "No language model is configured, so I can't write an answer. "
        "These are the most relevant passages from your saved sources."
    ),
    "llm_unavailable": (
        "The language model isn't available right now, so I can't write an answer. "
        "These are the most relevant passages from your saved sources."
    ),
    "empty_answer": (
        "The language model returned an empty answer. "
        "These are the most relevant passages from your saved sources."
    ),
    "citations_failed": (
        "I couldn't produce an answer that I could verify against your sources, so I'm not "
        "showing one. These are the most relevant passages instead."
    ),
}


class _LLMFailure(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class AnswerResult:
    status: AnswerStatus
    answer: str
    citations: list[Citation]
    sources: list[Citation]
    evidence: EvidenceAssessment
    memories_used: list[RelevantMemory] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error_code: str | None = None
    faithfulness: FaithfulnessReport | None = None
    provider: str | None = None
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    conversation_id: uuid.UUID | None = None
    message_id: uuid.UUID | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, int] = field(default_factory=dict)
    related: list = field(default_factory=list)


class AnswerService:
    def __init__(
        self,
        session: Session,
        settings: Settings,
        *,
        searcher: SearchService,
        llm: LLMProvider | None,
    ) -> None:
        self.session = session
        self.settings = settings
        self.searcher = searcher
        self.llm = llm

    def ask(
        self,
        owner_id: uuid.UUID,
        question: str,
        *,
        mode: SearchMode = SearchMode.HYBRID,
        source_types: Sequence[SourceType] | None = None,
        conversation_id: uuid.UUID | None = None,
        persist: bool | None = None,
        use_memory: bool = True,
    ) -> AnswerResult:
        started = time.perf_counter()
        cleaned = self._clean_question(question)
        conversation = self._conversation(owner_id, conversation_id)
        user_settings = self.session.get(UserSettings, owner_id)
        self._check_privacy(user_settings)

        cfg = self.settings
        timings: dict[str, float] = {}
        stage = time.perf_counter()
        search = self.searcher.search(
            owner_id,
            cleaned,
            mode=mode,
            limit=max(cfg.context_max_chunks * 2, 10),
            source_types=source_types,
        )
        timings["search"] = _ms(stage)
        bundle = build_context(
            search.results,
            max_chars=cfg.context_max_chars,
            max_chunks=cfg.context_max_chunks,
            max_per_source=cfg.context_max_per_source,
        )
        evidence = assess_evidence(
            cleaned,
            bundle,
            min_coverage=cfg.answer_min_coverage,
            strong_coverage=cfg.answer_strong_coverage,
        )
        memories: list[RelevantMemory] = []
        mode_is_off = user_settings is not None and user_settings.memory_mode is MemoryMode.OFF
        if use_memory and not mode_is_off:
            memories = relevant_memories(self.session, cfg, owner_id, cleaned)

        result = self._respond(cleaned, bundle, evidence, list(search.warnings), timings, memories)
        if result.citations:
            from app.graph.related import related_for_sources

            cited_ids = list({c.source_id for c in result.citations})
            related = related_for_sources(self.session, owner_id, cited_ids)
            result = replace(result, related=related)
        timings["total"] = _ms(started)
        result = replace(result, timings_ms=timings)
        if self._should_persist(user_settings, persist):
            result = self._persist(owner_id, cleaned, result, conversation, timings["total"])

        log.info(
            "answer",
            extra={
                "ctx": {
                    "status": result.status.value,
                    "verdict": evidence.verdict.value,
                    "coverage": evidence.coverage,
                    "chunks": evidence.chunk_count,
                    "citations": len(result.citations),
                    "memories": len(result.memories_used),
                    "error_code": result.error_code,
                    "total_ms": timings["total"],
                }
            },
        )
        return result

    # ----------------------------------------------------------------- the pipeline
    def _respond(
        self,
        question: str,
        bundle: ContextBundle,
        evidence: EvidenceAssessment,
        warnings: list[str],
        timings: dict[str, float],
        memories: list[RelevantMemory],
    ) -> AnswerResult:
        if evidence.verdict is Verdict.INSUFFICIENT:
            return AnswerResult(
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer=insufficient_message(evidence),
                citations=[],
                sources=[],
                evidence=evidence,
                memories_used=memories,
                warnings=warnings,
                diagnostics={"llm_called": 0},
            )
        sources = _source_list(bundle)
        if self.llm is None:
            return self._degraded("llm_not_configured", evidence, sources, warnings, memories)
        if evidence.verdict is Verdict.WEAK:
            warnings.append(partial_warning(evidence))

        messages = build_messages(
            question,
            bundle,
            weak=evidence.verdict is Verdict.WEAK,
            memories=[m.statement for m in memories],
        )
        stage = time.perf_counter()
        try:
            response = self._generate(messages)
        except _LLMFailure:
            return self._degraded("llm_unavailable", evidence, sources, warnings, memories)
        timings["llm"] = _ms(stage)

        text = response.text.strip()[:MAX_ANSWER_CHARS]
        if not text:
            return self._degraded(
                "empty_answer", evidence, sources, warnings, memories, response=response, llm_called=1
            )
        if text.upper().startswith(INSUFFICIENT_PREFIX):
            return self._model_abstained(text, evidence, warnings, memories, response)

        check = validate_citations(text, bundle)
        diagnostics = {
            "llm_called": 1,
            "invalid_labels": len(check.invalid_labels),
            "unsupported_quotes": len(check.unsupported_quotes),
        }
        if check.unsupported_quotes or not check.citations:
            return self._degraded(
                "citations_failed",
                evidence,
                sources,
                warnings,
                memories,
                response=response,
                llm_called=1,
                diagnostics=diagnostics,
            )
        if check.invalid_labels:
            warnings.append(
                "Some references the model produced did not match your sources and were removed."
            )
        faithfulness = check_faithfulness(
            check.cleaned_text, bundle, min_support=self.settings.answer_min_support
        )
        if faithfulness.score is not None and faithfulness.score < self.settings.answer_faithfulness_warn:
            warnings.append(
                "Some statements in this answer may not be fully supported by the cited sources. "
                "Check the excerpts."
            )
        return AnswerResult(
            status=AnswerStatus.ANSWERED,
            answer=check.cleaned_text,
            citations=check.citations,
            sources=sources,
            evidence=evidence,
            memories_used=memories,
            warnings=warnings,
            faithfulness=faithfulness,
            provider=self.llm.provider_name,
            model=response.model,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            diagnostics=diagnostics,
        )

    def _generate(self, messages: Sequence[object]) -> LLMResponse:
        if self.llm is None:
            raise RuntimeError("no language model")
        for attempt in range(1, self.settings.llm_max_attempts + 1):
            try:
                return self.llm.generate(
                    messages,  # type: ignore[arg-type]
                    max_tokens=self.settings.llm_max_tokens,
                    temperature=0.0,
                    timeout_seconds=self.settings.llm_timeout_seconds,
                )
            except ProviderUnavailableError:
                log.warning("llm_unavailable", extra={"ctx": {"attempt": attempt}})
            except Exception as exc:
                log.error("llm_failed", extra={"ctx": {"error_type": type(exc).__name__}})
                raise _LLMFailure(type(exc).__name__) from exc
        raise _LLMFailure("ProviderUnavailableError")

    def _model_abstained(
        self,
        text: str,
        evidence: EvidenceAssessment,
        warnings: list[str],
        memories: list[RelevantMemory],
        response: LLMResponse,
    ) -> AnswerResult:
        reason = CITATION_RE.sub("", text[len(INSUFFICIENT_PREFIX):]).lstrip(" :-").strip()
        message = "I couldn't find enough evidence in your saved sources to answer this."
        if reason:
            message += f" {reason[:MAX_ABSTAIN_REASON_CHARS]}"
        return AnswerResult(
            status=AnswerStatus.INSUFFICIENT_EVIDENCE,
            answer=message,
            citations=[],
            sources=[],
            evidence=evidence,
            memories_used=memories,
            warnings=warnings,
            provider=self.llm.provider_name if self.llm else None,
            model=response.model,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            diagnostics={"llm_called": 1, "invalid_labels": 0, "unsupported_quotes": 0},
        )

    def _degraded(
        self,
        code: str,
        evidence: EvidenceAssessment,
        sources: list[Citation],
        warnings: list[str],
        memories: list[RelevantMemory],
        *,
        response: LLMResponse | None = None,
        llm_called: int = 0,
        diagnostics: dict[str, int] | None = None,
    ) -> AnswerResult:
        return AnswerResult(
            status=AnswerStatus.ERROR,
            answer=DEGRADED_TEXT[code],
            citations=[],
            sources=sources,
            evidence=evidence,
            memories_used=memories,
            warnings=warnings,
            error_code=code,
            provider=self.llm.provider_name if self.llm else None,
            model=response.model if response else None,
            prompt_tokens=response.prompt_tokens if response else None,
            completion_tokens=response.completion_tokens if response else None,
            diagnostics=diagnostics or {"llm_called": llm_called},
        )

    # --------------------------------------------------------------------- helpers
    def _clean_question(self, question: str) -> str:
        cleaned = " ".join(normalize_text(question or "").split())
        if not cleaned:
            raise InvalidInputError("The question is empty.")
        limit = self.settings.search_query_max_chars
        if len(cleaned) > limit:
            raise InvalidInputError(f"The question is longer than {limit} characters.")
        return cleaned

    def _conversation(
        self, owner_id: uuid.UUID, conversation_id: uuid.UUID | None
    ) -> Conversation | None:
        if conversation_id is None:
            return None
        conversation = self.session.scalar(
            select(Conversation).where(
                Conversation.id == conversation_id, Conversation.owner_id == owner_id
            )
        )
        if conversation is None:
            raise NotFoundError("Conversation not found.")
        return conversation

    def _check_privacy(self, user_settings: UserSettings | None) -> None:
        if self.llm is None or not self.llm.is_external:
            return
        if not (user_settings and user_settings.allow_external_processing):
            raise PermissionDeniedError(
                "The configured language model is an external service. Turn on external processing "
                "in your privacy settings to send questions and excerpts to it."
            )

    @staticmethod
    def _should_persist(user_settings: UserSettings | None, persist: bool | None) -> bool:
        if persist is not None:
            return persist
        return True if user_settings is None else bool(user_settings.persist_conversations)

    def _persist(
        self,
        owner_id: uuid.UUID,
        question: str,
        result: AnswerResult,
        conversation: Conversation | None,
        latency_ms: float,
    ) -> AnswerResult:
        try:
            if conversation is None:
                conversation = Conversation(owner_id=owner_id, title=question[:80])
                self.session.add(conversation)
                self.session.flush()
            user_message = Message(
                conversation_id=conversation.id,
                owner_id=owner_id,
                role=MessageRole.USER,
                content=question,
            )
            assistant = Message(
                conversation_id=conversation.id,
                owner_id=owner_id,
                role=MessageRole.ASSISTANT,
                content=result.answer,
                answer_status=result.status,
                provider=result.provider,
                model=result.model,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                latency_ms=int(latency_ms),
            )
            self.session.add_all([user_message, assistant])
            self.session.flush()
            for citation in result.citations:
                self.session.add(
                    MessageCitation(
                        message_id=assistant.id,
                        owner_id=owner_id,
                        citation_index=citation.label,
                        source_id=citation.source_id,
                        chunk_id=citation.chunk_id,
                        source_title=citation.source_title[:500],
                        page_number=citation.page_number,
                        section_heading=citation.section_heading,
                        excerpt=citation.excerpt,
                    )
                )
            # Which memories shaped this answer (their text lives in the memory table).
            for memory in result.memories_used:
                self.session.add(
                    MessageMemory(
                        message_id=assistant.id, memory_id=memory.memory_id, owner_id=owner_id
                    )
                )
            conversation.updated_at = utcnow()
            self.session.commit()
            return replace(result, conversation_id=conversation.id, message_id=assistant.id)
        except Exception:
            self.session.rollback()
            log.error("conversation_save_failed", exc_info=True)
            return replace(
                result,
                warnings=[*result.warnings, "This exchange could not be saved to your history."],
            )


def _source_list(bundle: ContextBundle) -> list[Citation]:
    markers = "".join(f"[{entry.label}]" for entry in bundle.entries)
    return validate_citations(markers, bundle).citations


def _ms(since: float) -> float:
    return round((time.perf_counter() - since) * 1000, 1)