"""HTTP API for asking questions about saved knowledge."""
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends
from app.schemas.graph import RelatedSourceOut
from app.answering.service import AnswerResult, AnswerService
from app.api.dependencies import get_answer_service, get_current_user
from app.api.limits import BodyLimitedRoute
from app.db.models import User
from app.retrieval.citations import Citation
from app.schemas.answers import (
    AskRequest,
    AskResponse,
    CitationOut,
    EvidenceOut,
    FaithfulnessOut,
    LLMInfo,
    MemoryUsedOut,
    UsageOut,
)

router = APIRouter(prefix="/api/v1/ask", tags=["ask"], route_class=BodyLimitedRoute)

UserDep = Annotated[User, Depends(get_current_user)]
AnswerDep = Annotated[AnswerService, Depends(get_answer_service)]


def _citation(citation: Citation) -> CitationOut:
    return CitationOut(**asdict(citation))


def _response(result: AnswerResult) -> AskResponse:
    evidence = result.evidence
    faithfulness = result.faithfulness
    return AskResponse(
        status=result.status,
        answer=result.answer,
        citations=[_citation(c) for c in result.citations],
        sources_considered=[_citation(c) for c in result.sources],
        memories_used=[
            MemoryUsedOut(
                memory_id=m.memory_id,
                memory_type=m.memory_type.value,
                statement=m.statement,
                scope=m.scope,
                relevance=m.relevance,
            )
            for m in result.memories_used
        ],
        related_sources=[
            RelatedSourceOut(
                source_id=r.source_id,
                title=r.title,
                via_source_id=r.via_source_id,
                relation_type=r.relation_type,
                score=r.score,
            )
            for r in result.related
        ],
        evidence=EvidenceOut(
            verdict=evidence.verdict.value,
            coverage=evidence.coverage,
            matched_terms=evidence.matched_terms,
            missing_terms=evidence.missing_terms,
            source_count=evidence.source_count,
            chunk_count=evidence.chunk_count,
            reasons=evidence.reasons,
        ),
        faithfulness=(
            FaithfulnessOut(
                claims=faithfulness.claims,
                supported=faithfulness.supported,
                unsupported=faithfulness.unsupported,
                uncited=faithfulness.uncited,
                inferences=faithfulness.inferences,
                score=faithfulness.score,
            )
            if faithfulness
            else None
        ),
        conversation_id=result.conversation_id,
        message_id=result.message_id,
        warnings=result.warnings,
        error_code=result.error_code,
        llm=LLMInfo(provider=result.provider, model=result.model),
        usage=UsageOut(prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens),
        timings_ms=result.timings_ms,
    )


@router.post("", response_model=AskResponse)
def ask(body: AskRequest, user: UserDep, service: AnswerDep) -> AskResponse:
    """Answer from the caller's saved knowledge. Relevant memories are listed separately from
    the citations, so the user can see what shaped the answer."""
    result = service.ask(
        user.id,
        body.question,
        mode=body.mode,
        source_types=body.source_types,
        conversation_id=body.conversation_id,
        use_memory=body.use_memory,
    )
    return _response(result)