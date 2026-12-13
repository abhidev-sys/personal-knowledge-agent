"""Run the agent on a request from the signed-in user. Every run is written to the audit trail."""
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.agent.audit import question_hash, record
from app.agent.workflow import AgentResult, AgentWorkflow
from app.answering.service import AnswerService
from app.api.dependencies import get_current_user, get_db, get_settings_dep
from app.api.limits import BodyLimitedRoute
from app.core.config import Settings
from app.db.models import User
from app.retrieval.service import SearchService
from app.schemas.agent import AgentRequest, AgentResponse, TraceOut

router = APIRouter(prefix="/api/v1/agent", tags=["agent"], route_class=BodyLimitedRoute)


def _workflow(request: Request, db: Session, settings: Settings) -> AgentWorkflow:
    searcher = SearchService(db, settings, embedder=request.app.state.embedder)
    answerer = AnswerService(db, settings, searcher=searcher, llm=request.app.state.llm)
    return AgentWorkflow(db, settings, answerer=answerer)


def _out(result: AgentResult) -> AgentResponse:
    return AgentResponse(
        intent=result.intent.value,
        confidence=result.confidence,
        response=result.response,
        data=result.data,
        injection_flags=result.injection.flags,
        trace=[TraceOut(name=s.name, detail=s.detail, ms=s.ms) for s in result.trace],
    )


@router.post("/run", response_model=AgentResponse)
def run(
    body: AgentRequest,
    request: Request,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> AgentResponse:
    result = _workflow(request, db, settings).run(user, body.text)
    record(
        db,
        user.id,
        "run",
        intent=result.intent.value,
        flags=result.injection.flags,
        question=body.text,
        detail={"steps": [s.name for s in result.trace], "confidence": result.confidence},
    )
    db.commit()
    return _out(result)