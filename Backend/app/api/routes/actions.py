"""Propose, confirm and cancel agent actions. Nothing changes until confirm."""
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.agent import actions as action_service
from app.agent.audit import record
from app.api.dependencies import get_current_user, get_db, get_settings_dep
from app.api.limits import BodyLimitedRoute
from app.core.config import Settings
from app.db.models import AgentProposal, User
from app.schemas.actions import ProposalOut, ProposeIn

router = APIRouter(prefix="/api/v1/agent/actions", tags=["agent"], route_class=BodyLimitedRoute)

UserDep = Annotated[User, Depends(get_current_user)]
DbDep = Annotated[Session, Depends(get_db)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]


def _out(p: AgentProposal) -> ProposalOut:
    return ProposalOut(
        id=p.id,
        action_type=p.action_type,
        summary=p.summary,
        status=p.status,
        arguments=p.payload,
        result=p.result,
        expires_at=p.expires_at,
        decided_at=p.decided_at,
    )


@router.post("", response_model=ProposalOut, status_code=201)
def propose(body: ProposeIn, user: UserDep, db: DbDep, settings: SettingsDep) -> ProposalOut:
    """Describe an action. It is stored for review and does NOT run."""
    proposal = action_service.propose(db, settings, user.id, body.action_type, body.arguments)
    record(db, user.id, "proposed", tool=body.action_type, proposal_id=proposal.id)
    db.commit()
    return _out(proposal)


@router.get("/{proposal_id}", response_model=ProposalOut)
def read(proposal_id: uuid.UUID, user: UserDep, db: DbDep) -> ProposalOut:
    return _out(action_service.get_owned(db, user.id, proposal_id))


@router.post("/{proposal_id}/confirm", response_model=ProposalOut)
def confirm(proposal_id: uuid.UUID, user: UserDep, db: DbDep, settings: SettingsDep) -> ProposalOut:
    proposal = action_service.confirm(db, settings, user.id, proposal_id)
    record(db, user.id, "executed", tool=proposal.action_type, proposal_id=proposal.id, detail={"status": proposal.status})
    db.commit()
    return _out(proposal)


@router.post("/{proposal_id}/cancel", response_model=ProposalOut)
def cancel(proposal_id: uuid.UUID, user: UserDep, db: DbDep) -> ProposalOut:
    proposal = action_service.cancel(db, user.id, proposal_id)
    record(db, user.id, "cancelled", tool=proposal.action_type, proposal_id=proposal.id)
    db.commit()
    return _out(proposal)