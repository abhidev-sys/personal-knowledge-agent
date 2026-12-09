"""HTTP API for memories: create, review (confirm/reject), edit, archive, restore, delete, history."""
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, get_db
from app.api.limits import BodyLimitedRoute
from app.core.config import Settings
from app.db.enums import MemoryStatus, MemoryType
from app.db.models import Memory, User
from app.memory.service import MemoryResult, MemoryService
from app.schemas.memories import (
    EvidenceOutMemory,
    HistoryOut,
    MemoryCreate,
    MemoryEdit,
    MemoryList,
    MemoryOut,
    MemoryResultOut,
    TextProposal,
)

router = APIRouter(prefix="/api/v1/memories", tags=["memories"], route_class=BodyLimitedRoute)

UserDep = Annotated[User, Depends(get_current_user)]


def _settings(response_obj) -> Settings:  # resolved via the request in the dependency below
    raise NotImplementedError  # replaced by get_memory_service


def get_memory_service(
    db: Annotated[Session, Depends(get_db)],
) -> MemoryService:
    from app.core.config import get_settings

    return MemoryService(db, get_settings())


ServiceDep = Annotated[MemoryService, Depends(get_memory_service)]


def _out(memory: Memory) -> MemoryOut:
    return MemoryOut(
        id=memory.id,
        memory_type=memory.memory_type,
        statement=memory.statement,
        scope=memory.scope,
        status=memory.status,
        verification=memory.verification,
        created_by=memory.created_by,
        confidence=memory.confidence,
        superseded_by_id=memory.superseded_by_id,
        valid_from=memory.valid_from,
        valid_until=memory.valid_until,
        created_at=memory.created_at,
        updated_at=memory.updated_at,
    )


def _result(result: MemoryResult) -> MemoryResultOut:
    return MemoryResultOut(
        memory=_out(result.memory),
        outcome=result.outcome,
        reason=result.reason,
        superseded_id=result.superseded.id if result.superseded else None,
    )


@router.post("", response_model=MemoryResultOut, status_code=201)
def create_memory(body: MemoryCreate, user: UserDep, service: ServiceDep) -> MemoryResultOut:
    """Save a memory yourself. In suggest mode it starts as a candidate until you confirm it."""
    return _result(
        service.remember(user.id, memory_type=body.memory_type, statement=body.statement, scope=body.scope)
    )


@router.post("/propose", response_model=list[MemoryResultOut])
def propose_from_text(body: TextProposal, user: UserDep, service: ServiceDep) -> list[MemoryResultOut]:
    """Find memories in text you wrote. Nothing is saved as active unless memory_mode is auto."""
    return [_result(r) for r in service.propose_from_text(user.id, body.text, source_id=body.source_id)]


@router.get("", response_model=MemoryList)
def list_memories(
    user: UserDep,
    service: ServiceDep,
    status: Annotated[MemoryStatus | None, Query()] = None,
    memory_type: Annotated[MemoryType | None, Query(alias="type")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> MemoryList:
    items, total = service.list_memories(
        user.id, status=status, memory_type=memory_type, limit=limit, offset=offset
    )
    return MemoryList(items=[_out(m) for m in items], total=total, limit=limit, offset=offset)


@router.get("/{memory_id}", response_model=MemoryOut)
def get_memory(memory_id: uuid.UUID, user: UserDep, service: ServiceDep) -> MemoryOut:
    return _out(service.get(user.id, memory_id))


@router.get("/{memory_id}/history", response_model=list[HistoryOut])
def get_history(memory_id: uuid.UUID, user: UserDep, service: ServiceDep) -> list[HistoryOut]:
    return [
        HistoryOut(
            version=h.version,
            action=h.action,
            statement_before=h.statement_before,
            statement_after=h.statement_after,
            changed_by=h.changed_by,
            reason=h.reason,
            created_at=h.created_at,
        )
        for h in service.history(user.id, memory_id)
    ]


@router.get("/{memory_id}/evidence", response_model=list[EvidenceOutMemory])
def get_evidence(memory_id: uuid.UUID, user: UserDep, service: ServiceDep) -> list[EvidenceOutMemory]:
    return [
        EvidenceOutMemory(
            evidence_type=e.evidence_type.value,
            source_id=e.source_id,
            excerpt=e.excerpt,
            created_at=e.created_at,
        )
        for e in service.evidence(user.id, memory_id)
    ]


@router.post("/{memory_id}/confirm", response_model=MemoryOut)
def confirm(memory_id: uuid.UUID, user: UserDep, service: ServiceDep) -> MemoryOut:
    return _out(service.confirm(user.id, memory_id))


@router.post("/{memory_id}/reject", response_model=MemoryOut)
def reject(memory_id: uuid.UUID, user: UserDep, service: ServiceDep) -> MemoryOut:
    return _out(service.reject(user.id, memory_id))


@router.patch("/{memory_id}", response_model=MemoryOut)
def edit(memory_id: uuid.UUID, body: MemoryEdit, user: UserDep, service: ServiceDep) -> MemoryOut:
    return _out(service.edit(user.id, memory_id, statement=body.statement, scope=body.scope))


@router.post("/{memory_id}/archive", response_model=MemoryOut)
def archive(memory_id: uuid.UUID, user: UserDep, service: ServiceDep) -> MemoryOut:
    return _out(service.archive(user.id, memory_id))


@router.post("/{memory_id}/restore", response_model=MemoryOut)
def restore(memory_id: uuid.UUID, user: UserDep, service: ServiceDep) -> MemoryOut:
    return _out(service.restore(user.id, memory_id))


@router.delete("/{memory_id}", status_code=204, response_class=Response)
def delete_memory(memory_id: uuid.UUID, user: UserDep, service: ServiceDep) -> Response:
    service.delete(user.id, memory_id)
    return Response(status_code=204)


@router.delete("", status_code=200)
def delete_all(user: UserDep, service: ServiceDep) -> dict[str, int]:
    """Delete every memory of the caller (with history and evidence)."""
    return {"deleted": service.delete_all(user.id)}