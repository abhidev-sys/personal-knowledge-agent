"""Action tools: they change data, so they only run after the user confirms a stored proposal.

Flow:  propose (validates, stores payload, status=pending)
       -> user reviews the summary
       -> confirm (status pending -> executed, runs ONCE) | cancel (pending -> cancelled)
Proposals expire after PROPOSAL_TTL_MINUTES. Payloads are fixed at proposal time; confirm never
asks the model again, so what the user reviewed is exactly what runs.
"""
import uuid
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import ConflictError, InvalidInputError, NotFoundError
from app.db.models import AgentProposal
from app.db.types import utcnow
from app.ingestion.url_safety import validate_url
from app.jobs.queue import JOB_INGEST_URL, enqueue
from app.memory.service import MemoryService
from app.services.ingestion_service import IngestionService

PROPOSAL_TTL_MINUTES = 30


class _Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AddNoteInput(_Payload):
    title: str | None = Field(default=None, max_length=500)
    content: str = Field(min_length=1, max_length=20_000)


class SaveBookmarkInput(_Payload):
    url: str = Field(min_length=1, max_length=2048)


class UpdateMemoryInput(_Payload):
    memory_id: uuid.UUID
    statement: str = Field(min_length=1, max_length=500)


@dataclass(frozen=True)
class ActionTool:
    name: str
    input_model: type[BaseModel]
    summarize: Callable[[BaseModel], str]
    execute: Callable[[Session, Settings, uuid.UUID, BaseModel], dict[str, Any]]


def _add_note_summary(args: BaseModel) -> str:
    assert isinstance(args, AddNoteInput)
    return f"Save a note '{args.title or 'Untitled'}' ({len(args.content)} characters)."


def _add_note_run(db: Session, settings: Settings, owner: uuid.UUID, args: BaseModel) -> dict[str, Any]:
    assert isinstance(args, AddNoteInput)
    from app.ingestion.storage import FileStorage

    service = IngestionService(db, settings, storage=FileStorage(settings.upload_dir), embedder=None)
    result = service.create_note(owner, args.title, args.content)
    return {"source_id": str(result.source.id), "created": result.created}


def _save_bookmark_summary(args: BaseModel) -> str:
    assert isinstance(args, SaveBookmarkInput)
    return f"Save this page for later reading: {validate_url(args.url).host}"


def _save_bookmark_run(db: Session, settings: Settings, owner: uuid.UUID, args: BaseModel) -> dict[str, Any]:
    assert isinstance(args, SaveBookmarkInput)
    from app.ingestion.storage import FileStorage

    service = IngestionService(db, settings, storage=FileStorage(settings.upload_dir))
    result = service.create_bookmark(owner, args.url)
    return {"source_id": str(result.source.id), "created": result.created}


def _update_memory_summary(args: BaseModel) -> str:
    assert isinstance(args, UpdateMemoryInput)
    return f"Change a saved memory to: '{args.statement[:200]}'"


def _update_memory_run(db: Session, settings: Settings, owner: uuid.UUID, args: BaseModel) -> dict[str, Any]:
    assert isinstance(args, UpdateMemoryInput)
    memory = MemoryService(db, settings).edit(owner, args.memory_id, statement=args.statement)
    return {"memory_id": str(memory.id), "status": memory.status.value}


ACTIONS: dict[str, ActionTool] = {
    "add_note": ActionTool("add_note", AddNoteInput, _add_note_summary, _add_note_run),
    "save_bookmark": ActionTool("save_bookmark", SaveBookmarkInput, _save_bookmark_summary, _save_bookmark_run),
    "update_memory": ActionTool("update_memory", UpdateMemoryInput, _update_memory_summary, _update_memory_run),
}


def propose(db: Session, settings: Settings, owner: uuid.UUID, action_type: str, raw: dict[str, Any]) -> AgentProposal:
    tool = ACTIONS.get(action_type)
    if tool is None:
        raise InvalidInputError(f"Unknown action: {action_type}")
    try:
        args = tool.input_model.model_validate(raw or {})
    except ValidationError as exc:
        raise InvalidInputError(f"Invalid arguments for {action_type}.") from exc
    if action_type == "save_bookmark":
        validate_url(args.url)  # refuse dangerous URLs at proposal time, not after confirmation
    proposal = AgentProposal(
        owner_id=owner,
        action_type=action_type,
        payload=args.model_dump(mode="json"),
        summary=tool.summarize(args)[:500],
        status="pending",
        expires_at=utcnow() + timedelta(minutes=PROPOSAL_TTL_MINUTES),
    )
    db.add(proposal)
    db.commit()
    return proposal


def get_owned(db: Session, owner: uuid.UUID, proposal_id: uuid.UUID) -> AgentProposal:
    proposal = db.scalar(
        select(AgentProposal).where(AgentProposal.id == proposal_id, AgentProposal.owner_id == owner)
    )
    if proposal is None:  # missing or someone else's: the same answer
        raise NotFoundError("Proposal not found.")
    return proposal


def cancel(db: Session, owner: uuid.UUID, proposal_id: uuid.UUID) -> AgentProposal:
    proposal = get_owned(db, owner, proposal_id)
    if proposal.status != "pending":
        raise ConflictError("Only a pending proposal can be cancelled.")
    proposal.status = "cancelled"
    proposal.decided_at = utcnow()
    db.commit()
    return proposal


def confirm(db: Session, settings: Settings, owner: uuid.UUID, proposal_id: uuid.UUID) -> AgentProposal:
    """Run the stored action exactly once. A second confirm is refused, not repeated."""
    proposal = get_owned(db, owner, proposal_id)
    if proposal.status != "pending":
        raise ConflictError("This proposal was already decided.")
    if _aware(proposal.expires_at) <= utcnow():
        proposal.status = "expired"
        db.commit()
        raise ConflictError("This proposal has expired. Ask again.")

    # Claim it atomically: only one request can move pending -> executed.
    claimed = db.execute(
        update(AgentProposal)
        .where(AgentProposal.id == proposal.id, AgentProposal.status == "pending")
        .values(status="executed", decided_at=utcnow())
    )
    db.commit()
    if claimed.rowcount != 1:
        raise ConflictError("This proposal was already decided.")

    tool = ACTIONS[proposal.action_type]
    args = tool.input_model.model_validate(proposal.payload)
    try:
        result = tool.execute(db, settings, owner, args)
        proposal.result = result
        db.commit()
    except Exception as exc:
        db.rollback()
        failed = db.get(AgentProposal, proposal.id)
        if failed is not None:
            failed.status = "failed"
            failed.result = {"error": type(exc).__name__}
            db.commit()
        raise
    return proposal


def _aware(value):
    return value if value.tzinfo else value.replace(tzinfo=utcnow().tzinfo)