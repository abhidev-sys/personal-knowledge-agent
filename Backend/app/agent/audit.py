"""Audit trail for agent runs and actions. Stores hashes and counts, never question or document text."""
import hashlib
import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.db.models import AgentAudit


def question_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def record(
    session: Session,
    owner_id: uuid.UUID,
    event: str,
    *,
    intent: str | None = None,
    tool: str | None = None,
    proposal_id: uuid.UUID | None = None,
    question: str | None = None,
    flags: list[str] | None = None,
    detail: dict[str, Any] | None = None,
) -> None:
    """Add an audit row in the caller's transaction (the caller commits)."""
    session.add(
        AgentAudit(
            owner_id=owner_id,
            event=event,
            intent=intent,
            tool=tool,
            proposal_id=proposal_id,
            question_sha256=question_hash(question) if question is not None else None,
            flags=flags,
            detail=detail,
        )
    )