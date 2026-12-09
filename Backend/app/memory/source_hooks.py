"""What happens to memories when the source they came from is deleted.

Policy (spec 4.5, stated in the docs):
- Evidence rows that point to the deleted source are removed (the database cascades them).
- A memory whose ONLY support was that source is archived, not deleted, so the user can see it
  and decide. It is archived with a reason in its history.
- A memory the user stated themselves (user_statement evidence) is kept.
- A memory with several sources keeps the remaining ones.

Call `prepare_source_delete` BEFORE the source is deleted; it decides what to archive, the
database cascade removes the evidence rows afterwards.
"""
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.enums import EvidenceType, MemoryAction, MemoryActor, MemoryStatus
from app.db.models import Memory, MemoryEvidence
from app.db.types import utcnow
from app.memory.service import MemoryService

REASON = "The source this memory came from was deleted."


def prepare_source_delete(session: Session, owner_id: uuid.UUID, source_id: uuid.UUID) -> list[uuid.UUID]:
    """Archive memories that depended only on this source. Returns their ids."""
    evidence_rows = session.scalars(
        select(MemoryEvidence).where(
            MemoryEvidence.owner_id == owner_id, MemoryEvidence.source_id == source_id
        )
    ).all()
    affected = {row.memory_id for row in evidence_rows}
    archived: list[uuid.UUID] = []
    service = MemoryService(session, settings=None)  # type: ignore[arg-type]
    for memory_id in affected:
        memory = session.get(Memory, memory_id)
        if memory is None or memory.owner_id != owner_id:
            continue
        remaining = session.scalars(
            select(MemoryEvidence).where(
                MemoryEvidence.memory_id == memory_id,
                MemoryEvidence.source_id != source_id,
            )
        ).all()
        user_said = any(r.evidence_type is EvidenceType.USER_STATEMENT for r in remaining)
        still_sourced = any(r.evidence_type is EvidenceType.SOURCE for r in remaining)
        if user_said or still_sourced or memory.status is not MemoryStatus.ACTIVE:
            continue
        memory.status = MemoryStatus.ARCHIVED
        memory.valid_until = utcnow()
        service._record(memory, MemoryAction.ARCHIVED, MemoryActor.SYSTEM, memory.statement, memory.statement, REASON)
        archived.append(memory_id)
    session.commit()
    return archived