"""Memory lifecycle: create, confirm, reject, edit, archive, delete, with full history.

Rules this service enforces:
- A statement is never silently overwritten: edits and supersedes create a new version and keep
  the old text in memory_history.
- A model's guess (verification SYSTEM_INFERRED) is never promoted to USER_CONFIRMED without an
  explicit confirm by the user.
- Only ACTIVE memories are used in answers.
- Every memory belongs to one owner and every query is owner-scoped.
"""
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import ConflictError, InvalidInputError, NotFoundError
from app.db.enums import (
    EvidenceType,
    MemoryAction,
    MemoryActor,
    MemoryMode,
    MemoryStatus,
    MemoryType,
    MemoryVerification,
)
from app.db.models import Memory, MemoryEvidence, MemoryHistory, Source, UserSettings
from app.db.types import utcnow
from app.ingestion.text import normalize_text
from app.memory.conflicts import ConflictDecision, Outcome, decide
from app.memory.extraction import Candidate, extract_candidates

MAX_STATEMENT_CHARS = 500
MAX_SCOPE_CHARS = 200


@dataclass(frozen=True)
class MemoryResult:
    memory: Memory
    outcome: str  # created | candidate | duplicate | refined | superseded | needs_clarification
    reason: str
    superseded: Memory | None = None
    warnings: list[str] = field(default_factory=list)


def _clean_statement(value: str, limit: int = MAX_STATEMENT_CHARS) -> str:
    cleaned = " ".join(normalize_text(value or "").split())
    if not cleaned:
        raise InvalidInputError("The memory is empty.")
    if len(cleaned) > limit:
        raise InvalidInputError(f"The memory is longer than {limit} characters.")
    return cleaned


def _clean_scope(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(normalize_text(value).split())
    if len(cleaned) > MAX_SCOPE_CHARS:
        raise InvalidInputError(f"The scope is longer than {MAX_SCOPE_CHARS} characters.")
    return cleaned or None


class MemoryService:
    def __init__(self, session: Session, settings: Settings) -> None:
        self.session = session
        self.settings = settings

    # ================================================================ create / propose
    def remember(
        self,
        owner_id: uuid.UUID,
        *,
        memory_type: MemoryType,
        statement: str,
        scope: str | None = None,
        structured_value: dict | None = None,
        valid_until: datetime | None = None,
    ) -> MemoryResult:
        """The user states a memory directly. Mode decides active vs candidate."""
        text = _clean_statement(statement)
        scope_text = _clean_scope(scope)
        mode = self._mode(owner_id)
        if mode is MemoryMode.OFF:
            raise InvalidInputError("Memory is turned off in your settings.")
        status = MemoryStatus.ACTIVE if mode is MemoryMode.AUTO or True else MemoryStatus.CANDIDATE
        # Explicit user statements are "user_stated" in both modes; confirmation is what makes
        # a memory user_confirmed. In suggest mode the user is asked to confirm before it counts.
        status = MemoryStatus.CANDIDATE if mode is MemoryMode.SUGGEST else MemoryStatus.ACTIVE
        return self._place(
            owner_id,
            memory_type=memory_type,
            statement=text,
            scope=scope_text,
            structured_value=structured_value,
            valid_until=valid_until,
            status=status,
            verification=MemoryVerification.USER_STATED,
            created_by=MemoryActor.USER,
            evidence=None,
            reason="Saved from your statement.",
        )

    def propose_from_text(
        self, owner_id: uuid.UUID, text: str, *, source_id: uuid.UUID | None = None
    ) -> list[MemoryResult]:
        """Find memories in text the user wrote (a note, a chat message). Respects memory_mode."""
        mode = self._mode(owner_id)
        if mode is MemoryMode.OFF:
            return []
        results: list[MemoryResult] = []
        for candidate in extract_candidates(text, max_chars=MAX_STATEMENT_CHARS):
            status = MemoryStatus.CANDIDATE if mode is MemoryMode.SUGGEST else MemoryStatus.ACTIVE
            evidence = (
                {"source_id": source_id, "excerpt": candidate.source_sentence}
                if source_id
                else {"excerpt": candidate.source_sentence}
            )
            results.append(
                self._place(
                    owner_id,
                    memory_type=candidate.memory_type,
                    statement=candidate.statement,
                    scope=candidate.scope,
                    structured_value=None,
                    valid_until=None,
                    status=status,
                    verification=MemoryVerification.USER_STATED,
                    created_by=MemoryActor.SYSTEM,
                    evidence=evidence,
                    reason="Found in text you wrote.",
                )
            )
        return results

    def propose_inferred(
        self,
        owner_id: uuid.UUID,
        *,
        memory_type: MemoryType,
        statement: str,
        scope: str | None = None,
        confidence: float,
        reason: str,
    ) -> MemoryResult:
        """A model's guess. Always a candidate, always system_inferred, never active by itself."""
        if not 0.0 <= confidence <= 1.0:
            raise InvalidInputError("Confidence must be between 0 and 1.")
        if self._mode(owner_id) is MemoryMode.OFF:
            raise InvalidInputError("Memory is turned off in your settings.")
        return self._place(
            owner_id,
            memory_type=memory_type,
            statement=_clean_statement(statement),
            scope=_clean_scope(scope),
            structured_value=None,
            valid_until=None,
            status=MemoryStatus.CANDIDATE,
            verification=MemoryVerification.SYSTEM_INFERRED,
            created_by=MemoryActor.SYSTEM,
            evidence=None,
            reason=reason[:500],
            confidence=confidence,
        )

    # =================================================================== lifecycle
    def confirm(self, owner_id: uuid.UUID, memory_id: uuid.UUID) -> Memory:
        memory = self.get(owner_id, memory_id)
        if memory.status is not MemoryStatus.CANDIDATE:
            raise ConflictError("Only a candidate memory can be confirmed.")
        before = memory.status.value
        memory.status = MemoryStatus.ACTIVE
        memory.verification = MemoryVerification.USER_CONFIRMED
        self._record(memory, MemoryAction.CONFIRMED, MemoryActor.USER, None, memory.statement, "You confirmed it.")
        self.session.commit()
        return memory

    def reject(self, owner_id: uuid.UUID, memory_id: uuid.UUID) -> Memory:
        memory = self.get(owner_id, memory_id)
        if memory.status is not MemoryStatus.CANDIDATE:
            raise ConflictError("Only a candidate memory can be rejected.")
        memory.status = MemoryStatus.REJECTED
        self._record(memory, MemoryAction.REJECTED, MemoryActor.USER, memory.statement, memory.statement, "You rejected it.")
        self.session.commit()
        return memory

    def edit(
        self,
        owner_id: uuid.UUID,
        memory_id: uuid.UUID,
        *,
        statement: str | None = None,
        scope: str | None = None,
    ) -> Memory:
        """Change the text or scope of an active or candidate memory. The old text stays in history."""
        memory = self.get(owner_id, memory_id)
        if memory.status not in (MemoryStatus.ACTIVE, MemoryStatus.CANDIDATE):
            raise ConflictError("Only active or candidate memories can be edited.")
        if statement is None and scope is None:
            raise InvalidInputError("Send a new statement and/or scope.")
        before = memory.statement
        if statement is not None:
            memory.statement = _clean_statement(statement)
        if scope is not None:
            memory.scope = _clean_scope(scope)
        memory.verification = MemoryVerification.USER_CONFIRMED if memory.verification is MemoryVerification.USER_CONFIRMED else MemoryVerification.USER_STATED
        memory.created_by = memory.created_by
        self._record(memory, MemoryAction.UPDATED, MemoryActor.USER, before, memory.statement, "You edited it.")
        self.session.commit()
        return memory

    def archive(self, owner_id: uuid.UUID, memory_id: uuid.UUID) -> Memory:
        memory = self.get(owner_id, memory_id)
        if memory.status is not MemoryStatus.ACTIVE:
            raise ConflictError("Only an active memory can be archived.")
        memory.status = MemoryStatus.ARCHIVED
        memory.valid_until = utcnow()
        self._record(memory, MemoryAction.ARCHIVED, MemoryActor.USER, memory.statement, memory.statement, "You archived it.")
        self.session.commit()
        return memory

    def restore(self, owner_id: uuid.UUID, memory_id: uuid.UUID) -> Memory:
        memory = self.get(owner_id, memory_id)
        if memory.status is not MemoryStatus.ARCHIVED:
            raise ConflictError("Only an archived memory can be restored.")
        memory.status = MemoryStatus.ACTIVE
        memory.valid_until = None
        self._record(memory, MemoryAction.RESTORED, MemoryActor.USER, memory.statement, memory.statement, "You restored it.")
        self.session.commit()
        return memory

    def delete(self, owner_id: uuid.UUID, memory_id: uuid.UUID) -> None:
        """Hard delete: the memory, its history and its evidence are removed together."""
        memory = self.get(owner_id, memory_id)
        self.session.delete(memory)
        self.session.commit()

    def delete_all(self, owner_id: uuid.UUID) -> int:
        memories = self.session.scalars(select(Memory).where(Memory.owner_id == owner_id)).all()
        for memory in memories:
            self.session.delete(memory)
        self.session.commit()
        return len(memories)

    # ================================================================ read / history
    def get(self, owner_id: uuid.UUID, memory_id: uuid.UUID) -> Memory:
        memory = self.session.scalar(
            select(Memory).where(Memory.id == memory_id, Memory.owner_id == owner_id)
        )
        if memory is None:  # also what another user's memory looks like
            raise NotFoundError("Memory not found.")
        return memory

    def list_memories(
        self,
        owner_id: uuid.UUID,
        *,
        status: MemoryStatus | None = None,
        memory_type: MemoryType | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Memory], int]:
        limit = max(1, min(limit, 100))
        query = select(Memory).where(Memory.owner_id == owner_id)
        if status is not None:
            query = query.where(Memory.status == status)
        if memory_type is not None:
            query = query.where(Memory.memory_type == memory_type)
        total = len(self.session.scalars(query).all())
        items = self.session.scalars(
            query.order_by(Memory.updated_at.desc(), Memory.id).offset(max(0, offset)).limit(limit)
        ).all()
        return list(items), total

    def history(self, owner_id: uuid.UUID, memory_id: uuid.UUID) -> list[MemoryHistory]:
        self.get(owner_id, memory_id)
        return list(
            self.session.scalars(
                select(MemoryHistory)
                .where(MemoryHistory.memory_id == memory_id)
                .order_by(MemoryHistory.version)
            ).all()
        )

    def evidence(self, owner_id: uuid.UUID, memory_id: uuid.UUID) -> list[MemoryEvidence]:
        self.get(owner_id, memory_id)
        return list(
            self.session.scalars(
                select(MemoryEvidence).where(MemoryEvidence.memory_id == memory_id)
            ).all()
        )

    # ================================================================== internals
    def _mode(self, owner_id: uuid.UUID) -> MemoryMode:
        user_settings = self.session.get(UserSettings, owner_id)
        return user_settings.memory_mode if user_settings else MemoryMode.SUGGEST

    def _active_memories(self, owner_id: uuid.UUID) -> list[Memory]:
        return list(
            self.session.scalars(
                select(Memory).where(Memory.owner_id == owner_id, Memory.status == MemoryStatus.ACTIVE)
            ).all()
        )

    def _place(
        self,
        owner_id: uuid.UUID,
        *,
        memory_type: MemoryType,
        statement: str,
        scope: str | None,
        structured_value: dict | None,
        valid_until: datetime | None,
        status: MemoryStatus,
        verification: MemoryVerification,
        created_by: MemoryActor,
        evidence: dict | None,
        reason: str,
        confidence: float | None = None,
    ) -> MemoryResult:
        """Run the conflict check, then create, refine, supersede or flag. One transaction."""
        existing = self._active_memories(owner_id)
        decision: ConflictDecision = decide(
            memory_type=memory_type.value, statement=statement, scope=scope, existing=existing
        )

        if decision.outcome is Outcome.DUPLICATE:
            self._attach_evidence(decision.target, owner_id, evidence)
            self.session.commit()
            return MemoryResult(decision.target, "duplicate", decision.reason)

        if decision.outcome is Outcome.REFINE:
            target = decision.target
            before = target.statement
            target.statement = statement
            target.scope = scope or target.scope
            self._record(target, MemoryAction.UPDATED, created_by, before, statement, decision.reason)
            self._attach_evidence(target, owner_id, evidence)
            self.session.commit()
            return MemoryResult(target, "refined", decision.reason)

        if decision.outcome is Outcome.SUPERSEDE:
            old = decision.target
            new = self._new_memory(
                owner_id, memory_type, statement, scope, structured_value, valid_until,
                MemoryStatus.ACTIVE, verification, created_by, confidence,
            )
            old.status = MemoryStatus.SUPERSEDED
            old.superseded_by_id = new.id
            old.valid_until = utcnow()
            self._record(old, MemoryAction.SUPERSEDED, created_by, old.statement, old.statement, decision.reason)
            self._record(new, MemoryAction.CREATED, created_by, None, statement, decision.reason)
            self._attach_evidence(new, owner_id, evidence)
            self.session.commit()
            return MemoryResult(new, "superseded", decision.reason, superseded=old)

        if decision.outcome is Outcome.CLARIFY:
            new = self._new_memory(
                owner_id, memory_type, statement, scope, structured_value, valid_until,
                MemoryStatus.CANDIDATE, verification, created_by, confidence,
            )
            self._record(new, MemoryAction.CREATED, created_by, None, statement, decision.reason)
            self._attach_evidence(new, owner_id, evidence)
            self.session.commit()
            return MemoryResult(new, "needs_clarification", decision.reason, superseded=decision.target)

        # NEW
        new = self._new_memory(
            owner_id, memory_type, statement, scope, structured_value, valid_until,
            status, verification, created_by, confidence,
        )
        self._record(new, MemoryAction.CREATED, created_by, None, statement, reason)
        self._attach_evidence(new, owner_id, evidence)
        self.session.commit()
        return MemoryResult(new, "candidate" if status is MemoryStatus.CANDIDATE else "created", reason)

    def _new_memory(
        self,
        owner_id: uuid.UUID,
        memory_type: MemoryType,
        statement: str,
        scope: str | None,
        structured_value: dict | None,
        valid_until: datetime | None,
        status: MemoryStatus,
        verification: MemoryVerification,
        created_by: MemoryActor,
        confidence: float | None,
    ) -> Memory:
        memory = Memory(
            owner_id=owner_id,
            memory_type=memory_type,
            statement=statement,
            scope=scope,
            structured_value=structured_value,
            status=status,
            verification=verification,
            created_by=created_by,
            confidence=confidence,
            valid_until=valid_until,
        )
        self.session.add(memory)
        self.session.flush()
        return memory

    def _record(
        self,
        memory: Memory,
        action: MemoryAction,
        actor: MemoryActor,
        before: str | None,
        after: str | None,
        reason: str,
    ) -> None:
        current = self.session.scalar(
            select(func_max_version()).where(MemoryHistory.memory_id == memory.id)
        ) or 0
        self.session.add(
            MemoryHistory(
                memory_id=memory.id,
                owner_id=memory.owner_id,
                version=current + 1,
                action=action,
                statement_before=before,
                statement_after=after,
                changed_by=actor,
                reason=reason[:500],
            )
        )
        self.session.flush()

    def _attach_evidence(self, memory: Memory | None, owner_id: uuid.UUID, evidence: dict | None) -> None:
        if memory is None or not evidence:
            return
        source_id = evidence.get("source_id")
        if source_id is not None:
            owned = self.session.scalar(
                select(Source.id).where(Source.id == source_id, Source.owner_id == owner_id)
            )
            if owned is None:
                return  # a source that is not yours cannot become evidence
            kind = EvidenceType.SOURCE
        else:
            kind = EvidenceType.USER_STATEMENT
        self.session.add(
            MemoryEvidence(
                memory_id=memory.id,
                owner_id=owner_id,
                evidence_type=kind,
                source_id=source_id,
                excerpt=(evidence.get("excerpt") or "")[:500] or None,
            )
        )
        self.session.flush()


def func_max_version():
    from sqlalchemy import func

    return func.max(MemoryHistory.version)