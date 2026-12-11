"""Account-level operations: full data export, password change and account deletion."""
import logging
import uuid
from collections import defaultdict
from datetime import datetime
from typing import Any

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.exceptions import InvalidInputError, NotFoundError, PermissionDeniedError
from app.db.models import (
    Conversation,
    Memory,
    MemoryEvidence,
    MemoryHistory,
    Message,
    MessageCitation,
    MessageMemory,
    Source,
    SourceTag,
    Tag,
    User,
    UserCredential,
)
from app.db.types import utcnow
from app.ingestion.storage import FileStorage
from app.core.config import Settings
from app.services.auth import AuthService, check_password_policy
from app.services.user_settings import get_settings_row

log = logging.getLogger("pka.account")
EXPORT_FORMAT_VERSION = 1
_hasher = PasswordHasher()


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _password_matches(stored: str, candidate: str) -> bool:
    try:
        return _hasher.verify(stored, candidate)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def export_user_data(session: Session, owner_id: uuid.UUID) -> dict[str, Any]:
    """Everything the user owns, as plain JSON. Never includes password hashes or session tokens."""
    user = session.get(User, owner_id)
    if user is None:
        raise NotFoundError("Account not found.")
    settings_row = get_settings_row(session, owner_id)

    tags: dict[uuid.UUID, list[str]] = defaultdict(list)
    for source_id, name in session.execute(
        select(SourceTag.source_id, Tag.name).join(Tag, Tag.id == SourceTag.tag_id).where(
            SourceTag.owner_id == owner_id
        )
    ).all():
        tags[source_id].append(name)
    sources = session.scalars(
        select(Source).where(Source.owner_id == owner_id).order_by(Source.created_at, Source.id)
    ).all()

    history: dict[uuid.UUID, list[dict[str, Any]]] = defaultdict(list)
    for row in session.scalars(
        select(MemoryHistory).where(MemoryHistory.owner_id == owner_id).order_by(MemoryHistory.version)
    ):
        history[row.memory_id].append(
            {
                "version": row.version,
                "action": row.action.value,
                "statement_before": row.statement_before,
                "statement_after": row.statement_after,
                "changed_by": row.changed_by.value,
                "reason": row.reason,
                "created_at": _iso(row.created_at),
            }
        )
    evidence: dict[uuid.UUID, list[dict[str, Any]]] = defaultdict(list)
    for row in session.scalars(select(MemoryEvidence).where(MemoryEvidence.owner_id == owner_id)):
        evidence[row.memory_id].append(
            {
                "type": row.evidence_type.value,
                "source_id": str(row.source_id) if row.source_id else None,
                "excerpt": row.excerpt,
            }
        )
    memories = session.scalars(
        select(Memory).where(Memory.owner_id == owner_id).order_by(Memory.created_at, Memory.id)
    ).all()

    citations: dict[uuid.UUID, list[dict[str, Any]]] = defaultdict(list)
    for c in session.scalars(select(MessageCitation).where(MessageCitation.owner_id == owner_id)):
        citations[c.message_id].append(
            {
                "label": c.citation_index,
                "source_id": str(c.source_id),
                "source_title": c.source_title,
                "page_number": c.page_number,
                "section_heading": c.section_heading,
                "excerpt": c.excerpt,
            }
        )
    message_memories: dict[uuid.UUID, list[str]] = defaultdict(list)
    for link in session.scalars(select(MessageMemory).where(MessageMemory.owner_id == owner_id)):
        message_memories[link.message_id].append(str(link.memory_id))
    messages: dict[uuid.UUID, list[dict[str, Any]]] = defaultdict(list)
    for m in session.scalars(
        select(Message).where(Message.owner_id == owner_id).order_by(Message.created_at, Message.id)
    ):
        messages[m.conversation_id].append(
            {
                "role": m.role.value,
                "content": m.content,
                "answer_status": m.answer_status.value if m.answer_status else None,
                "created_at": _iso(m.created_at),
                "citations": citations.get(m.id, []),
                "memory_ids": message_memories.get(m.id, []),
            }
        )
    conversations = session.scalars(
        select(Conversation).where(Conversation.owner_id == owner_id).order_by(Conversation.created_at)
    ).all()

    return {
        "format_version": EXPORT_FORMAT_VERSION,
        "exported_at": _iso(utcnow()),
        "account": {"email": user.email, "created_at": _iso(user.created_at)},
        "settings": {
            "llm_provider": settings_row.llm_provider,
            "llm_model": settings_row.llm_model,
            "embedding_provider": settings_row.embedding_provider,
            "embedding_model": settings_row.embedding_model,
            "allow_external_processing": settings_row.allow_external_processing,
            "memory_mode": settings_row.memory_mode.value,
            "persist_conversations": settings_row.persist_conversations,
            "conversation_retention_days": settings_row.conversation_retention_days,
            "weekly_digest_enabled": settings_row.weekly_digest_enabled,
            "digest_period_days": settings_row.digest_period_days,
        },
        "sources": [
            {
                "id": str(s.id),
                "type": s.source_type.value,
                "title": s.title,
                "status": s.status.value,
                "original_url": s.original_url,
                "canonical_url": s.canonical_url,
                "original_filename": s.original_filename,
                "tags": sorted(tags.get(s.id, [])),
                "content_text": s.content_text,
                "created_at": _iso(s.created_at),
            }
            for s in sources
        ],
        "memories": [
            {
                "id": str(m.id),
                "type": m.memory_type.value,
                "statement": m.statement,
                "scope": m.scope,
                "status": m.status.value,
                "verification": m.verification.value,
                "created_by": m.created_by.value,
                "created_at": _iso(m.created_at),
                "history": history.get(m.id, []),
                "evidence": evidence.get(m.id, []),
            }
            for m in memories
        ],
        "conversations": [
            {
                "id": str(c.id),
                "title": c.title,
                "created_at": _iso(c.created_at),
                "updated_at": _iso(c.updated_at),
                "messages": messages.get(c.id, []),
            }
            for c in conversations
        ],
        "notes": [
            "Original uploaded files are not included yet (planned for Phase 17).",
            "Embeddings are derived data and are not exported; they can be recreated.",
        ],
    }


def change_password(
    session: Session, settings: Settings, owner_id: uuid.UUID, current: str, new: str
) -> None:
    """Change the password and sign out every session, so the old logins stop working."""
    credential = session.get(UserCredential, owner_id)
    if credential is None:
        raise InvalidInputError("This account has no password to change.")
    if not _password_matches(credential.password_hash, current):
        raise PermissionDeniedError("The current password is incorrect.")
    check_password_policy(new)
    if new == current:
        raise InvalidInputError("Choose a different password.")
    credential.password_hash = _hasher.hash(new)
    credential.password_changed_at = utcnow()
    credential.failed_logins = 0
    credential.locked_until = None
    session.commit()
    AuthService(session, settings).revoke_all(owner_id)


def delete_account(
    session: Session, storage: FileStorage, owner_id: uuid.UUID, password: str | None
) -> None:
    """Delete the account and everything in it. Database rows cascade; uploaded files are removed after."""
    user = session.get(User, owner_id)
    if user is None:
        raise NotFoundError("Account not found.")
    credential = session.get(UserCredential, owner_id)
    if credential is not None and not _password_matches(credential.password_hash, password or ""):
        raise PermissionDeniedError("The password is incorrect.")

    paths = session.scalars(
        select(Source.storage_path).where(Source.owner_id == owner_id, Source.storage_path.is_not(None))
    ).all()
    session.execute(delete(User).where(User.id == owner_id))
    session.commit()
    for path in paths:
        try:
            storage.delete(path)
        except OSError:
            log.warning("file_cleanup_failed")  # the path is not logged: it contains user ids