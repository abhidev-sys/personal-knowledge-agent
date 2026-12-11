"""Conversation history: list, read, delete, and retention purge. Every query is owner-scoped."""
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from app.db.enums import MemoryStatus, MessageRole
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session
from sqlalchemy import case, delete, func, select
from app.core.exceptions import NotFoundError
from app.db.enums import MemoryStatus
from app.db.models import Conversation, Memory, Message, MessageCitation, MessageMemory, UserSettings
from app.db.types import utcnow


@dataclass(frozen=True)
class MessageView:
    message: Message
    citations: list[MessageCitation]
    memories: list[tuple[uuid.UUID, str | None, MemoryStatus | None]]


@dataclass(frozen=True)
class ConversationView:
    conversation: Conversation
    messages: list[MessageView]


def list_conversations(
    session: Session, owner_id: uuid.UUID, limit: int = 50, offset: int = 0
) -> tuple[list[tuple[Conversation, int]], int]:
    limit = max(1, min(limit, 100))
    offset = max(0, offset)
    total = session.scalar(
        select(func.count()).select_from(Conversation).where(Conversation.owner_id == owner_id)
    ) or 0
    rows = session.execute(
        select(Conversation, func.count(Message.id))
        .outerjoin(Message, Message.conversation_id == Conversation.id)
        .where(Conversation.owner_id == owner_id)
        .group_by(Conversation.id)
        .order_by(Conversation.updated_at.desc(), Conversation.id)
        .offset(offset)
        .limit(limit)
    ).all()
    return [(conversation, count) for conversation, count in rows], total


def get_conversation(session: Session, owner_id: uuid.UUID, conversation_id: uuid.UUID) -> ConversationView:
    conversation = _owned(session, owner_id, conversation_id)
    messages = session.scalars(
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(
            Message.created_at,
            case((Message.role == MessageRole.USER, 0), else_=1),
            Message.id,
        )
    ).all()
    ids = [m.id for m in messages]
    citations: dict[uuid.UUID, list[MessageCitation]] = defaultdict(list)
    memories: dict[uuid.UUID, list[tuple[uuid.UUID, str | None, MemoryStatus | None]]] = defaultdict(list)
    if ids:
        for citation in session.scalars(
            select(MessageCitation)
            .where(MessageCitation.message_id.in_(ids))
            .order_by(MessageCitation.citation_index)
        ):
            citations[citation.message_id].append(citation)
        for message_id, memory_id, statement, status in session.execute(
            select(MessageMemory.message_id, MessageMemory.memory_id, Memory.statement, Memory.status)
            .outerjoin(Memory, Memory.id == MessageMemory.memory_id)
            .where(MessageMemory.message_id.in_(ids))
        ).all():
            memories[message_id].append((memory_id, statement, status))
    views = [
        MessageView(m, citations.get(m.id, []), memories.get(m.id, [])) for m in messages
    ]
    return ConversationView(conversation, views)


def delete_conversation(session: Session, owner_id: uuid.UUID, conversation_id: uuid.UUID) -> None:
    conversation = _owned(session, owner_id, conversation_id)
    session.delete(conversation)  # messages, citations and memory links cascade in the database
    session.commit()


def delete_all(session: Session, owner_id: uuid.UUID) -> int:
    result = session.execute(delete(Conversation).where(Conversation.owner_id == owner_id))
    session.commit()
    return result.rowcount or 0


def purge_expired(session: Session, now: datetime | None = None) -> int:
    """Delete conversations older than each user's retention setting. Users without one keep history."""
    now = now or utcnow()
    rows = session.execute(
        select(UserSettings.user_id, UserSettings.conversation_retention_days).where(
            UserSettings.conversation_retention_days.is_not(None)
        )
    ).all()
    deleted = 0
    for owner_id, days in rows:
        cutoff = now - timedelta(days=days)
        result = session.execute(
            delete(Conversation).where(
                Conversation.owner_id == owner_id, Conversation.updated_at < cutoff
            )
        )
        deleted += result.rowcount or 0
    session.commit()
    return deleted


def _owned(session: Session, owner_id: uuid.UUID, conversation_id: uuid.UUID) -> Conversation:
    conversation = session.scalar(
        select(Conversation).where(Conversation.id == conversation_id, Conversation.owner_id == owner_id)
    )
    if conversation is None:  # the same answer whether it is missing or belongs to someone else
        raise NotFoundError("Conversation not found.")
    return conversation