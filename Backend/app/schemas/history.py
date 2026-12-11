"""Response models for conversation history."""
import uuid
from datetime import datetime

from pydantic import BaseModel

from app.db.enums import AnswerStatus, MemoryStatus, MessageRole


class ConversationSummary(BaseModel):
    id: uuid.UUID
    title: str | None
    created_at: datetime
    updated_at: datetime
    message_count: int


class ConversationList(BaseModel):
    items: list[ConversationSummary]
    total: int
    limit: int
    offset: int


class CitedPassage(BaseModel):
    label: int
    source_id: uuid.UUID
    source_title: str
    page_number: int | None
    section_heading: str | None
    excerpt: str


class MemoryRef(BaseModel):
    """A memory that shaped an answer. The statement is the memory's CURRENT text."""

    memory_id: uuid.UUID
    statement: str | None
    status: MemoryStatus | None


class MessageOut(BaseModel):
    id: uuid.UUID
    role: MessageRole
    content: str
    answer_status: AnswerStatus | None
    created_at: datetime
    citations: list[CitedPassage]
    memories: list[MemoryRef]


class ConversationDetail(BaseModel):
    id: uuid.UUID
    title: str | None
    created_at: datetime
    updated_at: datetime
    messages: list[MessageOut]