"""Request and response models for the memory API."""
import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.db.enums import MemoryAction, MemoryActor, MemoryStatus, MemoryType, MemoryVerification


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MemoryCreate(_Strict):
    memory_type: MemoryType
    statement: str = Field(min_length=1, max_length=500)
    scope: str | None = Field(default=None, max_length=200)


class MemoryEdit(_Strict):
    statement: str | None = Field(default=None, min_length=1, max_length=500)
    scope: str | None = Field(default=None, max_length=200)


class TextProposal(_Strict):
    text: str = Field(min_length=1, max_length=20_000)
    source_id: uuid.UUID | None = None


class MemoryOut(BaseModel):
    id: uuid.UUID
    memory_type: MemoryType
    statement: str
    scope: str | None
    status: MemoryStatus
    verification: MemoryVerification
    created_by: MemoryActor
    confidence: float | None
    superseded_by_id: uuid.UUID | None
    valid_from: datetime | None
    valid_until: datetime | None
    created_at: datetime
    updated_at: datetime


class MemoryList(BaseModel):
    items: list[MemoryOut]
    total: int
    limit: int
    offset: int


class MemoryResultOut(BaseModel):
    memory: MemoryOut
    outcome: str
    reason: str
    superseded_id: uuid.UUID | None = None


class HistoryOut(BaseModel):
    version: int
    action: MemoryAction
    statement_before: str | None
    statement_after: str | None
    changed_by: MemoryActor
    reason: str | None
    created_at: datetime


class EvidenceOutMemory(BaseModel):
    evidence_type: str
    source_id: uuid.UUID | None
    excerpt: str | None
    created_at: datetime