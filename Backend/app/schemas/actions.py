"""Request and response models for action proposals."""
import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ProposeIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_type: str = Field(min_length=1, max_length=32)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ProposalOut(BaseModel):
    id: uuid.UUID
    action_type: str
    summary: str
    status: str
    arguments: dict[str, Any]
    result: dict[str, Any] | None
    expires_at: datetime
    decided_at: datetime | None