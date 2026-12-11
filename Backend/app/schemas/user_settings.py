"""Request and response models for user settings."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.db.enums import MemoryMode

Provider = Literal["ollama", "cloud", "none"]


class SettingsOut(BaseModel):
    llm_provider: str
    llm_model: str | None
    embedding_provider: str
    embedding_model: str | None
    allow_external_processing: bool
    memory_mode: MemoryMode
    persist_conversations: bool
    conversation_retention_days: int | None
    weekly_digest_enabled: bool
    digest_period_days: int
    updated_at: datetime


class SettingsPatch(BaseModel):
    """Send only the fields you want to change. Use null to clear a nullable field."""

    model_config = ConfigDict(extra="forbid")

    llm_provider: Provider | None = None
    llm_model: str | None = Field(default=None, max_length=100)
    embedding_provider: Provider | None = None
    embedding_model: str | None = Field(default=None, max_length=100)
    allow_external_processing: bool | None = None
    memory_mode: MemoryMode | None = None
    persist_conversations: bool | None = None
    conversation_retention_days: int | None = Field(default=None, ge=1, le=3650)
    weekly_digest_enabled: bool | None = None
    digest_period_days: int | None = Field(default=None, ge=1, le=90)