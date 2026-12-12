"""Request and response models for the agent endpoint."""
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=5000)


class TraceOut(BaseModel):
    name: str
    detail: dict[str, Any]
    ms: float


class AgentResponse(BaseModel):
    intent: str
    confidence: float
    response: str
    data: dict[str, Any]
    injection_flags: list[str]
    trace: list[TraceOut]