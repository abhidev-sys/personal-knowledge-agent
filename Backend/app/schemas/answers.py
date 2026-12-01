"""Request and response models for the ask API."""
import uuid

from pydantic import BaseModel, ConfigDict, Field

from app.db.enums import AnswerStatus, SourceType
from app.retrieval.types import SearchMode


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=5000)  # real limit: PKA_SEARCH_QUERY_MAX_CHARS
    mode: SearchMode = SearchMode.HYBRID
    source_types: list[SourceType] | None = Field(default=None, max_length=5)
    conversation_id: uuid.UUID | None = None  # continue a saved conversation (yours only)


class CitationOut(BaseModel):
    label: int
    source_id: uuid.UUID
    chunk_id: uuid.UUID
    source_title: str
    source_type: SourceType
    page_number: int | None
    section_heading: str | None
    char_start: int | None
    char_end: int | None
    excerpt: str


class EvidenceOut(BaseModel):
    verdict: str  # sufficient | weak | insufficient
    coverage: float
    matched_terms: list[str]
    missing_terms: list[str]
    source_count: int
    chunk_count: int
    reasons: list[str]


class FaithfulnessOut(BaseModel):
    claims: int
    supported: int
    unsupported: int
    uncited: int
    inferences: int
    score: float | None


class LLMInfo(BaseModel):
    provider: str | None
    model: str | None


class UsageOut(BaseModel):
    prompt_tokens: int | None
    completion_tokens: int | None


class AskResponse(BaseModel):
    status: AnswerStatus  # answered | insufficient_evidence | error
    answer: str
    citations: list[CitationOut]  # what the answer cites
    sources_considered: list[CitationOut]  # passages shown when no answer could be given
    evidence: EvidenceOut
    faithfulness: FaithfulnessOut | None
    conversation_id: uuid.UUID | None
    message_id: uuid.UUID | None
    warnings: list[str]
    error_code: str | None
    llm: LLMInfo
    usage: UsageOut
    timings_ms: dict[str, float]