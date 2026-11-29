"""Request and response models for the search API."""
import uuid

from pydantic import BaseModel, ConfigDict, Field

from app.db.enums import SourceType
from app.retrieval.types import SearchMode


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=5000)  # the real limit is PKA_SEARCH_QUERY_MAX_CHARS
    mode: SearchMode = SearchMode.HYBRID
    limit: int = Field(default=10, ge=1, le=50)
    source_types: list[SourceType] | None = Field(default=None, max_length=5)


class ScoresOut(BaseModel):
    fused_score: float
    lexical_score: float | None
    semantic_score: float | None
    lexical_rank: int | None
    semantic_rank: int | None


class SearchHit(BaseModel):
    chunk_id: uuid.UUID
    source_id: uuid.UUID
    source_title: str
    source_type: SourceType
    sequence: int
    content: str
    page_number: int | None
    section_heading: str | None
    char_start: int | None
    char_end: int | None
    scores: ScoresOut


class SearchResponseOut(BaseModel):
    results: list[SearchHit]
    mode_requested: SearchMode
    mode_used: SearchMode
    warnings: list[str]
    candidate_counts: dict[str, int]
    timings_ms: dict[str, float]