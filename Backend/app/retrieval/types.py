"""Plain data containers for retrieval."""
import enum
import uuid
from dataclasses import dataclass, field

from app.db.enums import SourceType


class SearchMode(str, enum.Enum):
    HYBRID = "hybrid"
    LEXICAL = "lexical"
    SEMANTIC = "semantic"


@dataclass(frozen=True)
class Candidate:
    """One search hit from a single method. `score` is method-specific (rank score or similarity)."""

    chunk_id: uuid.UUID
    score: float


@dataclass(frozen=True)
class FusedCandidate:
    chunk_id: uuid.UUID
    fused_score: float
    lexical_rank: int | None = None
    semantic_rank: int | None = None
    lexical_score: float | None = None
    semantic_score: float | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk with everything needed to cite it. Vectors are never carried around."""

    chunk_id: uuid.UUID
    source_id: uuid.UUID
    source_title: str
    source_type: SourceType
    sequence: int
    content: str
    content_hash: str
    page_number: int | None = None
    section_heading: str | None = None
    char_start: int | None = None
    char_end: int | None = None
    fused_score: float = 0.0
    lexical_rank: int | None = None
    semantic_rank: int | None = None
    lexical_score: float | None = None
    semantic_score: float | None = None


@dataclass(frozen=True)
class SearchResponse:
    results: list[RetrievedChunk]
    mode_requested: SearchMode
    mode_used: SearchMode
    warnings: list[str] = field(default_factory=list)
    candidate_counts: dict[str, int] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)