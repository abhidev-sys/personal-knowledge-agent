"""HTTP API for searching saved knowledge."""
from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import get_current_user, get_search_service
from app.api.limits import BodyLimitedRoute
from app.db.models import User
from app.retrieval.service import SearchService
from app.retrieval.types import RetrievedChunk
from app.schemas.search import ScoresOut, SearchHit, SearchRequest, SearchResponseOut

router = APIRouter(prefix="/api/v1/search", tags=["search"], route_class=BodyLimitedRoute)

UserDep = Annotated[User, Depends(get_current_user)]
SearchDep = Annotated[SearchService, Depends(get_search_service)]


def _hit(chunk: RetrievedChunk) -> SearchHit:
    return SearchHit(
        chunk_id=chunk.chunk_id,
        source_id=chunk.source_id,
        source_title=chunk.source_title,
        source_type=chunk.source_type,
        sequence=chunk.sequence,
        content=chunk.content,
        page_number=chunk.page_number,
        section_heading=chunk.section_heading,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        scores=ScoresOut(
            fused_score=chunk.fused_score,
            lexical_score=chunk.lexical_score,
            semantic_score=chunk.semantic_score,
            lexical_rank=chunk.lexical_rank,
            semantic_rank=chunk.semantic_rank,
        ),
    )


@router.post("", response_model=SearchResponseOut)
def search(body: SearchRequest, user: UserDep, service: SearchDep) -> SearchResponseOut:
    """Search the caller's own saved knowledge (hybrid by default). Results carry source, page,
    section and character offsets so they can be cited."""
    result = service.search(
        user.id,
        body.query,
        mode=body.mode,
        limit=body.limit,
        source_types=body.source_types,
    )
    return SearchResponseOut(
        results=[_hit(chunk) for chunk in result.results],
        mode_requested=result.mode_requested,
        mode_used=result.mode_used,
        warnings=result.warnings,
        candidate_counts=result.candidate_counts,
        timings_ms=result.timings_ms,
    )