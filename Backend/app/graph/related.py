"""Related sources for an answer: confirmed relations of the sources the answer cites.

These are NOT evidence. They are shown in their own section, so 'related' is never mistaken for
'supports the answer'. Only confirmed relations appear; suggestions and dismissed ones never do.
"""
import uuid
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.graph import service as graph_service


@dataclass(frozen=True)
class RelatedSource:
    source_id: uuid.UUID
    title: str
    via_source_id: uuid.UUID
    relation_type: str
    score: float | None


def related_for_sources(
    db: Session,
    owner_id: uuid.UUID,
    cited_source_ids: list[uuid.UUID],
    *,
    exclude: set[uuid.UUID] | None = None,
    limit: int = 5,
) -> list[RelatedSource]:
    """Confirmed neighbours of the cited sources, excluding the cited sources themselves."""
    cited = set(cited_source_ids)
    skip = cited | (exclude or set())
    found: dict[uuid.UUID, RelatedSource] = {}
    for source_id in dict.fromkeys(cited_source_ids):  # keep order, drop repeats
        try:
            views = graph_service.neighbours_of_source(db, owner_id, source_id)
        except Exception:  # a source that vanished mid-request is simply skipped
            continue
        for view in views:
            other = view.source_b if view.source_a == source_id else view.source_a
            if other is None or other in skip or other in found:
                continue
            title = view.title_b if view.source_a == source_id else view.title_a
            found[other] = RelatedSource(
                source_id=other,
                title=title or "Untitled",
                via_source_id=source_id,
                relation_type=view.relation.relation_type.value,
                score=view.relation.score,
            )
    ranked = sorted(found.values(), key=lambda r: (-(r.score or 0.0), str(r.source_id)))
    return ranked[:limit]