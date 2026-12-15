"""Knowledge relations: suggest, store, accept and reject. Every query is owner-scoped.

Rules:
- Generation only creates SUGGESTIONS (status candidate). Nothing becomes confirmed without accept.
- A pair that already has a relation of this kind (candidate, confirmed or rejected) is never created again.
- Evidence stores only shared words and names, never sentences from the sources.
"""
import uuid
from dataclasses import dataclass, field

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import ConflictError, NotFoundError
from app.db.enums import IngestionStatus, NodeType, RelationOrigin, RelationStatus, RelationType
from app.db.models import KnowledgeNode, KnowledgeRelation, RelationEvidence, Source
from app.db.types import utcnow
from app.graph.relations import (
    DEFAULT_MIN_SHARED_TERMS,
    DEFAULT_THRESHOLD,
    RelationCandidate,
    SourceProfile,
    build_profile,
    find_candidates,
)

# Enum members used for stored data. If enums.py names differ, change them HERE only.
RELATION_KIND = RelationType.RELATED_TO
RULE_ORIGIN = RelationOrigin.SEMANTIC_SIMILARITY
SUGGESTED = RelationStatus.CANDIDATE
CONFIRMED = RelationStatus.CONFIRMED
REJECTED = RelationStatus.DISMISSED


@dataclass
class GenerationReport:
    anchor_source_id: uuid.UUID
    candidates_found: int = 0
    created: list[uuid.UUID] = field(default_factory=list)
    already_known: int = 0


@dataclass(frozen=True)
class RelationView:
    relation: KnowledgeRelation
    source_a: uuid.UUID | None
    title_a: str | None
    source_b: uuid.UUID | None
    title_b: str | None


def _owned_source(db: Session, owner_id: uuid.UUID, source_id: uuid.UUID) -> Source:
    source = db.scalar(select(Source).where(Source.id == source_id, Source.owner_id == owner_id))
    if source is None:  # missing or someone else's: the same answer
        raise NotFoundError("Source not found.")
    return source


def ensure_source_node(db: Session, owner_id: uuid.UUID, source_id: uuid.UUID) -> KnowledgeNode:
    node = db.scalar(
        select(KnowledgeNode).where(
            KnowledgeNode.owner_id == owner_id, KnowledgeNode.source_id == source_id
        )
    )
    if node is None:
        node = KnowledgeNode(owner_id=owner_id, node_type=NodeType.SOURCE, source_id=source_id)
        db.add(node)
        db.flush()
    return node


def _profiles(db: Session, owner_id: uuid.UUID) -> list[SourceProfile]:
    rows = db.execute(
        select(Source.id, Source.title, Source.content_text).where(
            Source.owner_id == owner_id,
            Source.status == IngestionStatus.COMPLETED,
            Source.content_text.is_not(None),
        )
    ).all()
    return [build_profile(source_id, title, text or "") for source_id, title, text in rows]


def _pair_exists(db: Session, owner_id: uuid.UUID, node_a: uuid.UUID, node_b: uuid.UUID) -> bool:
    found = db.scalar(
        select(KnowledgeRelation.id).where(
            KnowledgeRelation.owner_id == owner_id,
            KnowledgeRelation.relation_type == RELATION_KIND,
            or_(
                and_(KnowledgeRelation.from_node_id == node_a, KnowledgeRelation.to_node_id == node_b),
                and_(KnowledgeRelation.from_node_id == node_b, KnowledgeRelation.to_node_id == node_a),
            ),
        )
    )
    return found is not None


def _explain(candidate: RelationCandidate) -> str:
    terms = ", ".join(candidate.shared_terms[:6]) or "none"
    names = ", ".join(candidate.shared_entities[:4]) or "none"
    return f"Shared topic words: {terms}. Shared names: {names}. Score {candidate.score:.2f}."


def generate_for_source(
    db: Session,
    owner_id: uuid.UUID,
    source_id: uuid.UUID,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    min_shared_terms: int = DEFAULT_MIN_SHARED_TERMS,
) -> GenerationReport:
    """Suggest related_to links between one source and the owner's other completed sources."""
    _owned_source(db, owner_id, source_id)
    report = GenerationReport(anchor_source_id=source_id)
    candidates = [
        c
        for c in find_candidates(
            _profiles(db, owner_id), threshold=threshold, min_shared_terms=min_shared_terms
        )
        if source_id in (c.source_a, c.source_b)
    ]
    report.candidates_found = len(candidates)

    for candidate in candidates:
        node_a = ensure_source_node(db, owner_id, candidate.source_a)
        node_b = ensure_source_node(db, owner_id, candidate.source_b)
        if _pair_exists(db, owner_id, node_a.id, node_b.id):
            report.already_known += 1
            continue
        explanation = _explain(candidate)
        relation = KnowledgeRelation(
            owner_id=owner_id,
            from_node_id=node_a.id,
            to_node_id=node_b.id,
            relation_type=RELATION_KIND,
            origin=RULE_ORIGIN,
            status=SUGGESTED,
            score=candidate.score,
            explanation=explanation,
        )
        db.add(relation)
        db.flush()
        db.add(
            RelationEvidence(
                relation_id=relation.id,
                owner_id=owner_id,
                chunk_id=None,
                excerpt=explanation,
            )
        )
        report.created.append(relation.id)
    db.commit()
    return report


def _owned_relation(db: Session, owner_id: uuid.UUID, relation_id: uuid.UUID) -> KnowledgeRelation:
    relation = db.scalar(
        select(KnowledgeRelation).where(
            KnowledgeRelation.id == relation_id, KnowledgeRelation.owner_id == owner_id
        )
    )
    if relation is None:
        raise NotFoundError("Relation not found.")
    return relation


def _decide(
    db: Session, owner_id: uuid.UUID, relation_id: uuid.UUID, decision: RelationStatus
) -> KnowledgeRelation:
    relation = _owned_relation(db, owner_id, relation_id)
    if relation.status is not SUGGESTED:
        raise ConflictError("Only a suggested relation can be accepted or rejected.")
    relation.status = decision
    relation.updated_at = utcnow()
    db.commit()
    return relation


def accept(db: Session, owner_id: uuid.UUID, relation_id: uuid.UUID) -> KnowledgeRelation:
    return _decide(db, owner_id, relation_id, CONFIRMED)


def reject(db: Session, owner_id: uuid.UUID, relation_id: uuid.UUID) -> KnowledgeRelation:
    return _decide(db, owner_id, relation_id, REJECTED)


def list_relations(
    db: Session,
    owner_id: uuid.UUID,
    *,
    status: RelationStatus | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[RelationView], int]:
    limit = max(1, min(limit, 100))
    filters = [KnowledgeRelation.owner_id == owner_id]
    if status is not None:
        filters.append(KnowledgeRelation.status == status)

    total = db.scalar(select(func.count()).select_from(KnowledgeRelation).where(*filters)) or 0
    relations = db.scalars(
        select(KnowledgeRelation)
        .where(*filters)
        .order_by(KnowledgeRelation.score.desc(), KnowledgeRelation.id)
        .offset(max(0, offset))
        .limit(limit)
    ).all()

    node_ids = {r.from_node_id for r in relations} | {r.to_node_id for r in relations}
    nodes = {
        n.id: n.source_id
        for n in db.scalars(
            select(KnowledgeNode).where(KnowledgeNode.owner_id == owner_id, KnowledgeNode.id.in_(node_ids))
        ).all()
    } if node_ids else {}
    source_ids = {sid for sid in nodes.values() if sid is not None}
    titles = {
        sid: title
        for sid, title in db.execute(
            select(Source.id, Source.title).where(Source.owner_id == owner_id, Source.id.in_(source_ids))
        ).all()
    } if source_ids else {}

    views = []
    for relation in relations:
        sa, sb = nodes.get(relation.from_node_id), nodes.get(relation.to_node_id)
        views.append(
            RelationView(
                relation=relation,
                source_a=sa,
                title_a=titles.get(sa),
                source_b=sb,
                title_b=titles.get(sb),
            )
        )
    return views, total


def get_relation(db: Session, owner_id: uuid.UUID, relation_id: uuid.UUID) -> RelationView:
    """One relation by id, owner-scoped. Replaces the 100-row scan used by the accept/reject responses."""
    relation = _owned_relation(db, owner_id, relation_id)
    return _view(db, owner_id, relation)


def neighbours_of_source(
    db: Session, owner_id: uuid.UUID, source_id: uuid.UUID, *, limit: int = 50
) -> list[RelationView]:
    """Confirmed relations touching this source, in either direction. Dismissed and candidate ones are excluded."""
    _owned_source(db, owner_id, source_id)
    node = db.scalar(
        select(KnowledgeNode).where(
            KnowledgeNode.owner_id == owner_id, KnowledgeNode.source_id == source_id
        )
    )
    if node is None:
        return []
    relations = db.scalars(
        select(KnowledgeRelation)
        .where(
            KnowledgeRelation.owner_id == owner_id,
            KnowledgeRelation.status == CONFIRMED,
            or_(KnowledgeRelation.from_node_id == node.id, KnowledgeRelation.to_node_id == node.id),
        )
        .order_by(KnowledgeRelation.score.desc(), KnowledgeRelation.id)
        .limit(max(1, min(limit, 100)))
    ).all()
    return [_view(db, owner_id, r) for r in relations]


def _view(db: Session, owner_id: uuid.UUID, relation: KnowledgeRelation) -> RelationView:
    node_ids = [relation.from_node_id, relation.to_node_id]
    rows = db.execute(
        select(KnowledgeNode.id, KnowledgeNode.source_id).where(
            KnowledgeNode.owner_id == owner_id, KnowledgeNode.id.in_(node_ids)
        )
    ).all()
    source_of = {node_id: source_id for node_id, source_id in rows}
    sa, sb = source_of.get(relation.from_node_id), source_of.get(relation.to_node_id)
    titles = {
        sid: title
        for sid, title in db.execute(
            select(Source.id, Source.title).where(
                Source.owner_id == owner_id, Source.id.in_([x for x in (sa, sb) if x])
            )
        ).all()
    }
    return RelationView(
        relation=relation,
        source_a=sa,
        title_a=titles.get(sa),
        source_b=sb,
        title_b=titles.get(sb),
    )