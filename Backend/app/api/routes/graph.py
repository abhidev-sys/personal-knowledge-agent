"""Suggest, list, accept and reject knowledge relations. Nothing is confirmed without the user."""
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from app.schemas.graph import GenerateOut, NeighbourList, RelationList, RelationOut
from app.api.dependencies import get_current_user, get_db
from app.api.limits import BodyLimitedRoute
from app.db.enums import RelationStatus
from app.db.models import User
from app.graph import service as graph_service
from app.graph.relations import DEFAULT_MIN_SHARED_TERMS, DEFAULT_THRESHOLD
from app.graph.service import RelationView
from app.schemas.graph import GenerateOut, RelationList, RelationOut

router = APIRouter(prefix="/api/v1/graph", tags=["graph"], route_class=BodyLimitedRoute)

UserDep = Annotated[User, Depends(get_current_user)]
DbDep = Annotated[Session, Depends(get_db)]


def _out(view: RelationView) -> RelationOut:
    r = view.relation
    return RelationOut(
        id=r.id,
        relation_type=r.relation_type.value,
        origin=r.origin.value,
        status=r.status.value,
        score=r.score,
        explanation=r.explanation,
        source_a=view.source_a,
        title_a=view.title_a,
        source_b=view.source_b,
        title_b=view.title_b,
        created_at=r.created_at,
        updated_at=r.updated_at,
    )


@router.post("/generate/{source_id}", response_model=GenerateOut)
def generate(
    source_id: uuid.UUID,
    user: UserDep,
    db: DbDep,
    threshold: Annotated[float, Query(ge=0, le=1)] = DEFAULT_THRESHOLD,
    min_shared_terms: Annotated[int, Query(ge=1, le=20)] = DEFAULT_MIN_SHARED_TERMS,
) -> GenerateOut:
    report = graph_service.generate_for_source(
        db, user.id, source_id, threshold=threshold, min_shared_terms=min_shared_terms
    )
    return GenerateOut(
        anchor_source_id=report.anchor_source_id,
        candidates_found=report.candidates_found,
        created=len(report.created),
        created_ids=report.created,
        already_known=report.already_known,
    )


@router.get("/relations", response_model=RelationList)
def list_relations(
    user: UserDep,
    db: DbDep,
    status: Annotated[RelationStatus | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> RelationList:
    views, total = graph_service.list_relations(db, user.id, status=status, limit=limit, offset=offset)
    return RelationList(items=[_out(v) for v in views], total=total, limit=limit, offset=offset)


@router.post("/relations/{relation_id}/accept", response_model=RelationOut)
def accept(relation_id: uuid.UUID, user: UserDep, db: DbDep) -> RelationOut:
    graph_service.accept(db, user.id, relation_id)
    return _out(graph_service.get_relation(db, user.id, relation_id))


@router.post("/relations/{relation_id}/reject", response_model=RelationOut)
def reject(relation_id: uuid.UUID, user: UserDep, db: DbDep) -> RelationOut:
    graph_service.reject(db, user.id, relation_id)
    return _out(graph_service.get_relation(db, user.id, relation_id))


@router.get("/relations/{relation_id}", response_model=RelationOut)
def get_one(relation_id: uuid.UUID, user: UserDep, db: DbDep) -> RelationOut:
    return _out(graph_service.get_relation(db, user.id, relation_id))


@router.get("/sources/{source_id}/neighbours", response_model=NeighbourList)
def neighbours(
    source_id: uuid.UUID,
    user: UserDep,
    db: DbDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> NeighbourList:
    views = graph_service.neighbours_of_source(db, user.id, source_id, limit=limit)
    return NeighbourList(anchor_source_id=source_id, items=[_out(v) for v in views], total=len(views))