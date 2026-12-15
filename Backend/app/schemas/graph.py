"""Request and response models for the graph API."""
import uuid
from datetime import datetime

from pydantic import BaseModel


class GenerateOut(BaseModel):
    anchor_source_id: uuid.UUID
    candidates_found: int
    created: int
    created_ids: list[uuid.UUID]
    already_known: int


class RelationOut(BaseModel):
    id: uuid.UUID
    relation_type: str
    origin: str
    status: str
    score: float | None
    explanation: str | None
    source_a: uuid.UUID | None
    title_a: str | None
    source_b: uuid.UUID | None
    title_b: str | None
    created_at: datetime
    updated_at: datetime


class RelationList(BaseModel):
    items: list[RelationOut]
    total: int
    limit: int
    offset: int
    

class NeighbourList(BaseModel):
    anchor_source_id: uuid.UUID
    items: list[RelationOut]
    total: int


class RelatedSourceOut(BaseModel):
    source_id: uuid.UUID
    title: str
    via_source_id: uuid.UUID
    relation_type: str
    score: float | None