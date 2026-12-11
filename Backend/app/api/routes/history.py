"""Browse, read and delete saved conversations."""
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, get_db
from app.api.limits import BodyLimitedRoute
from app.db.models import User
from app.schemas.history import (
    CitedPassage,
    ConversationDetail,
    ConversationList,
    ConversationSummary,
    MemoryRef,
    MessageOut,
)
from app.services import history as history_service
from app.services.history import ConversationView, MessageView

router = APIRouter(prefix="/api/v1/history", tags=["history"], route_class=BodyLimitedRoute)

UserDep = Annotated[User, Depends(get_current_user)]
DbDep = Annotated[Session, Depends(get_db)]


def _message(view: MessageView) -> MessageOut:
    m = view.message
    return MessageOut(
        id=m.id,
        role=m.role,
        content=m.content,
        answer_status=m.answer_status,
        created_at=m.created_at,
        citations=[
            CitedPassage(
                label=c.citation_index,
                source_id=c.source_id,
                source_title=c.source_title,
                page_number=c.page_number,
                section_heading=c.section_heading,
                excerpt=c.excerpt,
            )
            for c in view.citations
        ],
        memories=[MemoryRef(memory_id=mid, statement=text, status=status) for mid, text, status in view.memories],
    )


def _detail(view: ConversationView) -> ConversationDetail:
    c = view.conversation
    return ConversationDetail(
        id=c.id,
        title=c.title,
        created_at=c.created_at,
        updated_at=c.updated_at,
        messages=[_message(mv) for mv in view.messages],
    )


@router.get("/conversations", response_model=ConversationList)
def list_conversations(
    user: UserDep,
    db: DbDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ConversationList:
    rows, total = history_service.list_conversations(db, user.id, limit, offset)
    items = [
        ConversationSummary(
            id=c.id,
            title=c.title,
            created_at=c.created_at,
            updated_at=c.updated_at,
            message_count=count,
        )
        for c, count in rows
    ]
    return ConversationList(items=items, total=total, limit=limit, offset=offset)


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: uuid.UUID, user: UserDep, db: DbDep) -> ConversationDetail:
    return _detail(history_service.get_conversation(db, user.id, conversation_id))


@router.delete("/conversations/{conversation_id}", status_code=204, response_class=Response)
def delete_conversation(conversation_id: uuid.UUID, user: UserDep, db: DbDep) -> Response:
    history_service.delete_conversation(db, user.id, conversation_id)
    return Response(status_code=204)


@router.delete("/conversations", status_code=200)
def delete_all(user: UserDep, db: DbDep) -> dict[str, int]:
    return {"deleted": history_service.delete_all(db, user.id)}