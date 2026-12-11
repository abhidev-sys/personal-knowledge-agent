"""Read and change the caller's preferences."""
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, get_db
from app.api.limits import BodyLimitedRoute
from app.db.models import User, UserSettings
from app.schemas.user_settings import SettingsOut, SettingsPatch
from app.services import user_settings as settings_service

router = APIRouter(prefix="/api/v1/settings", tags=["settings"], route_class=BodyLimitedRoute)

UserDep = Annotated[User, Depends(get_current_user)]
DbDep = Annotated[Session, Depends(get_db)]


def _out(row: UserSettings) -> SettingsOut:
    return SettingsOut(
        llm_provider=row.llm_provider,
        llm_model=row.llm_model,
        embedding_provider=row.embedding_provider,
        embedding_model=row.embedding_model,
        allow_external_processing=row.allow_external_processing,
        memory_mode=row.memory_mode,
        persist_conversations=row.persist_conversations,
        conversation_retention_days=row.conversation_retention_days,
        weekly_digest_enabled=row.weekly_digest_enabled,
        digest_period_days=row.digest_period_days,
        updated_at=row.updated_at,
    )


@router.get("", response_model=SettingsOut)
def read_settings(user: UserDep, db: DbDep) -> SettingsOut:
    return _out(settings_service.get_settings_row(db, user.id))


@router.patch("", response_model=SettingsOut)
def patch_settings(body: SettingsPatch, user: UserDep, db: DbDep) -> SettingsOut:
    changes = body.model_dump(exclude_unset=True)
    return _out(settings_service.update_settings(db, user.id, changes))