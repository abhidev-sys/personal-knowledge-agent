"""Export, password change and account deletion."""
import json
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, get_db, get_settings_dep
from app.api.limits import BodyLimitedRoute
from app.core.config import Settings
from app.db.models import User
from app.ingestion.storage import FileStorage
from app.schemas.account import AccountDelete, PasswordChange
from app.services import account as account_service

router = APIRouter(prefix="/api/v1/account", tags=["account"], route_class=BodyLimitedRoute)

UserDep = Annotated[User, Depends(get_current_user)]
DbDep = Annotated[Session, Depends(get_db)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]


def get_storage(request: Request) -> FileStorage:
    return request.app.state.storage  # type: ignore[no-any-return]


StorageDep = Annotated[FileStorage, Depends(get_storage)]


@router.get("/export")
def export_account(user: UserDep, db: DbDep) -> Response:
    payload = account_service.export_user_data(db, user.id)
    body = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    return Response(
        content=body,
        media_type="application/json",
        headers={
            "Content-Disposition": 'attachment; filename="pka-export.json"',
            "Cache-Control": "no-store",
        },
    )


@router.post("/password", status_code=204, response_class=Response)
def change_password(body: PasswordChange, user: UserDep, db: DbDep, settings: SettingsDep) -> Response:
    account_service.change_password(db, settings, user.id, body.current_password, body.new_password)
    return Response(status_code=204)


@router.delete("", status_code=204, response_class=Response)
def delete_account(body: AccountDelete, user: UserDep, db: DbDep, storage: StorageDep) -> Response:
    account_service.delete_account(db, storage, user.id, body.password)
    return Response(status_code=204)