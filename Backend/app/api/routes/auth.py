"""Register, log in, log out, and show the current user."""
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Response
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, get_db, get_settings_dep
from app.api.limits import BodyLimitedRoute
from app.core.config import Settings
from app.core.exceptions import AuthenticationRequiredError
from app.db.models import User
from app.schemas.auth import LoginIn, MeOut, RegisterIn, TokenOut
from app.services.auth import AuthService

router = APIRouter(prefix="/api/v1/auth", tags=["auth"], route_class=BodyLimitedRoute)


@router.post("/register", response_model=MeOut, status_code=201)
def register(
    body: RegisterIn,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> MeOut:
    user = AuthService(db, settings).register(str(body.email), body.password)
    return MeOut(id=user.id, email=user.email, created_at=user.created_at)


@router.post("/login", response_model=TokenOut)
def login(
    body: LoginIn,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> TokenOut:
    issued = AuthService(db, settings).login(str(body.email), body.password)
    return TokenOut(access_token=issued.token, expires_at=issued.expires_at)


@router.post("/logout", status_code=204, response_class=Response)
def logout(
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    authorization: Annotated[str | None, Header()] = None,
) -> Response:
    if authorization and authorization.lower().startswith("bearer "):
        AuthService(db, settings).logout(authorization[7:].strip())
    return Response(status_code=204)


@router.get("/me", response_model=MeOut)
def me(user: Annotated[User, Depends(get_current_user)]) -> MeOut:
    return MeOut(id=user.id, email=user.email, created_at=user.created_at)