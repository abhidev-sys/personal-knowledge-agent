from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.answering.service import AnswerService
from app.core.config import Settings
from app.core.exceptions import AuthenticationRequiredError
from app.db.models import User
from app.db.session import session_scope
from app.retrieval.service import SearchService
from app.services.ingestion_service import IngestionService
from app.services.users import get_or_create_dev_user


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings  # type: ignore[no-any-return]


def get_db(request: Request) -> Iterator[Session]:
    yield from session_scope(request.app.state.session_factory)


from fastapi import Header

from app.services.auth import AuthService


def get_current_user(
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    authorization: Annotated[str | None, Header()] = None,
) -> User:
    """Bearer token first. The dev user is only used when PKA_DEV_AUTH_ENABLED=true AND no token."""
    if authorization and authorization.lower().startswith("bearer "):
        user = AuthService(db, settings).user_for_token(authorization[7:].strip())
        if user is None:
            raise AuthenticationRequiredError("Your session is invalid or has expired.")
        return user
    if settings.dev_auth_enabled:
        return get_or_create_dev_user(db, settings.dev_user_email)
    raise AuthenticationRequiredError("Authentication is required.")


def get_ingestion_service(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> IngestionService:
    return IngestionService(
        db,
        settings,
        storage=request.app.state.storage,
        embedder=request.app.state.embedder,
    )


def get_search_service(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> SearchService:
    return SearchService(db, settings, embedder=request.app.state.embedder)


def get_answer_service(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> AnswerService:
    searcher = SearchService(db, settings, embedder=request.app.state.embedder)
    return AnswerService(db, settings, searcher=searcher, llm=request.app.state.llm)