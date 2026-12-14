from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import (
    account,
    actions,
    agent,
    answers,
    auth,
    graph,
    health,
    history,
    memories,
    search,
    sources,
    user_settings,
)

from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import RequestContextMiddleware
from app.db.session import build_engine, build_sessionmaker
from app.ingestion.storage import FileStorage
from app.providers.llm import build_llm
from app.services.factory import build_embedder


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = build_engine(settings.database_url)
        app.state.engine = engine
        app.state.session_factory = build_sessionmaker(engine)
        app.state.settings = settings
        app.state.storage = FileStorage(settings.upload_dir)
        app.state.embedder = build_embedder(settings)
        app.state.llm = build_llm(settings)
        yield
        engine.dispose()

    app = FastAPI(title="Personal Knowledge Agent", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["authorization", "content-type", "x-request-id"],
    )
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)
    for router in (
        health.router,
        auth.router,
        user_settings.router,
        sources.router,
        search.router,
        answers.router,
        memories.router,
        history.router,
        account.router,
        agent.router,
        actions.router,
        graph.router,
    ):
        app.include_router(router)
    return app


def app_factory() -> FastAPI:
    return create_app()