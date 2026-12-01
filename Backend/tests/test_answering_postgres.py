"""Answering against a REAL PostgreSQL (full-text search, pgvector, conversation history).

    $line = Select-String -Path ..\\.env -Pattern '^PKA_DATABASE_URL=' | Select-Object -First 1
    $env:PKA_TEST_POSTGRES_URL = $line.Line.Substring("PKA_DATABASE_URL=".Length).Trim()
    & $py -m pytest tests/test_answering_postgres.py -v
    Remove-Item Env:PKA_TEST_POSTGRES_URL

Use a scratch database. It runs `alembic upgrade head` (never downgrade) and deletes only the
users it creates.
"""
import os
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import delete, func, select

from app.answering.service import AnswerService
from app.core.config import Settings, get_settings
from app.db.enums import AnswerStatus
from app.db.models import Conversation, Message, MessageCitation, User
from app.db.session import build_engine, build_sessionmaker
from app.ingestion.storage import FileStorage
from app.providers.embeddings import HashingEmbedder
from app.providers.llm import MockLLM
from app.retrieval.service import SearchService
from app.services.ingestion_service import IngestionService

PG_URL = os.environ.get("PKA_TEST_POSTGRES_URL")
pytestmark = pytest.mark.skipif(not PG_URL, reason="set PKA_TEST_POSTGRES_URL to run")

BACKEND = Path(__file__).resolve().parents[1]
NOTES = {
    "RAG note": "Retrieval augmented generation (RAG) lets a model answer from your own notes.",
    "Agents note": "An AI agent plans steps and calls tools until the task is finished.",
    "Tool note": "Tool calling lets a model request an action by returning a structured call.",
}


@pytest.fixture
def pg(monkeypatch, tmp_path):
    assert PG_URL
    monkeypatch.setenv("PKA_DATABASE_URL", PG_URL)
    monkeypatch.setenv("PKA_SECRET_KEY", "x" * 40)
    monkeypatch.setenv("PKA_ENVIRONMENT", "test")
    get_settings.cache_clear()
    config = Config(str(BACKEND / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND / "migrations"))
    command.upgrade(config, "head")

    engine = build_engine(PG_URL)
    factory = build_sessionmaker(engine)
    settings = Settings(
        environment="test",
        database_url=PG_URL,
        secret_key="x" * 40,
        upload_dir=str(tmp_path / "uploads"),
        embedding_backend="test-hashing",
        llm_backend="mock",
    )
    user_ids: list[uuid.UUID] = []

    def new_user() -> uuid.UUID:
        with factory() as session:
            user = User(email=f"pgask-{uuid.uuid4().hex[:10]}@example.com")
            session.add(user)
            session.commit()
            user_ids.append(user.id)
            return user.id

    def ingestion(session) -> IngestionService:
        return IngestionService(
            session, settings, storage=FileStorage(settings.upload_dir), embedder=HashingEmbedder()
        )

    def answerer(session) -> AnswerService:
        return AnswerService(
            session,
            settings,
            searcher=SearchService(session, settings, embedder=HashingEmbedder()),
            llm=MockLLM(),
        )

    yield SimpleNamespace(factory=factory, new_user=new_user, ingestion=ingestion, answerer=answerer)

    with factory() as session:
        session.execute(delete(User).where(User.id.in_(user_ids)))
        session.commit()
    engine.dispose()
    get_settings.cache_clear()


def count(session, model, *conditions) -> int:
    return session.scalar(select(func.count()).select_from(model).where(*conditions)) or 0


def test_postgres_cross_source_answer_is_cited_and_saved(pg):
    owner = pg.new_user()
    with pg.factory() as session:
        service = pg.ingestion(session)
        ids = {service.create_note(owner, title, text).source.id for title, text in NOTES.items()}
        result = pg.answerer(session).ask(owner, "How could RAG, agents and tool calling work together?")
        assert result.status is AnswerStatus.ANSWERED
        assert {c.source_id for c in result.citations} == ids
        assert result.faithfulness is not None and result.faithfulness.score == 1.0
        assert count(session, Conversation, Conversation.owner_id == owner) == 1
        assert count(session, Message, Message.owner_id == owner) == 2
        assert count(session, MessageCitation, MessageCitation.owner_id == owner) == 3


def test_postgres_uncovered_question_is_refused(pg):
    owner = pg.new_user()
    with pg.factory() as session:
        service = pg.ingestion(session)
        for title, text in NOTES.items():
            service.create_note(owner, title, text)
        result = pg.answerer(session).ask(owner, "What is the capital of Mongolia?")
        assert result.status is AnswerStatus.INSUFFICIENT_EVIDENCE
        assert result.citations == [] and result.diagnostics == {"llm_called": 0}
        assert count(session, MessageCitation, MessageCitation.owner_id == owner) == 0


def test_postgres_deleting_a_source_removes_its_saved_citations(pg):
    owner = pg.new_user()
    with pg.factory() as session:
        service = pg.ingestion(session)
        rag = service.create_note(owner, "RAG note", NOTES["RAG note"]).source
        result = pg.answerer(session).ask(owner, "What is retrieval augmented generation?")
        assert [c.source_id for c in result.citations] == [rag.id]
        service.delete_source(owner, rag.id)
        assert count(session, MessageCitation, MessageCitation.owner_id == owner) == 0
        assert count(session, Message, Message.owner_id == owner) == 2