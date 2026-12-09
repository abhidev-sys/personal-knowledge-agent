"""Memory against a REAL PostgreSQL (versioning, conflict handling, source deletion policy).

    $line = Select-String -Path ..\\.env -Pattern '^PKA_DATABASE_URL=' | Select-Object -First 1
    $env:PKA_TEST_POSTGRES_URL = $line.Line.Substring("PKA_DATABASE_URL=".Length).Trim()
    & $py -m pytest tests/test_memory_postgres.py -v
    Remove-Item Env:PKA_TEST_POSTGRES_URL

Scratch database only. Runs `alembic upgrade head` and deletes only the users it creates.
"""
import os
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import delete, func, select

from app.core.config import Settings, get_settings
from app.db.enums import MemoryAction, MemoryMode, MemoryStatus, MemoryType
from app.db.models import Memory, MemoryHistory, User, UserSettings
from app.db.session import build_engine, build_sessionmaker
from app.ingestion.storage import FileStorage
from app.memory.service import MemoryService
from app.memory.source_hooks import prepare_source_delete
from app.providers.embeddings import HashingEmbedder
from app.services.ingestion_service import IngestionService

PG_URL = os.environ.get("PKA_TEST_POSTGRES_URL")
pytestmark = pytest.mark.skipif(not PG_URL, reason="set PKA_TEST_POSTGRES_URL to run")
BACKEND = Path(__file__).resolve().parents[1]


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
    )
    user_ids: list[uuid.UUID] = []

    def new_user() -> uuid.UUID:
        with factory() as session:
            user = User(email=f"pgmem-{uuid.uuid4().hex[:10]}@example.com")
            session.add(user)
            session.commit()
            user_ids.append(user.id)
            return user.id

    yield SimpleNamespace(factory=factory, settings=settings, new_user=new_user)

    with factory() as session:
        session.execute(delete(User).where(User.id.in_(user_ids)))
        session.commit()
    engine.dispose()
    get_settings.cache_clear()


def test_postgres_versioning_and_supersede_keep_history(pg):
    owner = pg.new_user()
    with pg.factory() as session:
        session.add(UserSettings(user_id=owner, memory_mode=MemoryMode.AUTO))
        session.commit()
        svc = MemoryService(session, pg.settings)
        old = svc.remember(owner, memory_type=MemoryType.PREFERENCE, statement="The user prefers short summaries", scope="meetings").memory
        new = svc.remember(owner, memory_type=MemoryType.PREFERENCE, statement="The user dislikes short summaries", scope="meetings")
        assert new.outcome == "superseded"
        session.refresh(old)
        assert old.status is MemoryStatus.SUPERSEDED and old.superseded_by_id == new.memory.id
        versions = session.scalars(
            select(MemoryHistory.version).where(MemoryHistory.memory_id == old.id).order_by(MemoryHistory.version)
        ).all()
        assert list(versions) == [1, 2]


def test_postgres_source_delete_archives_only_single_source_memories(pg):
    owner = pg.new_user()
    with pg.factory() as session:
        session.add(UserSettings(user_id=owner, memory_mode=MemoryMode.AUTO))
        session.commit()
        ingestion = IngestionService(session, pg.settings, storage=FileStorage(pg.settings.upload_dir), embedder=HashingEmbedder())
        only = ingestion.create_note(owner, "Only", "I prefer concise answers in my notes.").source
        svc = MemoryService(session, pg.settings)
        from app.memory.extraction import extract_candidates  # noqa: F401  (import check)
        memory = svc.propose_from_text(owner, "I prefer concise answers.", source_id=only.id)[0].memory
        archived = prepare_source_delete(session, owner, only.id)
        ingestion.delete_source(owner, only.id)
        assert memory.id in archived
        session.refresh(memory)
        assert memory.status is MemoryStatus.ARCHIVED
        history_actions = session.scalars(
            select(MemoryHistory.action).where(MemoryHistory.memory_id == memory.id)
        ).all()
        assert MemoryAction.ARCHIVED in history_actions


def test_postgres_delete_all_is_owner_scoped(pg):
    alice, bob = pg.new_user(), pg.new_user()
    with pg.factory() as session:
        svc = MemoryService(session, pg.settings)
        session.add(UserSettings(user_id=alice, memory_mode=MemoryMode.AUTO))
        session.add(UserSettings(user_id=bob, memory_mode=MemoryMode.AUTO))
        session.commit()
        svc.remember(alice, memory_type=MemoryType.FACT, statement="The user's city is Bhopal.")
        svc.remember(bob, memory_type=MemoryType.FACT, statement="The user's city is Pune.")
        assert svc.delete_all(alice) == 1
        assert session.scalar(select(func.count()).select_from(Memory).where(Memory.owner_id == bob)) == 1