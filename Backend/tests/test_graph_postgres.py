"""Graph cascade on a REAL PostgreSQL: deleting a source removes its nodes, relations and evidence.

    $line = Select-String -Path ..\\.env -Pattern '^PKA_DATABASE_URL=' | Select-Object -First 1
    $env:PKA_TEST_POSTGRES_URL = $line.Line.Substring("PKA_DATABASE_URL=".Length).Trim()
    & $py -m pytest tests/test_graph_postgres.py -v
    Remove-Item Env:PKA_TEST_POSTGRES_URL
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
from app.db.enums import RelationStatus
from app.db.models import KnowledgeNode, KnowledgeRelation, RelationEvidence, User
from app.db.session import build_engine, build_sessionmaker
from app.graph import service as graph
from app.ingestion.storage import FileStorage
from app.providers.embeddings import HashingEmbedder
from app.services.ingestion_service import IngestionService

PG_URL = os.environ.get("PKA_TEST_POSTGRES_URL")
pytestmark = pytest.mark.skipif(not PG_URL, reason="set PKA_TEST_POSTGRES_URL to run")
BACKEND = Path(__file__).resolve().parents[1]
RAG = "Retrieval augmented generation combines search with language models. RAG reduces hallucination."
RAG2 = "A RAG pipeline uses retrieval to feed language models. Retrieval quality decides RAG answers."


@pytest.fixture
def pg(monkeypatch, tmp_path):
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
    users: list[uuid.UUID] = []

    def new_user() -> uuid.UUID:
        with factory() as session:
            user = User(email=f"pggraph-{uuid.uuid4().hex[:10]}@example.com")
            session.add(user)
            session.commit()
            users.append(user.id)
            return user.id

    yield SimpleNamespace(factory=factory, settings=settings, new_user=new_user)
    with factory() as session:
        session.execute(delete(User).where(User.id.in_(users)))
        session.commit()
    engine.dispose()
    get_settings.cache_clear()


def test_postgres_source_delete_cascades_graph_rows(pg):
    owner = pg.new_user()
    with pg.factory() as session:
        ingestion = IngestionService(session, pg.settings, storage=FileStorage(pg.settings.upload_dir), embedder=HashingEmbedder())
        a = ingestion.create_note(owner, "RAG", RAG).source
        ingestion.create_note(owner, "RAG pipeline", RAG2)
        rid = graph.generate_for_source(session, owner, a.id, threshold=0.1, min_shared_terms=2).created[0]
        graph.accept(session, owner, rid)
        ingestion.delete_source(owner, a.id)
    with pg.factory() as session:
        assert session.scalar(select(func.count()).select_from(KnowledgeRelation).where(KnowledgeRelation.owner_id == owner)) == 0
        assert session.scalar(select(func.count()).select_from(RelationEvidence).where(RelationEvidence.owner_id == owner)) == 0
        assert session.scalar(select(func.count()).select_from(KnowledgeNode).where(KnowledgeNode.owner_id == owner, KnowledgeNode.source_id == a.id)) == 0