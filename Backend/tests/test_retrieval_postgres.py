"""Search against a REAL PostgreSQL (full-text search with stemming, pgvector, owner filtering).

    $line = Select-String -Path ..\\.env -Pattern '^PKA_DATABASE_URL=' | Select-Object -First 1
    $env:PKA_TEST_POSTGRES_URL = $line.Line.Substring("PKA_DATABASE_URL=".Length).Trim()
    & $py -m pytest tests/test_retrieval_postgres.py -v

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
from sqlalchemy import delete

from app.core.config import Settings, get_settings
from app.db.models import User
from app.db.session import build_engine, build_sessionmaker
from app.ingestion.storage import FileStorage
from app.providers.embeddings import HashingEmbedder
from app.retrieval.evaluation import load_dataset, run_evaluation
from app.retrieval.service import SearchService
from app.retrieval.types import SearchMode
from app.services.ingestion_service import IngestionService

PG_URL = os.environ.get("PKA_TEST_POSTGRES_URL")
pytestmark = pytest.mark.skipif(not PG_URL, reason="set PKA_TEST_POSTGRES_URL to run")

BACKEND = Path(__file__).resolve().parents[1]


class OtherEmbedder(HashingEmbedder):
    @property
    def model_id(self) -> str:
        return "other-model-768"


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
            user = User(email=f"pgsearch-{uuid.uuid4().hex[:10]}@example.com")
            session.add(user)
            session.commit()
            user_ids.append(user.id)
            return user.id

    def ingest(session, owner_id, title, text, embedder=None):
        service = IngestionService(
            session,
            settings,
            storage=FileStorage(settings.upload_dir),
            embedder=embedder or HashingEmbedder(),
        )
        return service.create_note(owner_id, title, text).source.id

    yield SimpleNamespace(
        factory=factory, settings=settings, new_user=new_user, ingest=ingest
    )

    with factory() as session:
        session.execute(delete(User).where(User.id.in_(user_ids)))
        session.commit()
    engine.dispose()
    get_settings.cache_clear()


def test_postgres_keyword_search_stems_and_understands_phrases(pg):
    owner = pg.new_user()
    with pg.factory() as session:
        rag = pg.ingest(session, owner, "RAG", "Retrieval augmented generation combines search with language models.")
        pg.ingest(session, owner, "Pasta", "Boil the pasta and add tomato sauce with basil.")
        searcher = SearchService(session, pg.settings, embedder=HashingEmbedder())
        stemmed = searcher.search(owner, "retrieving", mode=SearchMode.LEXICAL)  # retrieval ~ retrieving
        assert [c.source_id for c in stemmed.results] == [rag]
        phrase = searcher.search(owner, '"augmented generation"', mode=SearchMode.LEXICAL)
        assert [c.source_id for c in phrase.results] == [rag]
        assert searcher.search(owner, "zebra", mode=SearchMode.LEXICAL).results == []


def test_postgres_hybrid_search_uses_both_methods(pg):
    owner = pg.new_user()
    with pg.factory() as session:
        rag = pg.ingest(session, owner, "RAG", "Retrieval augmented generation combines search with language models.")
        pg.ingest(session, owner, "Vectors", "Vector databases store embeddings for similarity search.")
        response = SearchService(session, pg.settings, embedder=HashingEmbedder()).search(
            owner, "retrieval augmented generation"
        )
        top = response.results[0]
        assert top.source_id == rag
        assert top.lexical_rank == 1 and top.semantic_rank == 1
        assert response.mode_used == SearchMode.HYBRID


def test_postgres_search_never_crosses_owners(pg):
    alice, bob = pg.new_user(), pg.new_user()
    with pg.factory() as session:
        pg.ingest(session, bob, "Secret", "zebra quartz secret plans")
        searcher = SearchService(session, pg.settings, embedder=HashingEmbedder())
        assert searcher.search(alice, "zebra").results == []
        assert searcher.search(bob, "zebra", mode=SearchMode.LEXICAL).results != []


def test_postgres_semantic_search_ignores_other_embedding_models(pg):
    owner = pg.new_user()
    with pg.factory() as session:
        pg.ingest(session, owner, "Old", "retrieval augmented generation", embedder=OtherEmbedder())
        searcher = SearchService(session, pg.settings, embedder=HashingEmbedder())
        assert searcher.search(owner, "retrieval augmented generation", mode=SearchMode.SEMANTIC).results == []
        assert searcher.search(owner, "retrieval augmented generation", mode=SearchMode.LEXICAL).results != []


def test_postgres_evaluation_dataset_runs(pg):
    owner = pg.new_user()
    corpus, queries = load_dataset(BACKEND / "eval")
    with pg.factory() as session:
        reports = run_evaluation(
            session,
            pg.settings,
            owner_id=owner,
            embedder=HashingEmbedder(),
            corpus=corpus,
            queries=queries,
            modes=[SearchMode.LEXICAL, SearchMode.SEMANTIC, SearchMode.HYBRID],
        )
    assert [r.label for r in reports] == ["lexical", "semantic", "hybrid"]
    lexical = {r.id: r for r in reports[0].per_query}
    assert lexical["pasta"].ranked[0] == "pasta_recipe"
    assert lexical["capital_mongolia"].ranked == []
    assert all(0.0 <= value <= 1.0 for report in reports for value in report.metrics.values())
    
    

def test_postgres_keyword_search_handles_natural_language_questions(pg):
    owner = pg.new_user()
    with pg.factory() as session:
        pasta = pg.ingest(session, owner, "Pasta", "Boil the pasta and add tomato sauce with basil.")
        pg.ingest(session, owner, "RAG", "Retrieval augmented generation combines search with language models.")
        searcher = SearchService(session, pg.settings, embedder=HashingEmbedder())
        response = searcher.search(
            owner, "What is the best way to boil pasta with tomato sauce?", mode=SearchMode.LEXICAL
        )
        assert response.results and response.results[0].source_id == pasta