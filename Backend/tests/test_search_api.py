import pytest
from fastapi.testclient import TestClient

from app.db.base import Base
from app.db.models import User
from app.main import create_app
from app.services.ingestion_service import IngestionService

NOTES = "/api/v1/sources/notes"
SEARCH = "/api/v1/search"
RAG = "Retrieval augmented generation combines search with language models."


def add_note(client, title, content):
    response = client.post(NOTES, json={"title": title, "content": content})
    assert response.status_code == 201, response.text
    return response.json()["source"]["id"]


def test_hybrid_search_returns_citable_hits(client):
    source_id = add_note(client, "RAG", RAG)
    add_note(client, "Pasta", "Boil the pasta and add tomato sauce with basil.")
    response = client.post(SEARCH, json={"query": "retrieval augmented generation"})
    assert response.status_code == 200
    body = response.json()
    assert body["mode_requested"] == "hybrid" and body["mode_used"] == "hybrid"
    assert body["warnings"] == [] and "total" in body["timings_ms"]
    hit = body["results"][0]
    assert hit["source_id"] == source_id and hit["source_title"] == "RAG"
    assert hit["source_type"] == "note" and hit["content"] == RAG
    assert (hit["char_start"], hit["char_end"]) == (0, len(RAG))
    assert hit["page_number"] is None and hit["section_heading"] is None
    assert hit["scores"]["lexical_rank"] == 1 and hit["scores"]["semantic_rank"] == 1
    assert hit["scores"]["fused_score"] > 0
    assert "embedding" not in hit


def test_keyword_and_semantic_modes(client):
    add_note(client, "RAG", RAG)
    lexical = client.post(SEARCH, json={"query": "retrieval", "mode": "lexical"}).json()
    assert lexical["results"][0]["scores"]["semantic_score"] is None
    semantic = client.post(SEARCH, json={"query": "retrieval augmented", "mode": "semantic"}).json()
    assert semantic["results"][0]["scores"]["lexical_score"] is None
    assert semantic["results"][0]["scores"]["semantic_score"] > 0


def test_source_type_filter_and_limit(client):
    add_note(client, "One", "alpha one text")
    add_note(client, "Two", "alpha two text")
    client.post(
        "/api/v1/sources/upload",
        files={"file": ("a.md", b"# A\nalpha markdown text", "text/markdown")},
    )
    assert len(client.post(SEARCH, json={"query": "alpha", "limit": 2}).json()["results"]) == 2
    only_notes = client.post(SEARCH, json={"query": "alpha", "source_types": ["note"]}).json()
    assert {hit["source_type"] for hit in only_notes["results"]} == {"note"}


def test_no_match_gives_an_empty_list_not_an_error(client):
    add_note(client, "RAG", RAG)
    response = client.post(SEARCH, json={"query": "capital of Mongolia", "mode": "lexical"})
    assert response.status_code == 200 and response.json()["results"] == []


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "x", "mode": "fuzzy"},
        {"query": "x", "limit": 0},
        {"query": "x", "limit": 51},
        {"query": "x", "extra": 1},
        {"query": "x", "source_types": ["video"]},
    ],
)
def test_bad_search_payloads_are_422(client, payload):
    assert client.post(SEARCH, json=payload).status_code == 422


def test_blank_and_overlong_queries_are_rejected(client):
    blank = client.post(SEARCH, json={"query": "   "})
    assert blank.status_code == 422 and blank.json()["error"]["code"] == "invalid_input"
    assert client.post(SEARCH, json={"query": "word " * 200}).status_code == 422


def test_search_needs_authentication(settings):
    app = create_app(settings.model_copy(update={"dev_auth_enabled": False}))
    with TestClient(app, raise_server_exceptions=False) as anonymous:
        Base.metadata.create_all(app.state.engine)
        response = anonymous.post(SEARCH, json={"query": "x"})
    assert response.status_code == 401


def test_another_users_chunks_are_never_returned(client):
    app = client.app
    with app.state.session_factory() as session:
        other = User(email="someone@example.com")
        session.add(other)
        session.commit()
        IngestionService(
            session, app.state.settings, storage=app.state.storage, embedder=app.state.embedder
        ).create_note(other.id, "Secret", "zebra quartz secret plans")
    assert client.post(SEARCH, json={"query": "zebra"}).json()["results"] == []


def test_deleted_sources_are_no_longer_found(client):
    source_id = add_note(client, "RAG", RAG)
    assert client.post(SEARCH, json={"query": "retrieval"}).json()["results"] != []
    client.delete(f"/api/v1/sources/{source_id}")
    assert client.post(SEARCH, json={"query": "retrieval"}).json()["results"] == []