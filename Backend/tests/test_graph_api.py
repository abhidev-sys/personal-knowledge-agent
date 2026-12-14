from app.db.base import Base
from app.main import create_app
from fastapi.testclient import TestClient

NOTES = "/api/v1/sources/notes"
GRAPH = "/api/v1/graph"
A = "Retrieval augmented generation combines search with language models. RAG reduces hallucination."
B = "A RAG pipeline uses retrieval to feed language models. Retrieval quality decides RAG answers."
LOOSE = {"threshold": 0.1, "min_shared_terms": 2}


def add(client, title, content):
    return client.post(NOTES, json={"title": title, "content": content}).json()["source"]["id"]


def test_generate_then_list_over_api(client):
    a = add(client, "A", A)
    add(client, "B", B)
    body = client.post(f"{GRAPH}/generate/{a}", params=LOOSE).json()
    assert body["created"] == 1
    listing = client.get(f"{GRAPH}/relations", params={"status": "candidate"}).json()
    assert listing["total"] == 1
    item = listing["items"][0]
    assert item["status"] == "candidate" and item["title_a"] and item["title_b"]


def test_accept_and_reject_over_api(client):
    a = add(client, "A", A)
    add(client, "B", B)
    relation_id = client.post(f"{GRAPH}/generate/{a}", params=LOOSE).json()["created_ids"][0]
    accepted = client.post(f"{GRAPH}/relations/{relation_id}/accept")
    assert accepted.status_code == 200 and accepted.json()["status"] == "confirmed"
    assert client.post(f"{GRAPH}/relations/{relation_id}/reject").status_code == 409


def test_unknown_relation_is_404(client):
    assert client.post(f"{GRAPH}/relations/00000000-0000-0000-0000-000000000001/accept").status_code == 404


def test_invalid_threshold_is_422(client):
    a = add(client, "A", A)
    assert client.post(f"{GRAPH}/generate/{a}", params={"threshold": 2}).status_code == 422


def test_graph_needs_authentication(settings):
    from fastapi.testclient import TestClient as _TC

    app = create_app(settings.model_copy(update={"dev_auth_enabled": False}))
    with _TC(app, raise_server_exceptions=False) as anonymous:
        Base.metadata.create_all(app.state.engine)
        assert anonymous.get(f"{GRAPH}/relations").status_code == 401