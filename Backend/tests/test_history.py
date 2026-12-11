import uuid
from datetime import timedelta

from app.db.types import utcnow
from app.services.history import purge_expired

SETTINGS = "/api/v1/settings"
HISTORY = "/api/v1/history/conversations"
RAG = "Retrieval augmented generation (RAG) lets a model use your notes."


def ask(client, question="What is retrieval augmented generation?"):
    response = client.post("/api/v1/ask", json={"question": question})
    assert response.status_code == 200, response.text
    return response.json()


def test_an_exchange_appears_in_history(client):
    client.post("/api/v1/sources/notes", json={"title": "RAG", "content": RAG})
    body = ask(client)
    listing = client.get(HISTORY).json()
    assert listing["total"] == 1
    item = listing["items"][0]
    assert item["id"] == body["conversation_id"]
    assert item["message_count"] == 2
    detail = client.get(f"{HISTORY}/{item['id']}").json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]


def test_detail_includes_citations_and_memories_that_shaped_the_answer(client):
    client.post("/api/v1/sources/notes", json={"title": "RAG", "content": RAG})
    body = ask(client)
    detail = client.get(f"{HISTORY}/{body['conversation_id']}").json()
    assert "citations" in detail["messages"][1]
    assert "memories" in detail["messages"][1]


def test_delete_one_conversation(client):
    ask(client)
    conversation_id = client.get(HISTORY).json()["items"][0]["id"]
    assert client.delete(f"{HISTORY}/{conversation_id}").status_code == 204
    assert client.get(HISTORY).json()["total"] == 0
    assert client.get(f"{HISTORY}/{conversation_id}").status_code == 404


def test_delete_all_conversations(client):
    ask(client, "What is retrieval augmented generation?")
    ask(client, "How does retrieval work?")
    assert client.delete(HISTORY).json() == {"deleted": 2}
    assert client.get(HISTORY).json()["total"] == 0


def test_history_is_not_saved_when_persistence_is_off(client):
    client.patch(SETTINGS, json={"persist_conversations": False})
    body = ask(client)
    assert body["conversation_id"] is None
    assert client.get(HISTORY).json()["total"] == 0


def test_unknown_conversation_is_404(client):
    assert client.get(f"{HISTORY}/{uuid.uuid4()}").status_code == 404


def test_retention_purges_only_old_conversations(client):
    ask(client)
    client.patch(SETTINGS, json={"conversation_retention_days": 7})
    with client.app.state.session_factory() as session:
        assert purge_expired(session, now=utcnow()) == 0
        assert purge_expired(session, now=utcnow() + timedelta(days=8)) == 1
    assert client.get(HISTORY).json()["total"] == 0


def test_without_retention_history_is_kept(client):
    ask(client)
    with client.app.state.session_factory() as session:
        assert purge_expired(session, now=utcnow() + timedelta(days=3650)) == 0
    assert client.get(HISTORY).json()["total"] == 1