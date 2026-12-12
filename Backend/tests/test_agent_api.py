from app.db.base import Base
from app.main import create_app
from fastapi.testclient import TestClient

AGENT = "/api/v1/agent/run"
RAG = "Retrieval augmented generation (RAG) lets a model use your notes."


def test_agent_answers_a_question(client):
    client.post("/api/v1/sources/notes", json={"title": "RAG", "content": RAG})
    response = client.post(AGENT, json={"text": "What is retrieval augmented generation?"})
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "answer"
    assert [step["name"] for step in body["trace"]][0] == "guard"


def test_agent_refuses_anonymous_callers(settings):
    app = create_app(settings.model_copy(update={"dev_auth_enabled": False}))
    with TestClient(app, raise_server_exceptions=False) as anonymous:
        Base.metadata.create_all(app.state.engine)
        assert anonymous.post(AGENT, json={"text": "hi"}).status_code == 401


def test_agent_rejects_empty_and_extra_fields(client):
    assert client.post(AGENT, json={"text": ""}).status_code == 422
    assert client.post(AGENT, json={"text": "hi", "tool": "delete"}).status_code == 422


def test_agent_response_never_exposes_other_users_data(client, db_session):
    response = client.post(AGENT, json={"text": "find zebra quartz"})
    assert response.status_code == 200
    assert response.json()["data"].get("passages", []) == []