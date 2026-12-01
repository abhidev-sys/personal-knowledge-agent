import pytest
from fastapi.testclient import TestClient

from app.core.exceptions import ProviderUnavailableError
from app.db.base import Base
from app.db.models import Conversation, User
from app.main import create_app
from app.providers.llm import ScriptedLLM

ASK = "/api/v1/ask"
NOTES = "/api/v1/sources/notes"
RAG = "Retrieval augmented generation (RAG) lets a model answer from your own notes."
QUESTION = "What is retrieval augmented generation?"


@pytest.fixture
def ask_client(settings):
    app = create_app(settings.model_copy(update={"llm_backend": "mock"}))
    with TestClient(app, raise_server_exceptions=False) as test_client:
        Base.metadata.create_all(app.state.engine)
        yield test_client


def add_note(client, title, content):
    response = client.post(NOTES, json={"title": title, "content": content})
    assert response.status_code == 201, response.text
    return response.json()["source"]["id"]


def test_openapi_lists_the_ask_route(client):
    assert ASK in client.get("/openapi.json").json()["paths"]


def test_a_covered_question_returns_an_answer_with_citations(ask_client):
    source_id = add_note(ask_client, "RAG", RAG)
    response = ask_client.post(ASK, json={"question": QUESTION})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered" and body["error_code"] is None
    assert body["answer"].endswith("[1].")
    (citation,) = body["citations"]
    assert citation["label"] == 1 and citation["source_id"] == source_id
    assert citation["source_title"] == "RAG" and citation["source_type"] == "note"
    assert citation["excerpt"] == RAG and citation["char_start"] == 0
    assert body["evidence"]["verdict"] == "sufficient" and body["evidence"]["coverage"] == 1.0
    assert body["faithfulness"]["score"] == 1.0
    assert body["llm"] == {"provider": "mock", "model": "mock-extractive-1"}
    assert body["usage"]["prompt_tokens"] > 0
    assert body["conversation_id"] and body["message_id"]
    assert "total" in body["timings_ms"]


def test_an_uncovered_question_is_a_refusal_not_an_error(ask_client):
    add_note(ask_client, "RAG", RAG)
    response = ask_client.post(ASK, json={"question": "What is the capital of Mongolia?"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "insufficient_evidence"
    assert body["citations"] == [] and body["sources_considered"] == []
    assert body["evidence"]["verdict"] == "insufficient"
    assert body["evidence"]["missing_terms"] == ["capital", "mongolia"]
    assert body["llm"] == {"provider": None, "model": None}


def test_follow_up_questions_join_the_conversation(ask_client):
    add_note(ask_client, "RAG", RAG)
    first = ask_client.post(ASK, json={"question": QUESTION}).json()
    second = ask_client.post(ASK, json={"question": QUESTION, "conversation_id": first["conversation_id"]}).json()
    assert second["conversation_id"] == first["conversation_id"]
    assert second["message_id"] != first["message_id"]


def test_without_a_configured_model_the_passages_are_returned(client):
    add_note(client, "RAG", RAG)
    response = client.post(ASK, json={"question": QUESTION})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "error" and body["error_code"] == "llm_not_configured"
    assert body["citations"] == [] and len(body["sources_considered"]) >= 1


def test_a_model_outage_degrades_gracefully(client):
    add_note(client, "RAG", RAG)
    client.app.state.llm = ScriptedLLM(ProviderUnavailableError("down"))
    body = client.post(ASK, json={"question": QUESTION}).json()
    assert body["status"] == "error" and body["error_code"] == "llm_unavailable"
    assert body["sources_considered"][0]["excerpt"] == RAG


def test_an_external_model_needs_the_users_permission(client):
    add_note(client, "RAG", RAG)
    llm = ScriptedLLM("RAG lets a model use notes [1].", is_external=True)
    client.app.state.llm = llm
    response = client.post(ASK, json={"question": QUESTION})
    assert response.status_code == 403 and response.json()["error"]["code"] == "forbidden"
    assert llm.calls == []


def test_the_source_type_filter_limits_the_evidence(ask_client):
    add_note(ask_client, "RAG", RAG)
    only_markdown = ask_client.post(ASK, json={"question": QUESTION, "source_types": ["markdown"]}).json()
    assert only_markdown["status"] == "insufficient_evidence"
    only_notes = ask_client.post(ASK, json={"question": QUESTION, "source_types": ["note"]}).json()
    assert only_notes["status"] == "answered"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "x", "extra": 1},
        {"question": "x", "mode": "fuzzy"},
        {"question": "x", "source_types": ["video"]},
        {"question": "x", "conversation_id": "not-a-uuid"},
    ],
)
def test_bad_payloads_are_422(ask_client, payload):
    assert ask_client.post(ASK, json=payload).status_code == 422


def test_blank_and_overlong_questions_are_rejected(ask_client):
    blank = ask_client.post(ASK, json={"question": "   "})
    assert blank.status_code == 422 and blank.json()["error"]["code"] == "invalid_input"
    assert ask_client.post(ASK, json={"question": "word " * 200}).status_code == 422


def test_unknown_or_foreign_conversations_are_404(ask_client):
    app = ask_client.app
    with app.state.session_factory() as session:
        other = User(email="someone@example.com")
        session.add(other)
        session.commit()
        conversation = Conversation(owner_id=other.id, title="theirs")
        session.add(conversation)
        session.commit()
        foreign_id = str(conversation.id)
    for conversation_id in (foreign_id, "00000000-0000-0000-0000-000000000001"):
        response = ask_client.post(ASK, json={"question": QUESTION, "conversation_id": conversation_id})
        assert response.status_code == 404


def test_asking_needs_authentication(settings):
    app = create_app(settings.model_copy(update={"dev_auth_enabled": False}))
    with TestClient(app, raise_server_exceptions=False) as anonymous:
        Base.metadata.create_all(app.state.engine)
        assert anonymous.post(ASK, json={"question": "x"}).status_code == 401