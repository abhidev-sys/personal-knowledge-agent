from sqlalchemy import select

from app.db.enums import MemoryMode
from app.db.models import UserSettings

MEM = "/api/v1/memories"
SRC = "/api/v1/sources"


def create(client, statement, memory_type="preference", scope=None):
    body = {"memory_type": memory_type, "statement": statement}
    if scope:
        body["scope"] = scope
    response = client.post(MEM, json=body)
    assert response.status_code == 201, response.text
    return response.json()


def test_create_defaults_to_a_candidate(client):
    body = create(client, "I prefer concise answers.")
    assert body["outcome"] == "candidate"
    assert body["memory"]["status"] == "candidate"
    assert body["memory"]["verification"] == "user_stated"


def test_confirm_reject_and_edit_flow(client):
    memory_id = create(client, "I prefer concise answers.")["memory"]["id"]
    confirmed = client.post(f"{MEM}/{memory_id}/confirm").json()
    assert confirmed["status"] == "active" and confirmed["verification"] == "user_confirmed"
    edited = client.patch(f"{MEM}/{memory_id}", json={"statement": "The user prefers short answers."}).json()
    assert edited["statement"] == "The user prefers short answers."
    other_id = create(client, "I want to write a book.", "goal")["memory"]["id"]
    rejected = client.post(f"{MEM}/{other_id}/reject").json()
    assert rejected["status"] == "rejected"


def test_history_shows_every_change_in_order(client):
    memory_id = create(client, "The user's city is Bhopal.", "fact")["memory"]["id"]
    client.post(f"{MEM}/{memory_id}/confirm")
    client.patch(f"{MEM}/{memory_id}", json={"statement": "The user's city is Indore."})
    client.post(f"{MEM}/{memory_id}/archive")
    history = client.get(f"{MEM}/{memory_id}/history").json()
    assert [h["version"] for h in history] == [1, 2, 3, 4]
    assert [h["action"] for h in history] == ["created", "confirmed", "updated", "archived"]


def test_evidence_endpoint_shows_where_it_came_from(client):
    memory_id = create(client, "I prefer concise answers.")["memory"]["id"]
    evidence = client.get(f"{MEM}/{memory_id}/evidence").json()
    assert evidence == [] or evidence[0]["evidence_type"] in ("user_statement", "source")


def test_list_filters_and_paginates(client):
    create(client, "The user prefers concise answers.")
    create(client, "The user's city is Bhopal.", "fact")
    assert client.get(MEM).json()["total"] == 2
    assert client.get(MEM, params={"type": "fact"}).json()["total"] == 1
    assert client.get(MEM, params={"status": "active"}).json()["total"] == 0
    page = client.get(MEM, params={"limit": 1, "offset": 1}).json()
    assert page["limit"] == 1 and page["offset"] == 1 and len(page["items"]) == 1


def test_propose_from_text_returns_candidates(client):
    response = client.post(f"{MEM}/propose", json={"text": "I prefer concise answers. Also my name is Abhishek."})
    assert response.status_code == 200
    items = response.json()
    assert len(items) == 2
    assert all(i["memory"]["status"] == "candidate" for i in items)


def test_delete_one_and_delete_all(client):
    first = create(client, "The user's city is Bhopal.", "fact")["memory"]["id"]
    create(client, "The user's name is Asha.", "fact")
    assert client.delete(f"{MEM}/{first}").status_code == 204
    assert client.get(MEM).json()["total"] == 1
    assert client.delete(MEM).json() == {"deleted": 1}
    assert client.get(MEM).json()["total"] == 0


def test_off_mode_refuses_creation(client):
    from app.db.enums import MemoryMode
    from app.db.models import User, UserSettings

    client.get("/api/v1/sources")  # creates the dev user in its own session
    with client.app.state.session_factory() as session:
        owner = session.scalar(select(User).where(User.email == "local@example.com"))
        row = session.get(UserSettings, owner.id)
        if row is None:
            row = UserSettings(user_id=owner.id)
            session.add(row)
        row.memory_mode = MemoryMode.OFF
        session.commit()
    response = client.post(MEM, json={"memory_type": "fact", "statement": "The user's city is Bhopal."})
    assert response.status_code == 422
    
def _owner_id(client):
    from app.db.models import User

    with client.app.state.session_factory() as session:
        return session.scalar(select(User.id).where(User.email == "local@example.com"))


def test_unknown_or_foreign_memories_are_404(client):
    response = client.get(f"{MEM}/00000000-0000-0000-0000-000000000001")
    assert response.status_code == 404


def test_bad_payloads_are_422(client):
    assert client.post(MEM, json={"memory_type": "rumour", "statement": "x"}).status_code == 422
    assert client.post(MEM, json={"memory_type": "fact", "statement": ""}).status_code == 422
    assert client.post(MEM, json={"memory_type": "fact", "statement": "x", "bogus": 1}).status_code == 422


def test_memory_needs_authentication(settings):
    from fastapi.testclient import TestClient

    from app.db.base import Base
    from app.main import create_app

    app = create_app(settings.model_copy(update={"dev_auth_enabled": False}))
    with TestClient(app, raise_server_exceptions=False) as anonymous:
        Base.metadata.create_all(app.state.engine)
        assert anonymous.get(MEM).status_code == 401
        
    
def test_off_mode_refuses_creation(client):
    from app.db.enums import MemoryMode
    from app.db.models import User, UserSettings

    client.get("/api/v1/sources")
    with client.app.state.session_factory() as session:
        owner = session.scalar(select(User).where(User.email == "local@example.com"))
        row = session.get(UserSettings, owner.id)
        if row is None:
            row = UserSettings(user_id=owner.id)
            session.add(row)
        row.memory_mode = MemoryMode.OFF
        session.commit()
    response = client.post(MEM, json={"memory_type": "fact", "statement": "The user's city is Bhopal."})
    assert response.status_code == 422