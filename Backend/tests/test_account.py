import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.db.base import Base
from app.db.models import Source, User
from app.main import create_app

PASSWORD = "correct horse battery"
NEW_PASSWORD = "another long passphrase"
RAG = "Retrieval augmented generation (RAG) lets a model use your notes."


@pytest.fixture
def auth_client(settings):
    app = create_app(settings.model_copy(update={"dev_auth_enabled": False}))
    with TestClient(app, raise_server_exceptions=False) as c:
        Base.metadata.create_all(app.state.engine)
        yield c


def signup(client, email="u@example.com", password=PASSWORD):
    assert client.post("/api/v1/auth/register", json={"email": email, "password": password}).status_code == 201
    token = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_export_contains_my_data_and_no_secrets(auth_client):
    headers = signup(auth_client)
    auth_client.post("/api/v1/sources/notes", json={"title": "Mine", "content": "my private note text"}, headers=headers)
    auth_client.post("/api/v1/ask", json={"question": "my private note"}, headers=headers)
    response = auth_client.get("/api/v1/account/export", headers=headers)
    assert response.status_code == 200
    assert response.headers["content-disposition"].startswith("attachment")
    payload = response.json()
    assert payload["account"]["email"] == "u@example.com"
    assert payload["sources"][0]["content_text"] == "my private note text"
    assert len(payload["conversations"]) == 1
    text = response.text
    assert "password_hash" not in text and "token_hash" not in text
    assert headers["Authorization"].split()[1] not in text


def test_change_password_signs_everything_out(auth_client):
    headers = signup(auth_client)
    wrong = auth_client.post(
        "/api/v1/account/password",
        json={"current_password": "wrong password here", "new_password": NEW_PASSWORD},
        headers=headers,
    )
    assert wrong.status_code == 403
    changed = auth_client.post(
        "/api/v1/account/password",
        json={"current_password": PASSWORD, "new_password": NEW_PASSWORD},
        headers=headers,
    )
    assert changed.status_code == 204
    assert auth_client.get("/api/v1/auth/me", headers=headers).status_code == 401
    assert auth_client.post("/api/v1/auth/login", json={"email": "u@example.com", "password": PASSWORD}).status_code == 401
    assert auth_client.post("/api/v1/auth/login", json={"email": "u@example.com", "password": NEW_PASSWORD}).status_code == 200


def test_delete_account_needs_the_password(auth_client):
    headers = signup(auth_client)
    body = {"password": "wrong password here", "confirm": "DELETE"}
    assert auth_client.request("DELETE", "/api/v1/account", json=body, headers=headers).status_code == 403


def test_delete_account_removes_rows_and_uploaded_files(auth_client):
    headers = signup(auth_client)
    auth_client.post(
        "/api/v1/sources/upload",
        files={"file": ("n.md", b"# N\nsome file body text", "text/markdown")},
        headers=headers,
    )
    with auth_client.app.state.session_factory() as session:
        path = session.scalar(select(Source.storage_path).where(Source.storage_path.is_not(None)))
    storage = auth_client.app.state.storage
    assert path
    storage.read(path)  # exists before deletion

    body = {"password": PASSWORD, "confirm": "DELETE"}
    assert auth_client.request("DELETE", "/api/v1/account", json=body, headers=headers).status_code == 204

    with auth_client.app.state.session_factory() as session:
        assert session.scalar(select(func.count()).select_from(User).where(User.email == "u@example.com")) == 0
        assert session.scalar(select(func.count()).select_from(Source)) == 0
    with pytest.raises(FileNotFoundError):
        storage.read(path)
    assert auth_client.get("/api/v1/auth/me", headers=headers).status_code == 401


def test_deleting_one_account_leaves_others_intact(auth_client):
    first = signup(auth_client, "first@example.com")
    second = signup(auth_client, "second@example.com")
    auth_client.post("/api/v1/sources/notes", json={"title": "Keep", "content": RAG}, headers=second)
    body = {"password": PASSWORD, "confirm": "DELETE"}
    assert auth_client.request("DELETE", "/api/v1/account", json=body, headers=first).status_code == 204
    assert auth_client.get("/api/v1/sources", headers=second).json()["total"] == 1