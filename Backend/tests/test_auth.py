import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.core.exceptions import AuthenticationRequiredError
from app.db.base import Base
from app.db.models import LoginSession, UserCredential
from app.main import create_app
from app.services.auth import AuthService, check_password_policy, hash_token

PASSWORD = "correct horse battery"


def test_password_policy():
    check_password_policy(PASSWORD)
    for weak in ["short", "aaaaaaaaaaaaaaaa"]:
        with pytest.raises(Exception):
            check_password_policy(weak)


def test_register_then_login_then_me(db_session, settings):
    svc = AuthService(db_session, settings)
    user = svc.register("Ada@Example.com", PASSWORD)
    assert user.email == "ada@example.com"
    issued = svc.login("ADA@example.com", PASSWORD)
    assert svc.user_for_token(issued.token).id == user.id


def test_tokens_are_stored_only_as_hashes(db_session, settings):
    svc = AuthService(db_session, settings)
    svc.register("b@example.com", PASSWORD)
    issued = svc.login("b@example.com", PASSWORD)
    row = db_session.scalar(select(LoginSession))
    assert row.token_hash == hash_token(issued.token)
    assert issued.token not in row.token_hash


def test_wrong_password_and_unknown_email_look_the_same(db_session, settings):
    from app.core.exceptions import AppError

    svc = AuthService(db_session, settings)
    svc.register("c@example.com", PASSWORD)
    messages = set()
    for email, password in [("c@example.com", "wrong password here"), ("nobody@example.com", PASSWORD)]:
        with pytest.raises(AppError) as info:
            svc.login(email, password)
        messages.add(info.value.message)
    assert messages == {"Invalid email or password."}


def test_repeated_failures_lock_the_account(db_session, settings):
    from app.services.auth import LockedError

    svc = AuthService(db_session, settings)
    svc.register("d@example.com", PASSWORD)
    for _ in range(5):
        with pytest.raises(Exception):
            svc.login("d@example.com", "wrong password here")
    with pytest.raises(LockedError):
        svc.login("d@example.com", PASSWORD)  # even the right password is refused while locked


def test_logout_revokes_the_token(db_session, settings):
    svc = AuthService(db_session, settings)
    svc.register("e@example.com", PASSWORD)
    issued = svc.login("e@example.com", PASSWORD)
    svc.logout(issued.token)
    assert svc.user_for_token(issued.token) is None


def test_duplicate_email_is_refused(db_session, settings):
    from app.services.auth import EmailTakenError

    svc = AuthService(db_session, settings)
    svc.register("f@example.com", PASSWORD)
    with pytest.raises(EmailTakenError):
        svc.register("F@example.com", PASSWORD)


@pytest.fixture
def auth_client(settings):
    app = create_app(settings.model_copy(update={"dev_auth_enabled": False}))
    with TestClient(app, raise_server_exceptions=False) as c:
        Base.metadata.create_all(app.state.engine)
        yield c


def test_api_register_login_me_logout(auth_client):
    assert auth_client.post("/api/v1/auth/register", json={"email": "g@example.com", "password": PASSWORD}).status_code == 201
    token = auth_client.post("/api/v1/auth/login", json={"email": "g@example.com", "password": PASSWORD}).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert auth_client.get("/api/v1/auth/me", headers=headers).json()["email"] == "g@example.com"
    assert auth_client.post("/api/v1/auth/logout", headers=headers).status_code == 204
    assert auth_client.get("/api/v1/auth/me", headers=headers).status_code == 401


def test_routes_refuse_anonymous_callers(auth_client):
    assert auth_client.get("/api/v1/sources").status_code == 401
    assert auth_client.get("/api/v1/memories").status_code == 401


def test_each_user_sees_only_their_own_data(auth_client):
    for email in ("h1@example.com", "h2@example.com"):
        auth_client.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD})
    tokens = {
        email: auth_client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD}).json()["access_token"]
        for email in ("h1@example.com", "h2@example.com")
    }
    first = auth_client.post(
        "/api/v1/sources/notes", json={"title": "Mine", "content": "private text one"},
        headers={"Authorization": f"Bearer {tokens['h1@example.com']}"},
    ).json()["source"]["id"]
    other = {"Authorization": f"Bearer {tokens['h2@example.com']}"}
    assert auth_client.get(f"/api/v1/sources/{first}", headers=other).status_code == 404
    assert auth_client.get("/api/v1/sources", headers=other).json()["total"] == 0


def test_bad_token_is_401_even_when_dev_auth_is_on(client):
    response = client.get("/api/v1/sources", headers={"Authorization": "Bearer not-a-real-token"})
    assert response.status_code == 401