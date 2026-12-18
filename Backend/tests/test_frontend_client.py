import httpx
import pytest

from frontend.api_client import ApiClient, ApiError


def fake_backend(routes):
    def handler(request: httpx.Request) -> httpx.Response:
        key = (request.method, request.url.path)
        if key not in routes:
            return httpx.Response(404, json={"error": {"code": "not_found", "message": "Nope."}})
        return routes[key](request)

    return httpx.MockTransport(handler)


def test_login_stores_the_token_and_sends_it_next_time():
    seen = {}

    def me(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"email": "a@example.com"})

    client = ApiClient(
        "http://test",
        transport=fake_backend({
            ("POST", "/api/v1/auth/login"): lambda r: httpx.Response(200, json={"access_token": "tok123"}),
            ("GET", "/api/v1/auth/me"): me,
        }),
    )
    session = client.login("a@example.com", "pw")
    assert session.token == "tok123"
    client.me()
    assert seen["auth"] == "Bearer tok123"


def test_backend_errors_become_safe_messages():
    client = ApiClient(
        "http://test",
        transport=fake_backend({
            ("POST", "/api/v1/auth/login"): lambda r: httpx.Response(
                401, json={"error": {"code": "invalid_credentials", "message": "Invalid email or password."}}
            ),
        }),
    )
    with pytest.raises(ApiError) as info:
        client.login("a@example.com", "wrong")
    assert info.value.status == 401
    assert info.value.code == "invalid_credentials"
    assert info.value.message == "Invalid email or password."


def test_non_json_error_does_not_leak_or_crash():
    client = ApiClient(
        "http://test",
        transport=fake_backend({
            ("GET", "/api/v1/auth/me"): lambda r: httpx.Response(500, text="<html>traceback</html>"),
        }),
    )
    with pytest.raises(ApiError) as info:
        client.me()
    assert info.value.message == "Something went wrong."
    assert "traceback" not in info.value.message


def test_logout_clears_the_token():
    client = ApiClient(
        "http://test",
        transport=fake_backend({
            ("POST", "/api/v1/auth/logout"): lambda r: httpx.Response(204),
        }),
    )
    client.token = "tok"
    client.logout()
    assert client.token is None