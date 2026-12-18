"""The only place the UI talks to the backend. No business rules here: the backend decides."""
from dataclasses import dataclass
from typing import Any

import httpx


class ApiError(Exception):
    """A backend error, reduced to a code and a message that is safe to show the user."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass
class Session:
    token: str
    email: str


class ApiClient:
    def __init__(self, base_url: str, transport: httpx.BaseTransport | None = None) -> None:
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=60, transport=transport)
        self.token: str | None = None

    def close(self) -> None:
        self._http.close()

    # ------------------------------------------------------------- internals
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        response = self._http.request(method, path, headers=self._headers(), **kwargs)
        if response.status_code >= 400:
            raise _to_error(response)
        return response

    # ------------------------------------------------------------- auth
    def register(self, email: str, password: str) -> None:
        self._request("POST", "/api/v1/auth/register", json={"email": email, "password": password})

    def login(self, email: str, password: str) -> Session:
        data = self._request(
            "POST", "/api/v1/auth/login", json={"email": email, "password": password}
        ).json()
        self.token = data["access_token"]
        return Session(token=self.token, email=email)

    def logout(self) -> None:
        if self.token:
            self._request("POST", "/api/v1/auth/logout")
        self.token = None

    def me(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/auth/me").json()


def _to_error(response: httpx.Response) -> ApiError:
    try:
        body = response.json()
        error = body.get("error", {})
        code = str(error.get("code", "error"))
        message = str(error.get("message", "Something went wrong."))
    except ValueError:
        code, message = "error", "Something went wrong."
    if code == "authentication_required":
        message = "Please sign in again."
    return ApiError(response.status_code, code, message)