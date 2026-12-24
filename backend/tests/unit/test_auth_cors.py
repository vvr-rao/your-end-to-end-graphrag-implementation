"""A wrong token reaches the browser as a 401 it can read (CORS headers on it),
and tokens are compared in constant time."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

ORIGIN = "http://localhost:5173"  # the default allowed origin outside compose


@pytest.fixture
def client() -> TestClient:
    from backend.app.main import app

    return TestClient(app)  # no `with`: the startup database check does not run


def _token() -> str:
    from backend.app.core.config import get_settings

    return get_settings().bearer_token


def test_a_wrong_token_gets_a_401_the_browser_can_read(client: TestClient) -> None:
    r = client.get("/auth/check", headers={"Origin": ORIGIN, "Authorization": "Bearer wrong"})
    assert r.status_code == 401
    assert r.headers.get("access-control-allow-origin") == ORIGIN
    r = client.get("/auth/check", headers={"Origin": ORIGIN})
    assert r.status_code == 401 and r.headers.get("access-control-allow-origin") == ORIGIN


def test_the_right_token_is_accepted(client: TestClient) -> None:
    r = client.get("/auth/check", headers={"Origin": ORIGIN, "Authorization": f"Bearer {_token()}"})
    assert r.status_code == 200 and r.json()["ok"] is True
    assert r.headers.get("access-control-allow-origin") == ORIGIN


def test_preflight_needs_no_token(client: TestClient) -> None:
    r = client.options("/qa", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST",
                                       "Access-Control-Request-Headers": "authorization,content-type"})
    assert r.status_code == 200 and r.headers.get("access-control-allow-origin") == ORIGIN


def test_another_origin_gets_no_cors_headers(client: TestClient) -> None:
    r = client.get("/auth/check", headers={"Origin": "https://evil.example", "Authorization": "Bearer wrong"})
    assert r.status_code == 401 and "access-control-allow-origin" not in r.headers


def test_tokens_are_compared_in_constant_time(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.api.middleware import auth

    seen: list[tuple[bytes, bytes]] = []
    real = auth.secrets.compare_digest
    monkeypatch.setattr(auth.secrets, "compare_digest", lambda a, b: seen.append((a, b)) or real(a, b))
    assert auth.token_ok(_token()) and not auth.token_ok(_token() + "x") and not auth.token_ok(None)
    assert len(seen) == 2  # every given token went through compare_digest; None never reaches it


def test_the_token_check_is_not_an_mcp_tool() -> None:
    from backend.app.main import mcp

    assert "auth_check" not in {t.name for t in mcp.tools}
