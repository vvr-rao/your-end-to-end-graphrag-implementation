"""M8b review: a weak BEARER_TOKEN is refused everywhere (CHAT, INGESTION,
render-init, deploy_smoke, diagnose); a server slows down wrong tokens per
address; render-init checks RENDER_API_KEY with a free call first. No network."""
from __future__ import annotations

import asyncio
import importlib.util
import logging
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.core import token_check as tc

ROOT = Path(__file__).resolve().parents[3]
GOOD = "a-test-token-long-enough-for-the-check-0123"


@pytest.mark.parametrize(("token", "says"), [
    ("replace-me-with-a-strong-random-token", "placeholder"),
    ("REPLACE-ME-with-something-long-enough-to-pass", "placeholder"),
    ("changeme", "placeholder"),
    ("", "not set"),
    (None, "not set"),
    ("x" * 31, "31 characters"),
])
def test_weak_tokens_are_refused(token, says):
    problem = tc.token_problem(token)
    assert problem and says in problem
    if token:
        assert token not in problem  # never quoted back
    with pytest.raises(tc.WeakTokenError, match="CHAT will not start") as err:
        tc.refuse_weak_token(token, "CHAT")
    assert "scripts/new_token.py" in str(err.value)


def test_a_good_token_passes():
    assert tc.token_problem(GOOD) is None
    assert tc.token_problem("x" * 32) is None
    tc.refuse_weak_token(GOOD, "CHAT")


def test_env_example_ships_no_token():
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    assert "BEARER_TOKEN=" in lines
    assert not any(line.startswith("BEARER_TOKEN=") and line != "BEARER_TOKEN=" for line in lines)
    assert "scripts/new_token.py" in "\n".join(lines)


@pytest.mark.parametrize("module", ["backend.app.main", "backend.app.ingestion.service"])
def test_chat_and_ingestion_refuse_to_start(module, monkeypatch):
    from backend.app.core.config import get_settings

    app = importlib.import_module(module).app
    said = []

    def stop(message):  # in place of os._exit, which would end pytest
        said.append(message)
        raise tc.WeakTokenError(message)

    monkeypatch.setattr(tc, "_exit", stop)
    monkeypatch.setenv("BEARER_TOKEN", "replace-me-with-a-strong-random-token")
    get_settings.cache_clear()
    try:
        with pytest.raises(tc.WeakTokenError), TestClient(app):
            pass
    finally:
        get_settings.cache_clear()
    assert len(said) == 1 and "will not start" in said[0] and "placeholder" in said[0]


def test_the_refusal_is_one_message_without_a_traceback(tmp_path):
    """The real server process: the message alone on stderr, exit code 78."""
    import os
    import subprocess
    import sys

    env = os.environ | {"BEARER_TOKEN": "short", "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    done = subprocess.run([sys.executable, "-m", "uvicorn", "backend.app.main:app", "--port", "0"], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == tc.EXIT_CONFIG, done.stderr[-2000:]
    assert "CHAT will not start: BEARER_TOKEN in .env is 5 characters long" in done.stderr
    assert "Traceback" not in done.stderr and "WeakTokenError" not in done.stderr


def _new_token():
    spec = importlib.util.spec_from_file_location("new_token", ROOT / "scripts" / "new_token.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_new_token_writes_only_its_line_and_never_prints_it(tmp_path):
    nt = _new_token()
    env = tmp_path / ".env"
    env.write_bytes(b"# keys\r\nOPENAI_API_KEY=o\r\nBEARER_TOKEN=replace-me-with-a-strong-random-token\r\nX=1\r\n")
    said = nt.write_token(env)
    text = env.read_bytes().decode("utf-8")
    token = next(line.split("=", 1)[1] for line in text.split("\r\n") if line.startswith("BEARER_TOKEN="))
    assert tc.token_problem(token) is None and token not in said
    assert text == f"# keys\r\nOPENAI_API_KEY=o\r\nBEARER_TOKEN={token}\r\nX=1\r\n"  # line endings kept
    assert "already has a good" in nt.write_token(env)  # a good one stays without --replace
    assert token in env.read_text(encoding="utf-8")
    nt.write_token(env, replace=True)
    assert token not in env.read_text(encoding="utf-8")


def test_new_token_makes_env_from_the_example(tmp_path):
    nt = _new_token()
    (tmp_path / ".env.example").write_bytes(b"A=1\nBEARER_TOKEN=\n")
    nt.write_token(tmp_path / ".env")
    lines = (tmp_path / ".env").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "A=1" and tc.token_problem(lines[1].split("=", 1)[1]) is None


def test_claude_code_may_not_run_the_token_writer():
    import json

    deny = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]["deny"]
    assert any("new_token.py" in rule for rule in deny)


# --- wrong tokens on a server ----------------------------------------------------

def _app(monkeypatch, env):
    from backend.app.api.middleware import auth
    from backend.app.core.config import get_settings

    monkeypatch.setenv("BEARER_TOKEN", GOOD)
    monkeypatch.setenv("ENV", env)
    get_settings.cache_clear()
    now = [1000.0]
    monkeypatch.setattr(auth, "LIMITER", tc.FailureLimiter(clock=lambda: now[0]))
    app = FastAPI()
    app.add_middleware(auth.BearerAuthMiddleware)

    @app.get("/x")
    def x():
        return {"ok": True}

    return TestClient(app), now


def _get(client, token, address="203.0.113.7"):
    return client.get("/x", headers={"Authorization": f"Bearer {token}", "X-Forwarded-For": f"10.0.0.1, {address}"})


def test_a_server_refuses_an_address_after_ten_wrong_tokens(monkeypatch, caplog):
    from backend.app.core.config import get_settings

    client, now = _app(monkeypatch, "production")
    try:
        with caplog.at_level(logging.INFO, logger=tc.__name__):
            for _ in range(9):
                assert _get(client, "wrong-guess").status_code == 401
            assert _get(client, GOOD).status_code == 200
            assert _get(client, "wrong-guess").status_code == 401  # the tenth
            r = _get(client, GOOD)
            assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0  # even the right one, meanwhile
            assert _get(client, GOOD, address="198.51.100.2").status_code == 200  # other addresses go on
            now[0] += tc.BLOCK_S + 1
            assert _get(client, GOOD).status_code == 200
        logged = caplog.text
        assert "10 wrong bearer tokens from 203.0.113.7 (address from x-forwarded-for)" in logged
        assert "client addresses are read from x-forwarded-for" in logged
        assert "wrong-guess" not in logged and GOOD not in logged
    finally:
        get_settings.cache_clear()


def test_failures_spread_over_minutes_are_not_refused(monkeypatch):
    from backend.app.core.config import get_settings

    client, now = _app(monkeypatch, "production")
    try:
        for _ in range(30):
            assert _get(client, "wrong").status_code == 401
            now[0] += 7  # 9 per minute at most
        assert _get(client, GOOD).status_code == 200
    finally:
        get_settings.cache_clear()


def test_on_this_computer_wrong_tokens_are_not_slowed(monkeypatch):
    from backend.app.core.config import get_settings

    client, _ = _app(monkeypatch, "development")
    try:
        for _ in range(20):
            assert _get(client, "wrong").status_code == 401
        assert _get(client, GOOD).status_code == 200
    finally:
        get_settings.cache_clear()


# --- render-init, deploy_smoke, diagnose -------------------------------------------

def _render_init(monkeypatch, tmp_path, token):
    from backend.app.cli import main as cli

    env = tmp_path / ".env"
    env.write_text(f"YEGI_SERVER_DATABASE_URL=postgresql://x\nBEARER_TOKEN={token}\nOPENAI_API_KEY=o\n", encoding="utf-8")
    monkeypatch.setenv("YEGI_ENV_FILE", str(env))
    args = type("A", (), {"llm_mode": "openai", "repo": "r", "branch": "main", "no_deploy": True})()
    return cli._cmd_render_init(args)


def test_render_init_refuses_the_placeholder(monkeypatch, tmp_path, capsys):
    assert _render_init(monkeypatch, tmp_path, "replace-me-with-a-strong-random-token") == 1
    out = capsys.readouterr().out
    assert "placeholder" in out and "new_token.py" in out and "replace-me-with" not in out


def test_render_init_refuses_a_short_token(monkeypatch, tmp_path, capsys):
    assert _render_init(monkeypatch, tmp_path, "short") == 1
    assert "5 characters" in capsys.readouterr().out


class _Owners:
    def __init__(self, reply):
        self.reply = reply

    async def __call__(self):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.mark.parametrize(("reply", "owner", "state"), [
    ("401", None, "refused"),
    ("403", None, "refused"),
    ([], None, "no access to the owner"),
    ([{"id": "tea-1", "name": "me"}], "tea-2", "no access to the owner"),
    ([{"id": "tea-1", "name": "me"}], None, "ok"),
    ([{"id": "tea-1", "name": "me"}], "tea-1", "ok"),
    ("500", None, "unreachable"),
    (httpx.ConnectError("no"), None, "unreachable"),
])
def test_render_key_check(monkeypatch, reply, owner, state):
    from backend.app.services import render_client as rc

    key = "rnd_secretkeyvalue123"
    client = rc.RenderClient(api_key=key, owner_id=owner)
    if isinstance(reply, str):
        reply = rc.RenderApiError(int(reply), f"body mentioning {key}")
    monkeypatch.setattr(client, "list_owners", _Owners(reply))
    got, fix, _ = asyncio.run(client.check_key())
    assert got == state and key not in fix
    if state == "refused":
        assert "Account Settings -> API Keys" in fix


def test_render_init_stops_on_a_refused_key_before_any_change(monkeypatch, tmp_path, capsys):
    from backend.app.services import render_client as rc

    changed = []

    async def refused(self):
        return ("refused", "Render refused RENDER_API_KEY. " + rc.CREATE_KEY, [])

    async def change(self, *a, **k):
        changed.append(a)

    monkeypatch.setenv("RENDER_API_KEY", "rnd_x")
    monkeypatch.setattr(rc.RenderClient, "check_key", refused)
    for name in ("list_services", "create_service", "update_service", "set_env_var", "delete_env_var"):
        if hasattr(rc.RenderClient, name):
            monkeypatch.setattr(rc.RenderClient, name, change)
    assert _render_init(monkeypatch, tmp_path, GOOD) == 1
    out = capsys.readouterr().out
    assert "RENDER_API_KEY: refused" in out and changed == [] and "rnd_x" not in out


def test_deploy_smoke_refuses_a_weak_token_without_a_request(monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("deploy_smoke_t", ROOT / "scripts" / "deploy_smoke.py")
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    monkeypatch.setenv("BEARER_TOKEN", "replace-me-with-a-strong-random-token")
    monkeypatch.setattr(smoke.httpx, "Client", lambda **k: pytest.fail("no request with a weak token"))
    assert smoke.main(["--backend", "http://127.0.0.1:9", "--list-only"]) == 1
    assert "placeholder" in capsys.readouterr().out


def test_diagnose_reports_a_weak_token(monkeypatch):
    from backend.app.core.config import get_settings
    from backend.app.ingestion import diagnose

    monkeypatch.setenv("BEARER_TOKEN", "short")
    get_settings.cache_clear()
    try:
        report = diagnose.Report()
        diagnose._settings(report)
        row = next(r for r in report.rows if r[1] == "bearer token")
        assert row[0] == diagnose.FAIL and "5 characters" in row[2] and "short" not in row[2].replace("5 characters", "")
    finally:
        get_settings.cache_clear()


def test_cloudflares_address_wins_over_the_proxy_chain(monkeypatch):
    """On Render the last X-Forwarded-For entry can be a proxy every client
    shares; CF-Connecting-IP (set by Cloudflare) is the client."""
    from types import SimpleNamespace

    def req(headers):
        return SimpleNamespace(headers={k.lower(): v for k, v in headers.items()}, client=SimpleNamespace(host="10.9.9.9"))

    shared = {"X-Forwarded-For": "198.51.100.5, 10.0.0.1"}
    assert tc.client_address(req(shared)) == ("10.0.0.1", "x-forwarded-for")
    assert tc.client_address(req({**shared, "CF-Connecting-IP": "198.51.100.5"})) == ("198.51.100.5", "cf-connecting-ip")
    assert tc.client_address(req({})) == ("10.9.9.9", "connection")
    monkeypatch.setenv("YEGI_CLIENT_IP_HEADER", "X-Real-IP")
    assert tc.client_address(req({**shared, "X-Real-IP": "203.0.113.9"})) == ("203.0.113.9", "x-real-ip")


def test_two_clients_behind_one_proxy_are_told_apart(monkeypatch):
    from backend.app.core.config import get_settings

    client, _ = _app(monkeypatch, "production")
    try:
        proxy = "10.0.0.1"
        for _ in range(10):
            client.get("/x", headers={"Authorization": "Bearer wrong", "X-Forwarded-For": f"203.0.113.7, {proxy}",
                                      "CF-Connecting-IP": "203.0.113.7"})
        ok = client.get("/x", headers={"Authorization": f"Bearer {GOOD}", "X-Forwarded-For": f"198.51.100.2, {proxy}",
                                       "CF-Connecting-IP": "198.51.100.2"})
        assert ok.status_code == 200  # the guesser is blocked, not everyone behind the proxy
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize(("path", "ignored"), [
    (".env", True), (".env.old", True), (".env.bak", True), (".env-backup", True), ("prod.env", True),
    ("sub/.env.local", True), (".env.example", False)])
def test_every_env_file_but_the_example_is_ignored(path, ignored):
    import subprocess

    done = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT)
    assert (done.returncode == 0) is ignored, path
