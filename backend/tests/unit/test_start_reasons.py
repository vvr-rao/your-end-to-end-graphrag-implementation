"""Why CHAT or INGESTION is not there, for the browser; the servers' own log lines;
and who gave an approval. No network, no database."""
from __future__ import annotations

import argparse
import importlib
import io
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

from backend.app.core import logs
from backend.app.core import token_check as tc
from backend.app.services import key_check

ROOT = Path(__file__).resolve().parents[3]
WEAK = "short-token"
UI = "http://localhost:8080"


@pytest.mark.parametrize(("module", "who", "route"), [
    ("backend.app.main", "CHAT", "/auth/check"), ("backend.app.ingestion.service", "INGESTION", "/info")])
def test_with_a_weak_token_nothing_is_served_but_the_reason(module, who, route, monkeypatch, capsys):
    from backend.app.core.config import get_settings

    app = importlib.import_module(module).app
    monkeypatch.setenv("YEGI_EXPLAIN_START", "yes")  # docker-compose.yml
    monkeypatch.setenv("BEARER_TOKEN", WEAK)
    get_settings.cache_clear()
    try:
        with TestClient(app) as client:
            for path in ("/health", route, "/docs", "/openapi.json", "/mcp"):
                r = client.get(path, headers={"Authorization": f"Bearer {WEAK}"})  # the right (weak) token does not help
                assert r.status_code == 503, path
                assert r.json()["status"] == "not started" and r.json()["service"] == who
                assert "11 characters" in r.json()["detail"] and "docker compose up -d" in r.json()["detail"]
                assert WEAK not in r.text
        assert f"{who} will not start" in capsys.readouterr().err
    finally:
        tc._refusal.clear()
        get_settings.cache_clear()


def test_the_browser_may_read_the_reason():
    """The 503 passes through CORS, else the browser would only say "Failed to fetch"."""
    from starlette.middleware.cors import CORSMiddleware

    for module in ("backend.app.main", "backend.app.ingestion.service"):
        order = [m.cls for m in importlib.import_module(module).app.user_middleware]  # outermost first
        assert order.index(CORSMiddleware) < order.index(tc.NotStartedMiddleware), module
        assert order.index(tc.NotStartedMiddleware) == 1, module  # before the token check


def test_only_docker_compose_explains_a_server_still_stops():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert compose["services"]["chat"]["environment"]["YEGI_EXPLAIN_START"] == "yes"
    assert "YEGI_EXPLAIN_START" not in (ROOT / "render.yaml").read_text(encoding="utf-8")
    assert "YEGI_EXPLAIN_START" not in (ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")


def test_health_names_the_stack(monkeypatch):
    monkeypatch.setenv("YEGI_STACK", "my-clone")
    assert tc.stack() == {"stack": "my-clone"}
    monkeypatch.setenv("YEGI_STACK", "")
    assert tc.stack() == {}


# --- missing keys ----------------------------------------------------------------------

def _keys(**given):
    return SimpleNamespace(**{p["attr"]: given.get(p["attr"]) for p in key_check.PROVIDERS.values()})


def test_the_keys_a_question_needs():
    models = {"embeddings": {"provider": "openai", "model": "e"}, "tasks": {
        "answer_simple_qa": {"provider": "anthropic", "model": "a"},
        "query_decompose": {"provider": "groq", "model": "g", "fallback_provider": "openai"},
        "class_proposal": {"provider": "deepinfra", "model": "d"}}}  # builds a graph: CHAT does not need it

    def missing(**given):
        return key_check.missing(models, _keys(**given), key_check.CHAT_TASKS)

    assert missing() == ["ANTHROPIC_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"]
    assert missing(openai_api_key="k", anthropic_api_key="sk-...") == ["ANTHROPIC_API_KEY"]  # an example value
    assert missing(openai_api_key="k", anthropic_api_key="k") == []


def test_every_task_a_question_can_use_is_in_the_shipped_models_file():
    models = yaml.safe_load((ROOT / "config" / "models.openai.example.yaml").read_text(encoding="utf-8"))
    assert set(key_check.CHAT_TASKS) <= set(models["tasks"])
    assert key_check.missing(models, _keys(), key_check.CHAT_TASKS) == ["OPENAI_API_KEY"]


def test_the_key_check_as_a_command_prints_no_key(monkeypatch, capsys):
    from backend.app.core import config

    key = "sk-invented-key-0123456789"

    async def refused(url, headers):
        return 401, None

    async def check(models, settings):
        return [await key_check.check_one("openai", key, {"m"}, get=refused)]

    monkeypatch.setattr(config, "get_settings", lambda: SimpleNamespace(models_config={}))
    monkeypatch.setattr(key_check, "check", check)
    assert key_check.main() == 1
    out = capsys.readouterr().out
    assert "OpenAI refused OPENAI_API_KEY." in out and key not in out and "Check again" not in out


# --- the servers' log lines --------------------------------------------------------------

@pytest.fixture
def our_loggers():
    """Put back as they were afterwards."""
    before = {n: (logging.getLogger(n).level, list(logging.getLogger(n).handlers)) for n in logs.LOGGERS}
    yield
    for name, (level, handlers) in before.items():
        logging.getLogger(name).setLevel(level)
        logging.getLogger(name).handlers[:] = handlers


def test_info_lines_are_shown_once_at_the_level_asked_for(our_loggers, monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr(sys, "stderr", out)
    monkeypatch.setattr(logging.getLogger(), "handlers", [])  # pytest adds its own when the test begins
    assert logs.show_logs("info") == "INFO" and logs.show_logs("INFO") == "INFO"  # twice: still one line each
    logging.getLogger("backend.app.main").info("CHAT started")
    logging.getLogger("backend.app.main").debug("not shown")
    logging.getLogger("httpx").info("a request address: not ours to show")
    assert out.getvalue() == "INFO backend.app.main: CHAT started\n"
    assert logs.show_logs("warning") == "WARNING"
    logging.getLogger("backend.app.main").info("quiet now")
    assert "quiet" not in out.getvalue()
    assert logs.show_logs("nonsense") == logs.show_logs(None) == "INFO"


def test_the_real_server_shows_its_info_lines():
    """`uvicorn backend.app.main:app`, as on Render: the start line is there, once."""
    env = os.environ | {"BEARER_TOKEN": "a-test-token-long-enough-for-the-check-0123", "LOG_LEVEL": "INFO",
                        "DATABASE_URL": "postgresql://nobody:x@127.0.0.1:9/none_test",
                        "CONVERSATIONS_DATABASE_URL": "postgresql://nobody:x@127.0.0.1:9/none_chat_test",
                        "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    code = ("import threading, uvicorn\n"
            "s = uvicorn.Server(uvicorn.Config('backend.app.main:app', port=0))\n"
            "def stop():\n"
            "    import time\n"
            "    while not s.started: time.sleep(0.1)\n"
            "    s.should_exit = True\n"
            "threading.Thread(target=stop, daemon=True).start()\n"
            "s.run()\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert done.stderr.count("INFO backend.app.main: CHAT started (log level INFO, database unreachable)") == 1, done.stderr[-2000:]
    assert env["BEARER_TOKEN"] not in done.stderr


# --- who approved --------------------------------------------------------------------------

@pytest.mark.parametrize(("flag", "marked", "shell", "terminal", "says"), [
    (True, None, None, False, "Claude Code, for the user"),
    (True, None, None, True, "Claude Code, for the user"),
    (False, "browser", "1", False, "the user, in the browser"),  # a service Claude Code started
    (False, "claude-code", None, False, "Claude Code, for the user"),  # its --detach process
    (False, None, "1", False, "Claude Code, for the user"),  # without Docker
    (False, "terminal", None, False, "the user, in a terminal"),  # your --detach process
    (False, None, None, True, "the user, in a terminal"),
    (False, None, None, False, "a command without a terminal (a script; not known who)")])
def test_who_approved(flag, marked, shell, terminal, says, monkeypatch):
    from backend.app.ingestion import cli

    for name, value in (("YEGI_ACTION_FROM", marked), ("CLAUDECODE", shell)):
        monkeypatch.delenv(name, raising=False)
        if value:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: terminal))
    assert cli._who(argparse.Namespace(claude_code=flag)) == says


def test_the_skill_always_says_it_is_claude_code():
    import re

    text = (ROOT / ".claude" / "skills" / "run-ingestion" / "SKILL.md").read_text(encoding="utf-8")
    commands = re.findall(r"ingest (?:approve|reject-test) <run>[^`]*", text)
    assert len(commands) >= 6 and all("--claude-code" in c for c in commands), commands
