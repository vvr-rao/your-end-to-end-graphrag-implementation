"""render-init moves an existing service to another branch only when --branch
is passed; otherwise it only reports the mismatch."""
from __future__ import annotations

import asyncio

from backend.app.cli import main as cli


class FakeClient:
    def __init__(self) -> None:
        self.patches: list[tuple[str, dict]] = []

    async def update_service(self, service_id, patch):
        self.patches.append((service_id, patch))
        return {}


def _run(svc, branch, explicit):
    client = FakeClient()
    asyncio.run(cli._render_sync_branch(client, svc, branch, explicit))
    return client.patches


def test_explicit_branch_moves_the_service(capsys):
    svc = {"id": "srv-1", "name": "backend", "branch": "feat/x"}
    assert _run(svc, "main", True) == [("srv-1", {"branch": "main"})]
    assert svc["branch"] == "main"
    assert "feat/x -> main" in capsys.readouterr().out


def test_without_the_flag_only_a_note(capsys):
    svc = {"id": "srv-1", "name": "frontend", "branch": "main"}
    assert _run(svc, "feat/x", False) == []
    assert "Pass --branch feat/x" in capsys.readouterr().out


def test_same_branch_does_nothing(capsys):
    assert _run({"id": "srv-1", "name": "backend", "branch": "main"}, "main", True) == []
    assert capsys.readouterr().out == ""


class EnvClient:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    async def set_env_var(self, service_id, key, value):
        self.calls.append(("set", key, value))

    async def delete_env_var(self, service_id, key):
        self.calls.append(("delete", key))

    async def update_env_vars(self, service_id, env_vars):  # the bulk PUT: never used on a live service
        raise AssertionError("render-init must not replace the whole env-var set")


def test_render_init_sets_only_its_own_variables_and_the_server_database():
    """DATABASE_URL on Render is YEGI_SERVER_DATABASE_URL (the database a publish
    writes to), never .env's own DATABASE_URL (this computer's in the containers)."""
    env_file = {"DATABASE_URL": "postgresql://local", "YEGI_SERVER_DATABASE_URL": "postgresql://server",
                "BEARER_TOKEN": "a-test-token-long-enough-for-the-check-0123", "OPENAI_API_KEY": "o", "RENDER_API_KEY": "r"}
    env = cli._render_backend_env(env_file, "openai", "https://f")
    client = EnvClient()
    changed = asyncio.run(cli._render_apply_env(client, "srv-1", env))
    sets = {c[1]: c[2] for c in client.calls if c[0] == "set"}
    assert sets["DATABASE_URL"] == "postgresql://server"
    assert set(sets) == {"DATABASE_URL", "BEARER_TOKEN", "FRONTEND_ORIGIN", "LOG_LEVEL", "ENV", "OPENAI_API_KEY"}
    assert ("delete", "MODELS_CONFIG_PATH") in client.calls  # the OpenAI preset has no preset file
    assert "RENDER_API_KEY" not in sets and all("postgresql" not in k for k in changed)


def test_render_init_needs_the_server_database(monkeypatch, capsys, tmp_path):
    env = tmp_path / ".env"
    env.write_text("DATABASE_URL=postgresql://local\nBEARER_TOKEN=a-test-token-long-enough-for-the-check-0123\nOPENAI_API_KEY=o\n", encoding="utf-8")
    monkeypatch.setenv("YEGI_ENV_FILE", str(env))
    args = type("A", (), {"llm_mode": "openai", "repo": "r", "branch": "main", "no_deploy": True})()
    assert cli._cmd_render_init(args) == 1
    out = capsys.readouterr().out
    assert "YEGI_SERVER_DATABASE_URL" in out and "Session pooler" in out
