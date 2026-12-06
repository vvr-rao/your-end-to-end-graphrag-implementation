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
