"""The INGESTION image's entry point, and which web addresses may call CHAT."""
from __future__ import annotations

import pytest

from backend.app.core.config import Settings
from backend.app.ingestion import container, diagnose


def _settings(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    for key in ("FRONTEND_ORIGIN", "YEGI_UI_ORIGINS"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return Settings(_env_file=None, bearer_token="t", database_url="postgresql://u:p@h/d")


def test_frontend_origins_add_the_bundled_ui(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _settings(monkeypatch).frontend_origins == ["http://localhost:5173"]  # from source: Vite
    s = _settings(monkeypatch, FRONTEND_ORIGIN="http://localhost:5173",
                  YEGI_UI_ORIGINS="http://localhost:8080,http://127.0.0.1:8080/")
    assert s.frontend_origins == ["http://localhost:5173", "http://localhost:8080", "http://127.0.0.1:8080"]
    s = _settings(monkeypatch, FRONTEND_ORIGIN="", YEGI_UI_ORIGINS="http://localhost:8080")
    assert s.frontend_origins == ["http://localhost:8080"]
    s = _settings(monkeypatch, FRONTEND_ORIGIN="http://localhost:8080", YEGI_UI_ORIGINS="http://localhost:8080")
    assert s.frontend_origins == ["http://localhost:8080"]  # once


@pytest.mark.parametrize(("frontend", "ui", "port", "status", "says"), [
    ("http://localhost:5173", "http://localhost:8080", "8080", diagnose.OK, "compose adds"),
    ("http://localhost:8080", "", "8080", diagnose.OK, "http://localhost:8080"),
    ("http://localhost:5173", "", "8080", diagnose.WARN, "Failed to fetch"),
    ("http://localhost:5173", "http://localhost:8080", "9090", diagnose.WARN, "http://localhost:9090"),
])
def test_diagnose_warns_when_the_ui_cannot_call_chat(monkeypatch, frontend, ui, port, status, says) -> None:
    s = _settings(monkeypatch, FRONTEND_ORIGIN=frontend, YEGI_UI_ORIGINS=ui)
    monkeypatch.setattr(diagnose, "get_settings", lambda: s)
    monkeypatch.setenv("YEGI_UI_PORT", port)
    r = diagnose.Report()
    diagnose._origins(r)
    [(got, what, detail)] = r.rows
    assert (got, what) == (status, "UI may call CHAT") and says in detail


def test_diagnose_checks_origins_only_in_compose(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("YEGI_UI_PORT", raising=False)
    r = diagnose.Report()
    diagnose._origins(r)
    assert r.rows == []


def test_the_entry_point_runs_programs_and_otherwise_the_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(container.os, "execvp", lambda prog, args: ran.append((prog, list(args))))
    import backend.app.cli.main as cli

    monkeypatch.setattr(cli, "main", lambda args: ran.append(("cli", list(args))) or 0)
    container.main(["python", "scripts/modal_watchdog.py", "status"])
    container.main(["diagnose"])
    container.main(["graph-stats", "--json"])
    assert ran == [("python", ["python", "scripts/modal_watchdog.py", "status"]),
                   ("cli", ["diagnose"]), ("cli", ["graph-stats", "--json"])]
