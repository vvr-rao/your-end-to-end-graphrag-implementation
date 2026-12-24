"""The INGESTION service's routes without a database: the token, CORS, the
folders the UI may choose, what a start asks for, and the settings rules."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

TOKEN = "right-token"
UI = "http://localhost:8080"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.setenv("BEARER_TOKEN", TOKEN)
    monkeypatch.setenv("FRONTEND_ORIGIN", "http://localhost:5173")
    monkeypatch.setenv("YEGI_UI_ORIGINS", UI)
    monkeypatch.setenv("YEGI_DOCUMENTS_DIR", str(tmp_path / "documents"))
    monkeypatch.setenv("YEGI_TABLES_DIR", str(tmp_path / "tables"))
    (tmp_path / "documents" / "reports" / "2025").mkdir(parents=True)
    (tmp_path / "documents" / "reports" / "a.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "documents" / "reports" / "b.txt").write_text("x", encoding="utf-8")
    (tmp_path / "documents" / "reports" / ".hidden").write_text("x", encoding="utf-8")
    (tmp_path / "tables").mkdir()
    (tmp_path / "tables" / "prices.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "outside").mkdir()
    from backend.app.core.config import get_settings

    get_settings.cache_clear()
    import importlib

    import backend.app.ingestion.service as service

    importlib.reload(service)
    yield TestClient(service.app)
    get_settings.cache_clear()


def test_health_needs_no_token(client: TestClient) -> None:
    assert client.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize("header", [None, "Bearer wrong-token", "Bearer right-token-and-more", "Basic right-token"])
def test_a_wrong_token_is_refused_with_cors_headers(client: TestClient, header: str | None) -> None:
    headers = {"Origin": UI, **({"Authorization": header} if header else {})}
    r = client.get("/folders", headers=headers)
    assert r.status_code == 401
    assert r.headers["access-control-allow-origin"] == UI  # the UI can say "wrong token"


def test_preflight_needs_no_token(client: TestClient) -> None:
    r = client.options("/runs", headers={"Origin": UI, "Access-Control-Request-Method": "POST",
                                         "Access-Control-Request-Headers": "authorization,content-type"})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == UI


def test_the_token_check_takes_constant_time() -> None:
    import inspect

    from backend.app.api.middleware import auth
    from backend.app.ingestion import service

    assert "compare_digest" in inspect.getsource(auth.token_ok)
    assert "token_ok" in inspect.getsource(service)


def _get(client: TestClient, url: str, **params: str) -> dict:
    r = client.get(url, params=params, headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200, r.text
    return r.json()


def test_folders_are_listed_inside_their_root_only(client: TestClient, tmp_path: Path) -> None:
    top = _get(client, "/folders", root="documents")
    assert [f["name"] for f in top["folders"]] == ["reports"]
    reports = _get(client, "/folders", root="documents", path="reports")
    assert reports["files"] == {"pdf": 1, "txt": 1, "tables": 0, "other": 0}  # hidden files are not counted
    assert [f["name"] for f in reports["folders"]] == ["2025"]
    assert _get(client, "/folders", root="tables")["files"]["tables"] == 1
    for path in ("..", "../outside", "reports/../../outside", str(tmp_path / "outside")):
        r = client.get("/folders", params={"root": "documents", "path": path},
                       headers={"Authorization": f"Bearer {TOKEN}"})
        assert r.status_code == 400, path


def test_a_link_out_of_the_root_is_shown_as_outside(client: TestClient, tmp_path: Path) -> None:
    link = tmp_path / "documents" / "elsewhere"
    try:
        link.symlink_to(tmp_path / "outside", target_is_directory=True)
    except OSError:
        pytest.skip("links cannot be made here")
    found = {f["name"]: f["outside"] for f in _get(client, "/folders", root="documents")["folders"]}
    assert found == {"elsewhere": True, "reports": False}
    r = client.get("/folders", params={"root": "documents", "path": "elsewhere"},
                   headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 400


def test_the_tables_root_defaults_to_the_documents_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from backend.app.ingestion import api

    monkeypatch.setenv("YEGI_DOCUMENTS_DIR", str(tmp_path))
    monkeypatch.delenv("YEGI_TABLES_DIR", raising=False)
    assert api.roots()["tables"] == api.roots()["documents"] == tmp_path.resolve()


def test_a_start_names_its_folders_and_choices(client: TestClient, tmp_path: Path) -> None:
    from backend.app.ingestion.api import RunOptions, _start_args

    args = _start_args(RunOptions(mode="guided", documents="reports", tables="", ontology="core",
                                  ontology_mode="expand-only", corpus="full", pdf_tables=False))
    assert args[args.index("--documents") + 1] == str((tmp_path / "documents" / "reports").resolve())
    assert args[args.index("--structured-data") + 1] == str((tmp_path / "tables").resolve())
    assert {"--core-only", "--no-tables"} <= set(args) and "--choose-for-me" not in args
    assert args[args.index("--ontology-mode") + 1] == "expand-only"
    alone = _start_args(RunOptions(mode="choose-for-me", documents="reports"))
    assert "--choose-for-me" in alone and "--structured-data" not in alone
    with pytest.raises(HTTPException):
        _start_args(RunOptions(mode="guided"))  # neither folder
    with pytest.raises(HTTPException):
        _start_args(RunOptions(mode="guided", documents="../outside"))
    with pytest.raises(HTTPException):
        _start_args(RunOptions(mode="guided", documents="reports", ontology="folder", ontology_folder="../../etc"))


@pytest.mark.parametrize("body, said", [
    ({"mode": "guided", "documents": "reports"}, "Give the most this run may cost."),
    ({"mode": "choose-for-me", "documents": "reports"}, "Give the most this run may cost."),
    ({"mode": "choose-for-me", "documents": "reports", "no_cost_limit": True}, "CHOOSE FOR ME needs a spending limit."),
])
def test_every_start_asks_for_its_spending_limit(client: TestClient, body: dict, said: str) -> None:
    r = client.post("/runs", json=body, headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 400 and r.json()["detail"] == said


def test_actions_are_a_fixed_list(client: TestClient) -> None:
    r = client.post("/runs/abc123/delete-everything", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 404


def test_no_key_is_in_what_the_service_answers(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "sk-test-NEVER-SHOWN-1234567890"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    from backend.app.core.config import get_settings

    get_settings.cache_clear()
    for url, params in (("/info", {}), ("/folders", {"root": "documents"})):
        r = client.get(url, params=params, headers={"Authorization": f"Bearer {TOKEN}"})
        assert secret not in r.text
    assert "OPENAI_API_KEY" in _get(client, "/info")["keys_set"]


# --- settings -----------------------------------------------------------------

CONFIG = {"concurrency": {"summarization": 64, "evaluation": 4}, "ingestion": {"test_documents": 5},
          "choose_for_me": {"small_corpus_max_documents": 50}}


def test_only_listed_settings_can_be_changed() -> None:
    from backend.app.services import ui_settings as u

    chat = (u.PROFILE, u.CHAT)
    with pytest.raises(ValueError, match="not a setting"):
        u.validate(chat, CONFIG, {"concurrency.summarization": 8})  # CHAT refuses ingestion settings
    with pytest.raises(ValueError, match="not a setting"):
        u.validate((u.INGESTION,), CONFIG, {"OPENAI_API_KEY": "x"})
    with pytest.raises(ValueError, match="not a setting"):
        u.validate((u.INGESTION,), CONFIG, {"database.url": "postgresql://elsewhere"})
    assert u.validate(chat, CONFIG, {"profile.name": " Ana ", "chat.hops": 3}) == {"profile.name": "Ana", "chat.hops": 3}


@pytest.mark.parametrize("key, value", [
    ("profile.email", "not an address"), ("chat.hops", 9), ("chat.hops", 1.5), ("chat.mode", "anything"),
    ("chat.use_structured_data", "yes"), ("chat.max_cost_usd", 0)])
def test_settings_are_checked(key: str, value: object) -> None:
    from backend.app.services import ui_settings as u

    with pytest.raises(ValueError):
        u.validate((u.PROFILE, u.CHAT), CONFIG, {key: value})


def test_ingestion_settings_are_differences_from_config_and_restore_to_it() -> None:
    from backend.app.services import ui_settings as u

    stored = u.validate((u.INGESTION,), CONFIG, {"concurrency.summarization": 16, "ingestion.test_documents": 3,
                                                 "models.preset": "openai"})
    config = u.effective_config(CONFIG, stored)
    assert config["concurrency"] == {"summarization": 16, "evaluation": 4}
    assert config["ingestion"]["test_documents"] == 3 and "models" not in config
    assert CONFIG["concurrency"]["summarization"] == 64  # the defaults are not changed
    shown = {s["key"]: s for s in u.describe((u.INGESTION,), CONFIG, stored)}
    assert {k: shown["concurrency.summarization"][k] for k in ("default", "value", "changed")} == {
        "default": 64, "value": 16, "changed": True}
    assert shown["concurrency.evaluation"]["changed"] is False
    assert u.validate((u.INGESTION,), CONFIG, {"concurrency.summarization": None}) == {
        "concurrency.summarization": None}  # back to the default
    assert u.preset_file("openai").name == "models.openai.example.yaml"
    assert u.preset_file("configured") is None
    with pytest.raises(ValueError):
        u.preset_file("../../secrets")


def test_chat_settings_are_not_mcp_tools() -> None:
    from backend.app.main import mcp

    names = {t.name for t in mcp.tools}
    assert not names & {"settings_get", "settings_put", "auth_check"}
