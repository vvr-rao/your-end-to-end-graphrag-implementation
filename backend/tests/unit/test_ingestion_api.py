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


# --- the OWL file edited in Protégé -------------------------------------------------

OWL = b"""<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns:owl="http://www.w3.org/2002/07/owl#">
  <owl:Class rdf:about="https://example.org/onto#%s"/>
</rdf:RDF>
"""


@pytest.fixture
def review(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A run waiting at its ontology review, without a database: its ontology
    folder and its run folder, and a comparison that records what it saw."""
    import backend.app.ingestion.api as api
    from backend.app.services import ontology_edits

    ontology, run = tmp_path / "v1-expand-only", tmp_path / "runs" / "r1"
    ontology.mkdir()
    (ontology / "merged.owl").write_bytes(OWL % b"Before")

    async def reviewed(run_id: str, *, editing: bool):
        return {"id": run_id, "folder": str(run)}, ontology

    seen: dict = {}

    class Changes:
        unsupported: tuple = ()

        def lines(self) -> list[str]:
            return ["one change"]

    def compare(folder: Path):
        seen["owl"] = (folder / "merged.owl").read_bytes()
        if b"rdf:RDF" not in seen["owl"]:
            raise ontology_edits.OntologyEditError("merged.owl cannot be read")
        return Changes()

    monkeypatch.setattr(api, "_reviewed", reviewed)
    monkeypatch.setattr(ontology_edits, "find_edits", compare)
    monkeypatch.setattr(api, "free_memory", lambda: 1024 * 2**20)
    return {"client": client, "ontology": ontology, "run": run, "seen": seen, "api": api}


def _put(review: dict, body, **headers: str):
    return review["client"].put("/runs/r1/ontology/merged.owl", content=body,
                                headers={"Authorization": f"Bearer {TOKEN}", **headers})


def test_an_upload_is_streamed_to_the_run_folder_and_compared(review: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    from starlette.requests import Request

    async def whole(self):  # the whole body in memory: what a large file must never cost
        raise AssertionError("the upload was read into memory")

    monkeypatch.setattr(Request, "body", whole)
    written = []
    real_open = Path.open

    def opened(self: Path, mode: str = "r", *a, **k):
        if "w" in mode and self.suffix == ".part":
            written.append(self.parent)
        return real_open(self, mode, *a, **k)

    monkeypatch.setattr(Path, "open", opened)
    r = _put(review, OWL % b"After")
    assert r.status_code == 200, r.text
    assert r.json()["changes"] == ["one change"] and r.json()["size"] == len(OWL % b"After")
    assert written == [review["run"]]  # streamed to a file in the run's folder
    assert review["seen"]["owl"] == OWL % b"After"  # and compared from the file
    assert (review["ontology"] / "merged.owl").read_bytes() == OWL % b"After"
    assert not list(review["run"].glob("*.part")) and not list(review["ontology"].glob("*.before-upload"))


def test_an_upload_larger_than_memory_allows_is_refused_before_it_is_read(review: dict,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review["api"], "free_memory", lambda: 10 * 2**20)  # 10 MB free -> at most ~0.8 MB
    big = OWL % (b"x" * (2 * 2**20))
    r = _put(review, big)
    assert r.status_code == 413
    said = r.json()["detail"]
    assert "This file is 2 MB" in said and "at most 1 MB" in said and "10 MB of memory is free" in said
    assert "more memory" in said
    assert (review["ontology"] / "merged.owl").read_bytes() == OWL % b"Before"
    assert "owl" not in review["seen"]  # never compared


def test_an_upload_without_its_size_is_stopped_at_the_limit(review: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review["api"], "free_memory", lambda: 10 * 2**20)
    sent = []

    def pieces():
        for _ in range(64):  # 4 MB in all, in 64 KB pieces, with no Content-Length
            sent.append(1)
            yield b"x" * 65536

    r = _put(review, pieces())
    assert r.status_code == 413 and "larger than that" in r.json()["detail"]
    assert not list(review["run"].glob("*.part"))
    assert (review["ontology"] / "merged.owl").read_bytes() == OWL % b"Before"


def test_a_file_that_cannot_be_read_leaves_the_ontology_as_it_was(review: dict) -> None:
    r = _put(review, b"not an ontology")
    assert r.status_code == 422 and "cannot be read" in r.json()["detail"]
    assert (review["ontology"] / "merged.owl").read_bytes() == OWL % b"Before"
    assert not list(review["run"].glob("*.part")) and not list(review["ontology"].glob("*.before-upload"))


def test_the_upload_limit_follows_the_free_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import gzip

    import backend.app.ingestion.api as api
    from backend.app.ingestion import machine

    folder = tmp_path / "v1"
    folder.mkdir()
    with gzip.open(folder / "merged.exported.owl.gz", "wb") as fh:  # the reference copy: 20 MB unpacked
        fh.write(b"x" * (20 * 2**20))
    monkeypatch.setattr(api, "free_memory", lambda: 1024 * 2**20)
    limit, why = api.owl_upload_limit(folder)
    assert limit == int(1024 * 2**20 * 0.8 / 10) - 20 * 2**20 and "1.0 GB of memory is free" in why
    monkeypatch.setattr(api, "free_memory", lambda: 64 * 2**30)
    assert api.owl_upload_limit(folder)[0] == 500 * 2**20  # never above 500 MB
    monkeypatch.setattr(api, "free_memory", lambda: None)
    assert api.owl_upload_limit(folder) == (100 * 2**20, "the free memory cannot be read here")
    monkeypatch.setattr(api, "free_memory", lambda: 100 * 2**20)
    assert api.owl_upload_limit(folder)[0] == 0  # the reference copy alone fills it

    # The container's limit counts, not the host's memory.
    monkeypatch.undo()
    monkeypatch.setattr(machine, "host_memory", lambda *a: (8 * 2**30, 16 * 2**30))
    monkeypatch.setattr(machine, "container", lambda *a: machine.Container(
        memory_limit=2**30, memory_used=600 * 2**20, cpus=None, oom_kills=0, version="v2"))
    assert api.free_memory() == 2**30 - 600 * 2**20
