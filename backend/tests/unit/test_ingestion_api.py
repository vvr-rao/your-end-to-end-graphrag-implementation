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
    assert "guarded" in inspect.getsource(service)
    assert "token_ok" in inspect.getsource(auth.guarded)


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

    stored = u.validate((u.INGESTION,), CONFIG, {"ingestion.test_documents": 3, "models.preset": "openai"})
    config = u.effective_config(CONFIG, stored)
    assert config["ingestion"]["test_documents"] == 3 and "models" not in config
    assert CONFIG["ingestion"]["test_documents"] == 5  # the defaults are not changed
    shown = {s["key"]: s for s in u.describe((u.INGESTION,), CONFIG, stored)}
    assert {k: shown["ingestion.test_documents"][k] for k in ("default", "value", "changed")} == {
        "default": 5, "value": 3, "changed": True}
    assert u.validate((u.INGESTION,), CONFIG, {"ingestion.test_documents": None}) == {
        "ingestion.test_documents": None}  # back to the default
    # M7e: no concurrency setting exists; one saved before is never used.
    assert not any(k.startswith("concurrency.") for k in shown)
    with pytest.raises(ValueError, match="not a setting"):
        u.validate((u.INGESTION,), CONFIG, {"concurrency.summarization": 16})
    assert u.effective_config(CONFIG, {"concurrency.summarization": 16})["concurrency"] == CONFIG["concurrency"]
    assert u.preset_file("openai").name == "models.openai.example.yaml"
    assert u.preset_file("groq-openai").name == "models.groq.example.yaml"
    assert u._presets() == ("configured", "anthropic", "deepinfra", "groq-openai", "openai")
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


# --- M7b: test sets, review details, evaluation, document actions -------------

TESTSET = {"format": "yegi-testset-1", "name": "drugs", "corpus": "x", "questions": [
    {"id": "q1", "question": "What does zelorin cause?", "gold_documents": ["a.txt"], "answer_strings": ["headache"]},
    {"id": "q2", "question": "Who makes zelorin?"}]}


def _testset_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import json

    sets = tmp_path / "sets"
    (sets / "nested").mkdir(parents=True)
    (sets / "nested" / "drugs.json").write_text(json.dumps(TESTSET), encoding="utf-8")
    (sets / "other.json").write_text('{"not": "a test set"}', encoding="utf-8")
    (sets / ".hidden").mkdir()
    (sets / ".hidden" / "drugs.json").write_text(json.dumps(TESTSET), encoding="utf-8")
    monkeypatch.setenv("YEGI_TESTSETS_DIR", str(sets))
    return sets


def test_test_sets_are_listed_and_a_run_can_be_evaluated_with_one(client: TestClient, tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.evals.testset import FORMAT
    from backend.app.ingestion.api import RunOptions, _start_args

    TESTSET["format"] = FORMAT
    sets = _testset_folder(tmp_path, monkeypatch)
    listed = _get(client, "/testsets")
    assert [(t["path"], t["questions"], t["with_gold_documents"], t["with_answers"]) for t in listed["testsets"]] == [
        ("nested/drugs.json", 2, 1, 1)]  # other JSON files and hidden folders are not test sets
    args = _start_args(RunOptions(mode="guided", documents="reports", testset="nested/drugs.json"))
    assert args[args.index("--testset") + 1] == str((sets / "nested" / "drugs.json").resolve())
    for bad in ("../documents/reports/b.txt", "other.json.missing", "nested"):
        with pytest.raises(HTTPException):
            _start_args(RunOptions(mode="guided", documents="reports", testset=bad))


class FakeControl:
    """The control database, for routes that only read it."""

    def __init__(self, run: dict, charges: list[dict] | None = None, stages: list[dict] | None = None,
                 items: list[dict] | None = None, budget: dict | None = None, busy: str | None = None) -> None:
        self.run, self.charges, self._stages = run, charges or [], stages or []
        self.items, self._budget, self.busy = items or [], budget, busy

    async def one(self, sql: str, **kw):
        if "finished_at IS NULL" in sql:
            return {"id": self.busy} if self.busy else None
        return self.run if self.run and kw.get("r") == self.run["id"] else None

    async def all(self, sql: str, **kw):
        if "FROM items" in sql:
            return self.items
        if "FROM charges" in sql:
            return self.charges
        return []

    async def stages(self, run_id: str):
        return self._stages

    async def budget(self, run_id: str):
        return self._budget

    async def close(self) -> None:
        pass


def _fake(monkeypatch: pytest.MonkeyPatch, control: FakeControl) -> None:
    import backend.app.ingestion.api as api

    async def opened():
        return control

    monkeypatch.setattr(api.Control, "open", staticmethod(opened))


def test_the_test_review_shows_its_cost_and_the_rest_estimated_again(client: TestClient, tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    estimate = {"stages": {
        "test: extract-entities": {"expected": 1.0}, "extract-entities": {"expected": 10.0},
        "test: register-documents": {"expected": 0.5}, "register-documents": {"expected": 4.0},
        "generate-artifacts": {"expected": 3.0}, "copy-for-test": {"expected": 0.0}}, "unknown": []}
    run = {"id": "r1", "folder": str(tmp_path / "run"), "status": "awaiting user",
           "problem": {"kind": "review", "stage": "review-test"},
           "plan": {"estimate": estimate, "documents": str(tmp_path / "documents")},
           "state": {"test_documents": ["reports/a.pdf", "reports/b.txt"]}}
    _fake(monkeypatch, FakeControl(
        run, charges=[{"stage": "test: extract-entities", "usd": 2.0}, {"stage": "test: register-documents", "usd": 0.5},
                      {"stage": "copy-for-test", "usd": 0.0}],
        stages=[{"name": "copy-for-test", "status": "completed"}], budget={"spent": 2.5, "cap": 30.0}))
    d = _get(client, "/runs/r1/review")
    assert d["kind"] == "test" and d["documents"] == ["reports/a.pdf", "reports/b.txt"]
    assert (d["test_spent_usd"], d["test_estimate_usd"]) == (2.5, 1.5)
    # extract-entities cost twice its estimate in the test: the full step is estimated at twice too.
    assert (d["rest_estimate_usd"], d["rest_revised_usd"]) == (17.0, 27.0)
    assert d["scaled_steps"] == [{"step": "extract-entities", "factor": 2.0}]
    assert (d["spent_usd"], d["projected_total_usd"], d["limit_usd"]) == (2.5, 29.5, 30.0)


def test_the_subset_review_lists_the_documents_by_reason_with_the_saving(client: TestClient, tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import shutil

    from backend.app.core.config import REPO_ROOT

    run_folder = tmp_path / "run"
    run_folder.mkdir()
    shutil.copy(REPO_ROOT / "config" / "models.openai.example.yaml", run_folder / "models.yaml")
    docs = [{"relative_path": f"d{n}.txt", "doc_type": "label" if n < 3 else "paper", "selected": n in (0, 3, 5),
             "reasons": {0: ["cluster-representative"], 3: ["type-coverage:paper"], 5: ["outlier"]}.get(n, []),
             "distance_to_nearest_selected": 0.1} for n in range(6)]
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"n_documents": 6, "outlier_sigma": 2.0, "documents": docs,
                                     "clustering": {"verdict": "weak", "meaning": "groups overlap"}}), encoding="utf-8")
    items = [{"path": f"d{n}.txt", "kind": "txt", "status": "eligible", "tokens_low": 1000, "tokens_high": 1000}
             for n in range(6)]
    plan = {"mode": "guided", "ontology_mode": "expand-only", "corpus": "subset", "pdf_tables": False,
            "data_tables": 0, "test_run": False, "test_documents": 0, "testset": None, "classes_from_tables": False}
    run = {"id": "r1", "folder": str(run_folder), "problem": {"kind": "review", "stage": "review-subset"},
           "plan": plan, "state": {"selection": str(selection)}}
    _fake(monkeypatch, FakeControl(run, items=items))
    d = _get(client, "/runs/r1/review")
    assert d["kind"] == "subset" and d["documents"] == 6
    assert [c["path"] for c in d["chosen"]] == ["d0.txt", "d3.txt", "d5.txt"] and len(d["left_out"]) == 3
    assert d["by_reason"] == {"cluster-representative": 1, "type-coverage": 1, "outlier": 1}
    s = d["saving"]
    assert s["chosen_share_of_tokens"] == 0.5 and s["ontology_all_documents_usd"] > 0
    assert s["saves_usd"] == pytest.approx(s["ontology_all_documents_usd"] - s["ontology_chosen_usd"], abs=0.011)


def test_the_evaluation_of_a_run_is_shown_once_it_ran(client: TestClient, tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    run_folder = tmp_path / "run"
    run_folder.mkdir()
    run = {"id": "r1", "folder": str(run_folder), "plan": {"testset": str(tmp_path / "drugs.json")}}
    _fake(monkeypatch, FakeControl(run))
    r = client.get("/runs/r1/evaluation", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 404 and "not been evaluated yet" in r.json()["detail"]
    (run_folder / "evaluation-questions.json").write_text(json.dumps({
        "summary": {"questions": 1, "k": 10, "retrieval": {"recall@10": 1.0}, "answers": {"answer_in_reply": 1.0},
                    "cost_usd": 0.02},
        "questions": [{"id": "q1", "question": "What does zelorin cause?", "answer": "Headache [1].",
                       "retrieval": {"recall@10": 1.0, "gold_missed": []}, "answers": {"answer_in_reply": 1.0}}]}),
        encoding="utf-8")
    d = _get(client, "/runs/r1/evaluation")
    assert d["testset"] == "drugs.json" and d["summary"]["retrieval"]["recall@10"] == 1.0
    assert d["questions"] == [{"id": "q1", "question": "What does zelorin cause?", "answer": "Headache [1].",
                               "recall": 1.0, "gold_missed": [], "answer_in_reply": 1.0, "answer_found": None,
                               "cost_usd": None, "seconds": None}]
    run["plan"] = {}
    assert client.get("/runs/r1/evaluation", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 404


def test_the_evaluation_step_saves_its_report_with_answers() -> None:
    from backend.app.ingestion.stages import COMMANDS, EVALUATION_REPORT, Context

    c = Context(plan={"testset": "/sets/drugs.json", "tables": None}, state={}, output=Path("/out"),
                folder=Path("/runs/r1"))
    command = COMMANDS["eval-questions"].command(c)
    assert command[:3] == ["eval-questions", "/sets/drugs.json", "--answer"]
    assert command[command.index("--out") + 1] == str(Path("/runs/r1") / EVALUATION_REPORT)


def test_restore_and_the_deletion_preview_wait_for_an_unfinished_run(client: TestClient,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.services import db_document_lifecycle as life

    async def impact(iri: str, *, hard: bool = False):
        return {"iri": iri, "mode": "HARD" if hard else "SOFT", "effects": ["x"]}

    async def restore(iri: str):
        raise ValueError("Report was replaced by a newer version that is in use; it cannot be restored as well.")

    async def nothing():
        return None

    monkeypatch.setattr(life, "deletion_impact", impact)
    monkeypatch.setattr(life, "restore_document", restore)
    monkeypatch.setattr("backend.app.db.engine.dispose_engine", nothing)
    auth = {"Authorization": f"Bearer {TOKEN}"}
    from urllib.parse import quote

    iri = "https://veerla-ramrao.ai/doc#abc/def"
    path = quote(iri, safe="")  # as the UI sends it (encodeURIComponent)
    _fake(monkeypatch, FakeControl({}, busy="r9"))
    seen = client.get(f"/documents/{path}/impact", params={"hard": "true"}, headers=auth)
    assert seen.status_code == 200 and seen.json()["iri"] == iri and seen.json()["mode"] == "HARD"  # reads only
    busy = client.post(f"/documents/{path}/restore", headers=auth)
    assert busy.status_code == 409 and "r9 is unfinished" in busy.json()["detail"]
    _fake(monkeypatch, FakeControl({}))
    refused = client.post(f"/documents/{path}/restore", headers=auth)
    assert refused.status_code == 409 and "replaced by a newer version" in refused.json()["detail"]


# --- files uploaded in the browser ---------------------------------------------------

AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def uploads(client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    import backend.app.ingestion.api as api

    root = tmp_path / "uploads"
    monkeypatch.setenv("YEGI_UPLOADS_DIR", str(root))
    monkeypatch.setattr(api, "upload_limits", lambda: (1000, 0))

    async def nobody(folder: Path) -> list[str]:
        return []

    monkeypatch.setattr(api, "_runs_reading", nobody)
    return root


def _disk(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    """A fixed free disk: the real one changes while a test runs (CI runners)."""
    import shutil
    from collections import namedtuple

    import backend.app.ingestion.api as api

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(api.shutil, "disk_usage", lambda _path: usage(2 * free, free, free))
    assert shutil.disk_usage is api.shutil.disk_usage


def test_an_upload_is_streamed_to_its_folder_and_never_replaces_a_file(client: TestClient, uploads: Path) -> None:
    r = client.put("/uploads/batch 1/report.pdf", content=b"%PDF-1.4 hello", headers=AUTH)
    assert r.status_code == 200 and r.json()["size"] == 14
    assert (uploads / "batch 1" / "report.pdf").read_bytes() == b"%PDF-1.4 hello"
    again = client.put("/uploads/batch 1/report.pdf", content=b"other", headers=AUTH)
    assert again.status_code == 409 and (uploads / "batch 1" / "report.pdf").read_bytes() == b"%PDF-1.4 hello"
    listed = client.get("/uploads", headers=AUTH).json()
    assert listed["folders"] == [{"name": "batch 1", "files": [{"name": "report.pdf", "size": 14}], "size": 14}]
    assert [p.name for p in (uploads / "batch 1").iterdir()] == ["report.pdf"]  # no part file left
    folder = client.get("/folders", params={"root": "uploads", "path": "batch 1"}, headers=AUTH).json()
    assert folder["files"]["pdf"] == 1
    assert client.delete("/uploads/batch 1/report.pdf", headers=AUTH).status_code == 200
    assert client.delete("/uploads/batch 1", headers=AUTH).status_code == 200 and not (uploads / "batch 1").exists()


@pytest.mark.parametrize("path", ["/uploads/a/..%2F..%2Fescape.pdf", "/uploads/..%2Fx/a.pdf", "/uploads/a/.hidden.pdf",
                                  "/uploads/a/run.exe", "/uploads/a/b%5Cc.pdf", "/uploads/a/c%3A.pdf"])
def test_names_that_could_leave_the_folder_or_hide_are_refused(client: TestClient, uploads: Path, path: str,
                                                              tmp_path: Path) -> None:
    r = client.put(path, content=b"x", headers=AUTH)
    assert r.status_code in (400, 404), r.text
    written = [p for p in tmp_path.rglob("*") if p.is_file() and p.suffix in (".pdf", ".exe")
               and p != tmp_path / "documents" / "reports" / "a.pdf"]
    assert written == []


def test_a_file_too_large_is_refused_and_nothing_is_kept(client: TestClient, uploads: Path) -> None:
    def chunks():
        for _ in range(3):
            yield b"x" * 600

    r = client.put("/uploads/a/big.txt", content=chunks(), headers=AUTH)  # streamed, no length given
    assert r.status_code == 413 and "upload_max_mb" in r.json()["detail"]
    assert list((uploads / "a").iterdir()) == []
    declared = client.put("/uploads/a/big.txt", content=b"x" * 1500, headers=AUTH)
    assert declared.status_code == 413


def test_the_disk_reserve_lowers_the_limit(client: TestClient, uploads: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import backend.app.ingestion.api as api

    _disk(monkeypatch, free=10**9)
    monkeypatch.setattr(api, "upload_limits", lambda: (10**12, 10**9 - 100))
    r = client.put("/uploads/a/b.txt", content=b"x" * 500, headers=AUTH)
    assert r.status_code == 413 and "min_free_disk_mb" in r.json()["detail"]


def test_a_folder_a_run_reads_cannot_change(client: TestClient, uploads: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import backend.app.ingestion.api as api

    (uploads / "a").mkdir(parents=True)
    (uploads / "a" / "x.txt").write_text("x", encoding="utf-8")

    async def busy(folder: Path) -> list[str]:
        return ["r1"]

    monkeypatch.setattr(api, "_runs_reading", busy)
    assert client.put("/uploads/a/y.txt", content=b"y", headers=AUTH).status_code == 409
    assert client.delete("/uploads/a/x.txt", headers=AUTH).status_code == 409
    assert client.delete("/uploads/a", headers=AUTH).status_code == 409 and (uploads / "a" / "x.txt").exists()


def test_a_run_can_start_on_uploaded_files(client: TestClient, uploads: Path) -> None:
    import backend.app.ingestion.api as api

    (uploads / "a").mkdir(parents=True)
    args = api._start_args(api.RunOptions(mode="choose-for-me", documents="a", documents_root="uploads",
                                          max_cost_usd=1))
    assert args[args.index("--documents") + 1] == str((uploads / "a").resolve())


def test_finishing_an_upload_never_replaces_a_file_of_that_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import errno
    import os

    import backend.app.ingestion.api as api

    for links in (True, False):  # with hard links, and where there are none (copy to an O_EXCL name)
        if not links:
            def no_link(*_a: object) -> None:
                raise OSError(errno.EPERM, "no links here")

            monkeypatch.setattr(os, "link", no_link)
        folder = tmp_path / f"links-{links}"
        folder.mkdir()
        part, target = folder / ".ab.part", folder / "a.txt"
        part.write_bytes(b"second")
        target.write_bytes(b"first")  # finished by another upload a moment earlier
        with pytest.raises(FileExistsError):
            api.place_new(part, target)
        assert target.read_bytes() == b"first"
        target.unlink()
        api.place_new(part, target)
        assert target.read_bytes() == b"second" and not part.exists()


def test_leftover_parts_are_removed_when_the_service_starts(client: TestClient, uploads: Path) -> None:
    import backend.app.ingestion.api as api

    (uploads / "a").mkdir(parents=True)
    (uploads / "a" / ".1234abcd.part").write_bytes(b"cut off")
    (uploads / "a" / "kept.pdf").write_bytes(b"%PDF")
    assert api.clean_upload_parts() == 1
    assert [p.name for p in (uploads / "a").iterdir()] == ["kept.pdf"]


def test_uploads_in_progress_keep_the_disk_they_will_need(client: TestClient, uploads: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    import backend.app.ingestion.api as api

    _disk(monkeypatch, free=10**9)
    monkeypatch.setattr(api, "upload_limits", lambda: (10**12, 10**9 - 1000))  # 1000 bytes usable
    api._INCOMING["other"] = 800  # an upload in progress that still has 800 bytes to come
    try:
        r = client.put("/uploads/a/b.txt", content=b"x" * 500, headers=AUTH)
        assert r.status_code == 413 and "uploads in progress" in r.json()["detail"]
        assert client.put("/uploads/a/c.txt", content=b"x" * 150, headers=AUTH).status_code == 200
    finally:
        api._INCOMING.pop("other", None)
    assert api._INCOMING == {}  # a finished or refused upload claims nothing
    assert client.put("/uploads/a/b.txt", content=b"x" * 500, headers=AUTH).status_code == 200
