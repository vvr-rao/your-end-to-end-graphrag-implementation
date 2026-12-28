"""The INGESTION service's routes on a real control database: settings stored
as differences and used by the next run only, the plan as JSON, the ontology
edits of a waiting review, and CHAT's own settings. No paid calls: the fake
provider answers. Needs ONTOLOGY_BUILD_TEST_DSN."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

import pytest
import yaml
from fastapi.testclient import TestClient

from backend.tests.baseline.conftest import DSN

import backend.app.main  # noqa: F401 (imported before the runs replace subprocess.Popen, which mcp subclasses)
from backend.tests.baseline.test_ingest_run import Short, short  # noqa: F401 (fixture)

pytestmark = pytest.mark.skipif(not urlparse(DSN).path.endswith("_test"),
                                reason="set ONTOLOGY_BUILD_TEST_DSN to a database named *_test")
TOKEN = "api-test-token-long-enough-for-the-check"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def api(short: Short, monkeypatch: pytest.MonkeyPatch) -> TestClient:  # noqa: F811
    monkeypatch.setenv("BEARER_TOKEN", TOKEN)
    monkeypatch.setenv("YEGI_DOCUMENTS_DIR", str(short.tmp))
    monkeypatch.setattr("backend.app.ingestion.api._output_dir", lambda: (short.tmp / "out").resolve())
    short.fresh()
    import importlib

    import backend.app.ingestion.service as service

    importlib.reload(service)
    return TestClient(service.app)


def _preset(api: TestClient) -> None:
    """The first visit's choice: plan and start refuse until a preset is chosen.
    "configured" keeps the fake provider's models file."""
    assert api.put("/settings", headers=AUTH, json={"values": {"models.preset": "configured"}}).status_code == 200


def test_settings_are_stored_as_differences_and_reach_only_the_next_run(short: Short, api: TestClient) -> None:  # noqa: F811
    shown = {s["key"]: s for s in api.get("/settings", headers=AUTH).json()["settings"]}
    assert shown["ingestion.test_documents"]["default"] == 2 and not shown["ingestion.test_documents"]["changed"]
    r = api.put("/settings", headers=AUTH, json={"values": {"ingestion.test_documents": 3, "models.preset": "openai"}})
    assert r.status_code == 200, r.text
    assert short.control("SELECT key, value FROM settings ORDER BY key") == [
        {"key": "ingestion.test_documents", "value": 3}, {"key": "models.preset", "value": "openai"}]
    # A key, and a concurrency number (none is a setting since M7e: the run sizes them), are refused.
    for key in ("OPENAI_API_KEY", "concurrency.evaluation"):
        bad = api.put("/settings", headers=AUTH, json={"values": {key: 4}})
        assert bad.status_code == 422 and "not a setting" in bad.json()["detail"], key
    bad = api.put("/settings", headers=AUTH, json={"values": {"ingestion.test_documents": 0}})
    assert bad.status_code == 422 and "from 1 to 100" in bad.json()["detail"]
    assert len(short.control("SELECT key FROM settings")) == 2  # nothing of a refused change is stored

    from backend.app.ingestion import api as routes

    env = routes.asyncio.run(routes._launch_files("t1"))
    config = yaml.safe_load(Path(env["APP_CONFIG_PATH"]).read_text(encoding="utf-8"))
    assert config["ingestion"]["test_documents"] == 3
    assert Path(env["MODELS_CONFIG_PATH"]).read_text(encoding="utf-8") == (
        Path(routes.REPO_ROOT) / "config" / "models.openai.example.yaml").read_text(encoding="utf-8")
    api.put("/settings", headers=AUTH, json={"values": {"ingestion.test_documents": None}})
    assert short.control("SELECT key FROM settings") == [{"key": "models.preset"}]  # restored to the default


def test_the_plan_lists_guided_questions_and_stores_nothing(short: Short, api: TestClient,  # noqa: F811
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"mode": "guided", "documents": "documents", "ontology": "folder", "ontology_folder": short.merged.name}
    assert api.post("/plan", headers=AUTH, json=body).status_code == 409  # no preset chosen yet
    _preset(api)
    assert api.post("/plan", headers=AUTH, json=body).status_code == 400  # not one of this installation's folders
    monkeypatch.setattr("backend.app.ingestion.api._output_dir", lambda: short.merged.parent.resolve())
    asked = api.post("/plan", headers=AUTH, json=body).json()
    assert {q["flag"] for q in asked["questions"]} >= {"--ontology-mode"}, asked
    assert all(q["options"] for q in asked["questions"])
    planned = api.post("/plan", headers=AUTH, json=body | {"ontology_mode": "expand-only", "corpus": "full", "where": "local"}).json()
    assert "questions" not in planned, planned
    assert planned["plan"]["files_count"] == 3 and "review-expanded-ontology" in planned["stages"]
    assert planned["plan"]["ontology_mode"] == "expand-only"
    assert short.control("SELECT id FROM runs") == []  # nothing stored


def test_ontology_edits_need_a_waiting_review_and_make_a_new_folder(short: Short, api: TestClient,  # noqa: F811
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    assert short.begin(["review-expanded-ontology"], guided=True) == 3
    run = short.run()
    listed = api.get(f"/runs/{run['id']}/ontology", headers=AUTH, params={"new_only": "false"}).json()
    assert listed["total"] > 3
    by_label = {c["label"]: c for c in listed["classes"]}
    child = next(c for c in listed["classes"] if c["parents"])
    other = next(c for c in listed["classes"] if c["iri"] not in (child["iri"], *[p["iri"] for p in child["parents"]])
                 and not c["parents"])
    edits = [{"op": "rename", "iri": child["iri"], "label": "Renamed by the test"},
             {"op": "move", "iri": child["iri"], "parent": other["iri"]}]
    bad = api.post(f"/runs/{run['id']}/ontology/edits", headers=AUTH,
                   json={"edits": [*edits, {"op": "move", "iri": "https://nowhere#x", "parent": other["iri"]}]})
    assert bad.status_code == 422 and bad.json()["detail"].startswith("Nothing was changed")
    assert short.run()["state"]["ontology"] == run["state"]["ontology"]
    made = api.post(f"/runs/{run['id']}/ontology/edits", headers=AUTH, json={"edits": edits}).json()
    folder = Path(short.run()["state"]["ontology"])
    assert folder.name == made["folder"] and folder != Path(run["state"]["ontology"])
    data = json.loads((folder / "merged.json").read_text(encoding="utf-8"))
    rec = data["classes_dict"][child["iri"]]
    assert rec["labels"] == ["Renamed by the test"]
    assert [p["iri"] for p in rec["superclasses"] if p["iri"] != "http://www.w3.org/2002/07/owl#Thing"] == [other["iri"]]
    assert by_label  # the original is unchanged
    assert child["iri"] in json.loads((Path(run["state"]["ontology"]) / "merged.json").read_text(encoding="utf-8"))[
        "classes_dict"]
    owl = api.get(f"/runs/{run['id']}/ontology/merged.owl", headers=AUTH)
    assert owl.status_code == 200 and b"Renamed by the test" in owl.content

    # The file edited in Protégé: streamed, compared for real, and a file that
    # cannot be read leaves the ontology as it was.
    edited = owl.content.replace(b"Renamed by the test", b"Renamed in Protege")
    up = api.put(f"/runs/{run['id']}/ontology/merged.owl", headers=AUTH, content=edited)
    assert up.status_code == 200, up.text
    assert any("Renamed in Protege" in line for line in up.json()["changes"])
    bad = api.put(f"/runs/{run['id']}/ontology/merged.owl", headers=AUTH, content=b"<rdf:RDF")
    assert bad.status_code == 422 and (folder / "merged.owl").read_bytes() == edited
    assert not list(Path(run["folder"]).glob("*.part")) and not list(folder.glob("*.before-upload"))
    again = api.put(f"/runs/{run['id']}/ontology/merged.owl", headers=AUTH, content=owl.content)
    assert again.status_code == 200 and again.json()["changes"] == []  # as exported: nothing to apply

    assert short.ingest("approve") == 0  # the run goes on with the edited folder
    assert api.post(f"/runs/{run['id']}/ontology/edits", headers=AUTH, json={"edits": edits}).status_code == 409


def test_run_detail_and_list(short: Short, api: TestClient) -> None:  # noqa: F811
    assert short.begin(["review-expanded-ontology"], guided=True) == 3
    run_id = short.run()["id"]
    assert api.get("/runs", headers=AUTH).json()[0]["id"] == run_id
    detail = api.get(f"/runs/{run_id}", headers=AUTH).json()
    assert detail["status"] == "awaiting user" and detail["problem"]["stage"] == "review-expanded-ontology"
    assert [s["name"] for s in detail["stages"]] == ["review-expanded-ontology"]
    assert "files" not in detail["plan"] and detail["budget"]["cap"] is None
    assert api.get("/runs/nosuchrun", headers=AUTH).status_code == 404


def test_chat_settings_live_next_to_the_conversations(short: Short, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setenv("BEARER_TOKEN", TOKEN)
    short.fresh()
    from backend.app.main import app

    with TestClient(app) as chat:
        assert chat.put("/settings", headers=AUTH, json={"values": {"concurrency.evaluation": 2}}).status_code == 422
        r = chat.put("/settings", headers=AUTH, json={"values": {"profile.name": "Tester", "chat.hops": 3}})
        assert r.status_code == 200, r.text
        assert r.json()["note"] == "Anyone with the shared token can change these settings."
        shown = {s["key"]: s["value"] for s in chat.get("/settings", headers=AUTH).json()["settings"]}
        assert shown["profile.name"] == "Tester" and shown["chat.hops"] == 3 and shown["chat.mode"] is None
        chat.put("/settings", headers=AUTH, json={"values": {"chat.hops": None}})
        assert {s["key"]: s["value"] for s in chat.get("/settings", headers=AUTH).json()["settings"]}["chat.hops"] is None


def test_a_run_started_here_runs_on_its_own(short: Short, api: TestClient,  # noqa: F811
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """Started as its own program: the request returns at once with the run's id, and
    the run goes on without this service (closing the browser changes nothing)."""
    import time

    monkeypatch.setattr("backend.app.ingestion.api._output_dir", lambda: short.merged.parent.resolve())
    body = {"mode": "guided", "documents": "documents", "ontology": "folder", "ontology_folder": short.merged.name,
            "ontology_mode": "expand-only", "corpus": "full", "where": "local", "max_cost_usd": 1}
    _preset(api)
    r = api.post("/runs", headers=AUTH, json=body)
    assert r.status_code == 202, r.text
    run_id = r.json()["run"]
    seen = set()
    for _ in range(240):
        status = api.get(f"/runs/{run_id}", headers=AUTH).json()
        seen.add(status["status"])
        if status["status"] not in ("starting", "pending", "running"):
            break
        time.sleep(0.5)
    assert status["status"] == "awaiting user", status
    assert status["problem"]["stage"] == "review-expanded-ontology"  # GUIDED: the review waits for you
    assert short.run()["id"] == run_id


def test_plan_start_and_check_again_refuse_on_a_refused_key(short: Short, api: TestClient,  # noqa: F811
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Plan and Start refuse with every key's reason until the key works; Check again
    names a key refused twice unchanged as the container's old value."""
    monkeypatch.setattr("backend.app.ingestion.api._output_dir", lambda: short.merged.parent.resolve())
    body = {"mode": "guided", "documents": "documents", "ontology": "folder", "ontology_folder": short.merged.name,
            "ontology_mode": "expand-only", "corpus": "full", "where": "local"}
    _preset(api)
    short.fake.refuse_key = True
    refused = api.post("/plan", headers=AUTH, json=body)
    assert refused.status_code == 409, refused.text
    detail = refused.json()["detail"]
    assert "refused" in detail and "docker compose up -d" in detail and "Check again" in detail
    started = api.post("/runs", headers=AUTH, json=body | {"max_cost_usd": 1})
    assert started.status_code == 409 and short.control("SELECT id FROM runs") == []
    again = api.post("/keys/check", headers=AUTH).json()
    openai = next(c for c in again["checks"] if c["provider"] == "openai")
    assert openai["status"] == "refused" and "container still has the old value" in openai["message"]
    assert "sk-" not in json.dumps(again)
    short.fake.refuse_key = False
    assert next(c for c in api.post("/keys/check", headers=AUTH).json()["checks"]
                if c["provider"] == "openai")["status"] == "ok"
    assert api.post("/plan", headers=AUTH, json=body).status_code == 200


def test_presets_carry_the_measured_example_and_the_recommended_one(short: Short, api: TestClient) -> None:  # noqa: F811
    answer = api.get("/presets", headers=AUTH).json()
    assert answer["recommended"] == "openai" and "2-document example" in answer["measured_on"]
    by = {p["name"]: p for p in answer["presets"]}
    assert by["openai"]["recommended"] and by["openai"]["measured"]["test"] == "3 of 3"
    assert {"anthropic", "deepinfra", "groq-openai"} <= {n for n, p in by.items() if p.get("measured")}


def test_the_test_set_list_says_which_json_files_were_skipped(short: Short, api: TestClient,  # noqa: F811
                                                              tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "notes.json").write_text('{"hello": 1}', encoding="utf-8")
    (tmp_path / "empty.json").write_text('{"name": "e", "questions": []}', encoding="utf-8")
    (tmp_path / "a" / "b" / "c" / "d").mkdir(parents=True)
    (tmp_path / "a" / "b" / "c" / "d" / "deep.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("backend.app.ingestion.api.roots", lambda: {"testsets": tmp_path.resolve()})
    answer = api.get("/testsets", headers=AUTH).json()
    reasons = {s["path"]: s["reason"] for s in answer["skipped"]}
    assert reasons["notes.json"].startswith("not a test set")
    assert "no questions" in reasons["empty.json"]
    assert reasons["a/b/c/d/deep.json"] == "more than 3 folders deep"
    assert answer["testsets"] == []
