"""The `ingest` commands a Claude Code skill drives (backend/app/ingestion/cli_skill.py):
--detach, the saved settings, the Protégé round trip, refusals in plain words, and
the project's Claude Code permissions. No database, no network."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.app.ingestion import api, cli_skill
from backend.app.ingestion.control import IngestError

ROOT = Path(__file__).resolve().parents[3]


def _parse(*argv: str) -> argparse.Namespace:
    from backend.app.cli.main import build_parser

    args = build_parser().parse_args(list(argv))
    args.raw_argv = list(argv)
    return args


class _Process:
    def __init__(self, code=None):
        self.code = code

    def poll(self):
        return self.code


def _spawned(monkeypatch, tmp_path, code=None):
    seen = {}

    def spawn(command, log, env=None):
        seen["command"], seen["log"] = command, log
        return _Process(code)

    monkeypatch.setattr(api, "_spawn", spawn)
    monkeypatch.setattr(api, "_runs_dir", lambda: tmp_path)
    monkeypatch.setattr(cli_skill.time, "sleep", lambda s: None)
    return seen


def test_start_detach_runs_the_same_command_in_the_background(monkeypatch, tmp_path, capsys):
    seen = _spawned(monkeypatch, tmp_path)

    async def recorded(run_id):
        return True

    monkeypatch.setattr(cli_skill, "_recorded", recorded)
    args = _parse("ingest", "start", "--documents", "d", "--core-only", "--max-cost-usd", "2", "--detach")
    assert cli_skill.detach(args) == 0
    command = seen["command"]
    assert command[1:4] == ["-m", "backend.app.cli", "ingest"]
    assert "--detach" not in command and "--yes" not in command
    run_id = command[command.index("--run-id") + 1]
    assert command[3:-2] == ["ingest", "start", "--documents", "d", "--core-only", "--max-cost-usd", "2"]
    assert seen["log"] == tmp_path / "cli" / run_id / "start.log"
    out = capsys.readouterr().out
    assert f"Run {run_id}: start goes on in the background" in out and f"ingest status {run_id}" in out


def test_a_refusal_comes_back_at_once(monkeypatch, tmp_path, capsys):
    seen = _spawned(monkeypatch, tmp_path, code=1)
    monkeypatch.setattr(api, "_tail", lambda log, n=40: "The selected preset needs OPENAI_API_KEY in .env.")
    args = _parse("ingest", "approve", "r1", "--apply-edits", "--detach")
    assert cli_skill.detach(args) == 1
    assert seen["command"][3:] == ["ingest", "approve", "r1", "--apply-edits"]
    assert "OPENAI_API_KEY" in capsys.readouterr().out


def test_detach_without_a_run_id_takes_the_unfinished_one(monkeypatch, tmp_path):
    seen = _spawned(monkeypatch, tmp_path)

    async def unfinished():
        return "r9"

    monkeypatch.setattr(cli_skill, "_unfinished", unfinished)
    assert cli_skill.detach(_parse("ingest", "resume", "--max-cost-usd", "5", "--detach")) == 0
    assert seen["command"][3:] == ["ingest", "resume", "r9", "--max-cost-usd", "5"]


def test_detach_refuses_where_the_run_would_end_with_its_container(monkeypatch):
    monkeypatch.setattr(os, "getpid", lambda: 1)
    with pytest.raises(IngestError, match="docker compose exec ingestion ingest"):
        cli_skill.detach(_parse("ingest", "resume", "r1", "--detach"))


def test_detach_and_dry_run_are_one_or_the_other(monkeypatch):
    monkeypatch.setattr(os, "getpid", lambda: 4242)
    with pytest.raises(IngestError, match="Give one of them"):
        cli_skill.detach(_parse("ingest", "start", "--documents", "d", "--core-only", "--dry-run", "--detach"))


def test_main_keeps_the_command_line_for_detach(monkeypatch):
    from backend.app.cli import main as cli_main

    got = {}

    def fake_parser():
        p = argparse.ArgumentParser()
        p.set_defaults(func=lambda a: got.update(raw=a.raw_argv) or 0)
        p.add_argument("rest", nargs="*")
        return p

    monkeypatch.setattr(cli_main, "build_parser", fake_parser)
    cli_main.main(["ingest", "status"])
    assert got["raw"] == ["ingest", "status"]


def test_saved_settings_apply_to_a_run_started_here(monkeypatch, tmp_path):
    class Ctl:
        async def close(self):
            pass

    async def open_():
        return Ctl()

    async def stored(control):
        return {"models.preset": "anthropic", "ingestion.test_documents": 3}

    made = {}

    async def launch(tag, mode="choose-for-me", overrides=None):
        made["tag"], made["mode"] = tag, mode
        return {"APP_CONFIG_PATH": str(tmp_path / "c.yaml"), "MODELS_CONFIG_PATH": str(tmp_path / "m.yaml"),
                api.SETTINGS_APPLIED: "1"}

    monkeypatch.setattr(cli_skill.Control, "open", staticmethod(open_))
    monkeypatch.setattr(api, "_stored", stored)
    monkeypatch.setattr(api, "_launch_files", launch)
    for key in ("APP_CONFIG_PATH", "MODELS_CONFIG_PATH", api.SETTINGS_APPLIED):
        monkeypatch.setenv(key, "x")  # so monkeypatch restores them after the test
        monkeypatch.delenv(key)
    assert asyncio.run(cli_skill.apply_saved_settings("r1", "guided")) == "anthropic"
    assert made == {"tag": "r1", "mode": "guided"}
    assert os.environ["MODELS_CONFIG_PATH"] == str(tmp_path / "m.yaml")
    # Started by the service, which made the files already: nothing again.
    made.clear()
    assert asyncio.run(cli_skill.apply_saved_settings("r2", "guided")) is None and not made


def test_no_saved_preset_leaves_the_run_as_before(monkeypatch):
    class Ctl:
        async def close(self):
            pass

    async def open_():
        return Ctl()

    async def stored(control):
        return {}

    async def launch(*a, **k):
        raise AssertionError("no files without a preset")

    monkeypatch.setattr(cli_skill.Control, "open", staticmethod(open_))
    monkeypatch.setattr(api, "_stored", stored)
    monkeypatch.setattr(api, "_launch_files", launch)
    monkeypatch.delenv(api.SETTINGS_APPLIED, raising=False)
    assert asyncio.run(cli_skill.apply_saved_settings("r1", "guided")) is None


def test_the_service_marks_its_files_as_applied():
    import inspect

    assert "SETTINGS_APPLIED" in inspect.getsource(api._launch_files)


def test_an_edited_ontology_is_compared_and_only_listed(monkeypatch, tmp_path, capsys):
    run_folder, onto = tmp_path / "run", tmp_path / "onto"
    onto.mkdir()
    edited = tmp_path / "edited.owl"
    edited.write_text("<rdf/>", encoding="utf-8")

    async def reviewed(run_id, *, editing):
        assert editing
        return {"folder": str(run_folder), "status": "awaiting user"}, onto

    placed = {}

    def place(folder, received):
        placed["data"] = received.read_text(encoding="utf-8")
        return SimpleNamespace(lines=lambda: ["renamed class A to B"], unsupported=["an annotation on C"])

    monkeypatch.setattr(api, "_reviewed", reviewed)
    monkeypatch.setattr(api, "owl_upload_limit", lambda folder: (10**9, ""))
    monkeypatch.setattr(api, "place_owl", place)
    args = _parse("ingest", "ontology-file", "r1", "--put", str(edited))
    assert asyncio.run(cli_skill.ontology_file(args)) == 0
    assert placed["data"] == "<rdf/>"
    assert not list(run_folder.glob("upload-*"))  # the copy is gone
    out = capsys.readouterr().out
    assert "renamed class A to B" in out and "not supported, left out: an annotation on C" in out
    assert "ingest approve r1 --apply-edits" in out


def test_place_owl_keeps_the_ontology_when_the_file_cannot_be_compared(monkeypatch, tmp_path):
    from backend.app.services import ontology_edits

    (tmp_path / "merged.owl").write_text("original", encoding="utf-8")
    received = tmp_path / "upload.part"
    received.write_text("not owl", encoding="utf-8")

    def broken(folder):
        raise ontology_edits.OntologyEditError("not RDF/XML")

    monkeypatch.setattr(ontology_edits, "find_edits", broken)
    with pytest.raises(ontology_edits.OntologyEditError):
        api.place_owl(tmp_path, received)
    assert (tmp_path / "merged.owl").read_text(encoding="utf-8") == "original"


def test_a_route_refusal_becomes_a_plain_message():
    from fastapi import HTTPException

    async def refused():
        raise HTTPException(409, "Run r1 is unfinished; finish or cancel it first.")

    async def refused_with_detail():
        raise HTTPException(409, {"message": "The limit $1.00 is below the lowest that works."})

    with pytest.raises(IngestError, match="unfinished"):
        asyncio.run(cli_skill._route(refused()))
    with pytest.raises(IngestError, match="lowest that works"):
        asyncio.run(cli_skill._route(refused_with_detail()))


def test_every_new_command_is_wired():
    from backend.app.cli.main import build_parser

    parser = build_parser()
    for name in cli_skill.COMMANDS:
        argv = ["ingest", name, *{"preset": [], "keys": [], "documents": [], "tables": [], "ontology-file": ["r1"],
                                   "table-impact": ["t"], "delete-table": ["t"]}.get(name, ["https://x#doc"])]
        assert parser.parse_args(argv).action == name
    for name in cli_skill.DETACHABLE:
        argv = ["ingest", name, *(["--documents", "d", "--core-only"] if name == "start" else ["r1"])]
        assert parser.parse_args([*argv, "--detach"]).detach


def test_claude_code_permissions():
    """Allowed: the ingest commands in the containers; denied: anything that
    removes volumes, and --yes (a yes is the user's own)."""
    rules = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]
    assert "Bash(docker compose exec ingestion ingest *)" in rules["allow"]
    assert "Bash(docker compose run --rm ingestion ingest *)" in rules["allow"]
    for denied in ("Bash(docker compose down -v*)", "Bash(docker volume rm *)", "Bash(*--yes*)", "Read(.env)"):
        assert denied in rules["deny"], denied
    assert any("--hard" in r for r in rules["ask"])
    for name in ("setup", "run-ingestion", "manage-documents"):  # the skills that drive the engine
        text = (ROOT / ".claude" / "skills" / name / "SKILL.md").read_text(encoding="utf-8")
        assert "--yes" not in text.replace("Never add `--yes`", ""), name
