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
    assert not any("--hard" in r or "delete-table" in r for r in rules["ask"] + rules["allow"])
    for name in ("setup", "run-ingestion", "manage-documents"):  # the skills that drive the engine
        text = (ROOT / ".claude" / "skills" / name / "SKILL.md").read_text(encoding="utf-8")
        assert "--yes" not in text.replace("Never add `--yes`", ""), name


def _decision(rules: dict, command: str) -> str:
    """Claude Code's order for Bash rules: deny, then ask, then allow; `*`
    matches any text. Anything else is asked (a prompt)."""
    import fnmatch

    for kind in ("deny", "ask", "allow"):
        for rule in rules.get(kind, []):
            if rule.startswith("Bash(") and fnmatch.fnmatchcase(command, rule[5:-1].replace("[", "[[]")):
                return kind
    return "prompt"


def test_container_copies_cannot_read_the_keys():
    """The ingestion container holds every API key in its environment: no copy
    out of /proc (or of an .env), no path that climbs out with `..`, and only the
    two Protégé copies go without a prompt."""
    rules = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]
    assert "Bash(docker compose cp *)" not in rules["allow"]
    for command in ("docker compose cp ingestion:/proc/1/environ .",
                    "docker compose cp ingestion:/proc/self/environ protege/merged.owl",
                    "docker compose cp ingestion:/app/output_ontologies/../../proc/1/environ protege/merged.owl",
                    "docker cp yegi-ingestion-1:/proc/1/environ x",
                    "docker compose cp ingestion:/app/.env x",
                    "docker compose exec ingestion printenv",
                    "docker compose exec ingestion env",
                    "docker compose exec ingestion cat /proc/1/environ",
                    "docker compose exec ingestion sh -c 'cat /proc/1/environ'",
                    "docker compose exec ingestion /bin/sh"):
        assert _decision(rules, command) == "deny", command
    assert _decision(rules, "docker compose cp ingestion:/app/output_ontologies/v20261228T101010Z-expand-only/merged.owl "
                            "protege/merged.owl") == "allow"
    assert _decision(rules, "docker compose cp protege/merged.owl ingestion:/tmp/edited.owl") == "allow"
    assert _decision(rules, "docker compose cp ingestion:/etc/passwd protege/x") == "prompt"


def test_paid_ingest_commands_ask_first_and_the_plan_does_not():
    """Claude Code's own prompt is a second yes for every paid step; the free plan
    goes without one."""
    rules = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]
    base = "docker compose exec ingestion ingest "
    for paid in ("start --documents /data/documents --core-only --max-cost-usd 2 --detach",
                 "resume r1 --detach", "approve r1 --apply-edits --detach"):
        assert _decision(rules, base + paid) == "ask", paid
    for free in ("plan --documents /data/documents/shipping --core-only --max-cost-usd 2", "status", "status r1", "keys",
                 "ontology-file r1"):
        assert _decision(rules, base + free) == "allow", free
    assert _decision(rules, "uv run python -m backend.app.cli ingest start --documents d --core-only") == "ask"


def test_permanent_deletions_are_only_the_users():
    rules = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]
    base = "docker compose exec ingestion ingest "
    for command in (base + "delete-document https://x#doc --hard", base + "delete-document --hard https://x#doc",
                    base + "delete-table prices", "docker compose run --rm ingestion ingest delete-table prices",
                    "uv run python -m backend.app.cli ingest delete-document https://x#doc --hard"):
        assert _decision(rules, command) == "deny", command
    assert _decision(rules, base + "delete-document https://x#doc") == "allow"  # removing (soft) can be undone
    for free in ("document-impact https://x#doc --hard", "table-impact prices"):
        assert _decision(rules, base + free) == "allow", free


def test_plan_is_start_dry_run(monkeypatch):
    from backend.app.cli.main import build_parser
    from backend.app.ingestion import cli as ingest_cli

    args = build_parser().parse_args(["ingest", "plan", "--documents", "d", "--core-only", "--max-cost-usd", "2"])
    assert args.dry_run and not args.yes and not args.detach and args.run_id is None
    seen = []

    async def fake_start(a):
        seen.append(a.dry_run)
        return 0

    monkeypatch.setattr(ingest_cli, "_start", fake_start)
    assert ingest_cli.run_command(args) == 0 and seen == [True]
    with pytest.raises(SystemExit):  # no way to turn the plan into a start
        build_parser().parse_args(["ingest", "plan", "--documents", "d", "--core-only", "--yes"])


def test_no_session_hook_needs_uv():
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert "uv run" not in json.dumps(settings.get("hooks", {}))


def test_run_ingestion_skill_plans_with_plan_and_offers_choose_for_me_first():
    text = (ROOT / ".claude" / "skills" / "run-ingestion" / "SKILL.md").read_text(encoding="utf-8")
    paid = next(line for line in text.splitlines() if line.startswith("- **Paid commands:**"))
    assert "ingest keys" not in paid
    assert "ingest start --" not in text.split("## Step 3")[1].split("## Step 4")[0]  # the plan is `ingest plan`
    assert "start --dry-run" not in text and "ingest plan --" in text
    step2 = text.split("## Step 2")[1].split("1. **Documents**")[0]
    assert step2.index("CHOOSE FOR ME") < step2.index("GUIDED")
    assert "Shall I choose the settings for you (CHOOSE FOR ME), or go through the" in step2
    assert "recommended for most users" in step2
