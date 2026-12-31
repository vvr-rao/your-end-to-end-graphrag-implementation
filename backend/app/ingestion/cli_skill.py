"""`cli ingest` commands that let a Claude Code skill (or anyone in a terminal) do
what the browser does, through the same code:

* the saved preset and Settings apply to a run started here as to one started in
  the browser (`apply_saved_settings`);
* `--detach` on start, resume and approve: the run goes on in the background, in
  its own session, and is followed with `ingest status` (here or in the browser);
* `preset`, `keys`: choose the model preset, check its keys;
* `ontology-file`: where the reviewed merged.owl is, and `--put` an edited one
  back (compared, listed; applied by `approve --apply-edits`);
* `documents`, `document-impact`, `delete-document`, `restore-document`,
  `tables`, `table-impact`, `delete-table`: the Documents and Data tables pages.

Each one calls the INGESTION service's own route functions, so the checks,
refusals and results are the browser's.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from backend.app.core.config import get_settings
from backend.app.ingestion.control import Control, IngestError, new_run_id

DETACHABLE = ("start", "resume", "approve")
# How long `start --detach` waits for the run to be recorded (the plan, its key
# check and the rate-limit probes come first), and the others for a refusal.
START_WAIT_S, ACTION_WAIT_S = 180.0, 3.0

# Where a command came from, handed to the background process it starts: "browser"
# (set by the ingestion service), "claude-code", "terminal" or "script".
ACTION_FROM = "YEGI_ACTION_FROM"


def came_from(args: argparse.Namespace) -> str:
    """Claude Code says so with --claude-code (its own shell also sets CLAUDECODE,
    seen without Docker). A terminal is a person's; anything else is not known."""
    if getattr(args, "claude_code", False):
        return "claude-code"
    if said := os.environ.get(ACTION_FROM):
        return said
    if os.environ.get("CLAUDECODE"):
        return "claude-code"
    return "terminal" if sys.stdin is not None and sys.stdin.isatty() else "script"


def add_parsers(actions: Any) -> None:
    pre = actions.add_parser("preset", help="List the model presets, or choose one (as on the browser's first visit).")
    pre.add_argument("name", nargs="?", help="The preset to use: openai, groq-openai, anthropic, deepinfra, configured.")
    actions.add_parser("keys", help="Check every key the chosen preset needs, with each provider's free model list "
                                    "(no tokens). Keys are never shown.")
    owl = actions.add_parser("ontology-file",
                             help="Where the ontology under review is (merged.owl, to open in Protégé), or --put an "
                                  "edited copy back: its changes are listed and applied by `approve --apply-edits`.")
    owl.add_argument("run", help="Run id.")
    owl.add_argument("--put", type=Path, metavar="FILE", help="The edited merged.owl.")
    docs = actions.add_parser("documents", help="The documents in the graph, and the files the last run could not read.")
    docs.add_argument("--status", help="Only these: ACTIVE or DELETED.")
    for name, text in (("document-impact", "What deleting a document would change and keep. Reads only."),
                       ("delete-document", "Remove a document from the graph; information other documents support "
                                           "stays. The file itself is never touched."),
                       ("restore-document", "Use a removed (not deleted for good) document again; no model calls.")):
        d = actions.add_parser(name, help=text)
        d.add_argument("iri", help="The document's identifier, as `ingest documents` lists it.")
        if name != "restore-document":
            d.add_argument("--hard", action="store_true",
                           help="Delete for good: what only this document supports is removed and it cannot be "
                                "restored.")
    actions.add_parser("tables", help="The data tables in the graph.")
    for name, text in (("table-impact", "What deleting a data table would change. Reads only."),
                       ("delete-table", "Remove a data table, its metadata and its links; the file is never touched.")):
        t = actions.add_parser(name, help=text)
        t.add_argument("name", help="The table's name, as `ingest tables` lists it.")


def add_detach(p: argparse.ArgumentParser) -> None:
    p.add_argument("--detach", action="store_true",
                   help="Go on in the background: this command returns, and the run is followed with `ingest status` "
                        "or in the browser. Not inside `docker compose run` (the run would end with that container): "
                        "use `docker compose exec ingestion ingest ...`.")


# --- the saved settings ---------------------------------------------------------

async def apply_saved_settings(tag: str, mode: str) -> str | None:
    """The preset and the ingestion Settings saved in the browser, for a run or plan
    started here, made the way the service makes them; None (and nothing changed)
    when no preset was chosen, or when the service already did it."""
    from backend.app.ingestion import api

    if os.environ.get(api.SETTINGS_APPLIED):
        return None
    control = await Control.open()
    try:
        stored = await api._stored(control)
    finally:
        await control.close()
    if not stored.get("models.preset"):
        return None
    os.environ.update(await api._launch_files(tag, mode))
    get_settings.cache_clear()
    return str(stored["models.preset"])


# --- detach -----------------------------------------------------------------------

def detach(args: argparse.Namespace) -> int:
    """Run this same command again in the background, and say how to follow it."""
    from backend.app.ingestion import api

    if os.getpid() == 1:
        raise IngestError("--detach would end with this container (`docker compose run` stops it when this command "
                          "returns). Start the stack with `docker compose up -d`, then use "
                          "`docker compose exec ingestion ingest ...`.")
    raw = [a for a in getattr(args, "raw_argv", None) or [] if a != "--detach"]
    if not raw:
        raise IngestError("--detach: the command line is not known.")
    if args.action == "start":
        if args.dry_run:
            raise IngestError("--dry-run shows the plan; --detach starts the run. Give one of them.")
        run_id = args.run_id or new_run_id()
        if not args.run_id:
            raw += ["--run-id", run_id]
    else:
        run_id = args.run or asyncio.run(_unfinished())
        if not run_id:
            raise IngestError("There is no unfinished run.")
        if not args.run:
            raw.insert(raw.index(args.action) + 1, run_id)
    log = api._runs_dir() / "cli" / run_id / f"{args.action}.log"
    process = api._spawn([sys.executable, "-m", "backend.app.cli", *raw], log, {ACTION_FROM: came_from(args)})
    deadline = time.monotonic() + (START_WAIT_S if args.action == "start" else ACTION_WAIT_S)
    while time.monotonic() < deadline:
        time.sleep(1.0 if args.action == "start" else 0.5)
        if process.poll() is not None:
            break
        if args.action == "start" and asyncio.run(_recorded(run_id)):
            break
    code = process.poll()
    if code is not None:  # refused, finished or waiting already: show why
        print(api._tail(log, 30))
        return code
    print(f"Run {run_id}: {args.action} goes on in the background.\n"
          f"Follow it with `ingest status {run_id}`, or on its page in the browser. Its output: {log}")
    return 0


async def _unfinished() -> str | None:
    control = await Control.open()
    try:
        row = await control.one("SELECT id FROM runs WHERE finished_at IS NULL AND status NOT IN "
                                "('completed', 'completed with warnings', 'cancelled') ORDER BY created_at DESC LIMIT 1")
    finally:
        await control.close()
    return row["id"] if row else None


async def _recorded(run_id: str) -> bool:
    control = await Control.open()
    try:
        return await control.one("SELECT id FROM runs WHERE id = :r", r=run_id) is not None
    finally:
        await control.close()


# --- route functions as commands -------------------------------------------------

async def _route(work: Any) -> Any:
    """A route function's result, or its refusal as an IngestError."""
    from fastapi import HTTPException

    try:
        return await work
    except HTTPException as exc:
        detail = exc.detail.get("message") if isinstance(exc.detail, dict) else exc.detail
        raise IngestError(str(detail)) from exc


async def preset(args: argparse.Namespace) -> int:
    from backend.app.ingestion import api

    if args.name:
        await _route(api.put_settings(api.SettingsChange(values={"models.preset": args.name})))
        print(f"Model preset: {args.name}. Check its keys with `ingest keys`.")
        return 0
    about = await _route(api.presets())
    for p in about["presets"]:
        mark = " (chosen)" if p["name"] == about["chosen"] else " (recommended)" if p.get("recommended") else ""
        print(f"\n{p['name']}{mark}: {p.get('title', '')}\n  {p.get('text', '')}")
        for label, key in (("Cost", "cost"), ("Speed", "speed")):
            if p.get(key):
                print(f"  {label}: {p[key]}")
        if m := p.get("measured"):
            note = f" ({m['note']})" if m.get("note") else ""
            print(f"  Measured: ${m['usd']:.2f}, expand-ontology {m['expand_seconds']} s, test set {m['test']}{note}")
        if p.get("keys"):
            print(f"  Keys in .env: {', '.join(p['keys'])}")
    print(f"\n{about['measured_on']}")
    if not about["chosen"]:
        print("No preset is chosen yet: choose one with `ingest preset <name>`.")
    return 0


async def keys_check(args: argparse.Namespace) -> int:
    from backend.app.ingestion import api

    about = await _route(api.keys_check())
    if not about["preset"]:
        print("No preset is chosen yet: choose one with `ingest preset <name>`.")
        return 1
    print(f"Model preset: {about['preset']}")
    for row in about["checks"]:
        print(f"  {row['provider']}: {row['status']}" + (f": {row['message']}" if row.get("message") else ""))
    bad = [r for r in about["checks"] if r["status"] != "ok"]
    if bad:
        print(f"\n{about['fix']} (Here: run `ingest keys` again.)")
    return 1 if bad else 0


async def ontology_file(args: argparse.Namespace) -> int:
    from backend.app.ingestion import api
    from backend.app.services.ontology_edits import OntologyEditError

    row, folder = await _route(api._reviewed(args.run, editing=args.put is not None))
    owl = (folder / "merged.owl").resolve()
    if args.put is None:
        print(f"{owl}\nThe run is {row['status']}."
              + (" Its ontology review is waiting: edit a copy in Protégé, then put it back with "
                 f"`ingest ontology-file {args.run} --put <file>`." if row["status"] == "awaiting user" else ""))
        return 0
    source = args.put
    if not source.is_file():
        raise IngestError(f"There is no file {source}.")
    limit, why = api.owl_upload_limit(folder)
    if (size := source.stat().st_size) > limit:
        raise IngestError(f"This file is {api._mb(size)}; at most {api._mb(limit)} can be compared now: {why}.")
    received = Path(row["folder"]) / f"upload-{os.getpid()}.owl.part"
    received.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, received)
    try:
        changes = await asyncio.to_thread(api.place_owl, folder, received)
    except OntologyEditError as exc:
        raise IngestError(f"This is not an OWL (RDF/XML) file YEGI can compare: {exc}") from exc
    finally:
        received.unlink(missing_ok=True)
    lines = changes.lines()
    print("Changes in the file:" if lines else "The file has no changes.")
    for line in lines:
        print(f"  {line}")
    for line in changes.unsupported:
        print(f"  not supported, left out: {line}")
    if lines:
        print(f"\nApply them with `ingest approve {args.run} --apply-edits` (or the review page's "
              "Apply the changes). Nothing changes before that.")
    return 0


async def documents(args: argparse.Namespace) -> int:
    from backend.app.ingestion import api

    about = await _route(api.documents(status_filter=args.status))
    docs = about["documents"]
    print(f"{len(docs)} document(s)")
    for d in docs:
        print(f"  {d['status']:<8} {d['chunks']:>5} passages  {d['title'] or ''}\n           {d['iri']}")
    for item in about["not_read"]:
        print(f"  not read: {item['path']} ({item['status']}{': ' + item['reason'] if item.get('reason') else ''})")
    if about["run_unfinished"]:
        print(f"Run {about['run_unfinished']} is unfinished: documents cannot be deleted or restored until it ends.")
    return 0


async def document_impact(args: argparse.Namespace) -> int:
    from backend.app.ingestion import api

    _show(await _route(api.document_impact(args.iri, hard=args.hard)))
    return 0


async def delete_document(args: argparse.Namespace) -> int:
    from backend.app.ingestion import api

    about = await _route(api.delete_document(args.iri, hard=args.hard))
    print(about.get("output") or f"Deleted {args.iri}.")
    return 0


async def restore_document(args: argparse.Namespace) -> int:
    from backend.app.ingestion import api

    _show(await _route(api.restore_document(args.iri)))
    return 0


async def tables(args: argparse.Namespace) -> int:
    from backend.app.ingestion import api

    rows = (await _route(api.data_tables()))["tables"]
    print(f"{len(rows)} data table(s)")
    for t in rows:
        print(f"  {t['name']}: {t['rows']} rows, {t['columns']} columns, {t['queries']} stored queries "
              f"({t['source']}){'' if t['loaded'] else ', its data table is missing'}")
    return 0


async def table_impact(args: argparse.Namespace) -> int:
    from backend.app.ingestion import api

    _show(await _route(api.data_table_impact(args.name)))
    return 0


async def delete_table(args: argparse.Namespace) -> int:
    from backend.app.ingestion import api

    _show(await _route(api.delete_data_table(args.name)))
    return 0


def _show(about: dict[str, Any]) -> None:
    """A route's result as plain lines: lists one item a line."""
    for key, value in about.items():
        label = key.replace("_", " ")
        if isinstance(value, list):
            print(f"{label}: {len(value)}")
            for item in value[:50]:
                print(f"  {item}")
            if len(value) > 50:
                print(f"  ... and {len(value) - 50} more")
        elif isinstance(value, dict):
            print(f"{label}:")
            for k, v in value.items():
                print(f"  {k.replace('_', ' ')}: {v}")
        else:
            print(f"{label}: {value}")


COMMANDS = {"preset": preset, "keys": keys_check, "ontology-file": ontology_file, "documents": documents,
            "document-impact": document_impact, "delete-document": delete_document,
            "restore-document": restore_document, "tables": tables, "table-impact": table_impact,
            "delete-table": delete_table}
