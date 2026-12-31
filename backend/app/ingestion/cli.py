"""`cli ingest ...`: start a run, look at it, approve a review, continue, undo."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from backend.app.core.config import (
    REPO_ROOT,
    app_config_path,
    cache_root,
    config_file,
    get_settings,
    models_config_path,
)
from backend.app.ingestion import cli_skill, concurrency, databases, estimates, inputs, keys, readiness, rules
from backend.app.ingestion.control import Control, IngestError, LeaseLost, cost_figures, cost_text, new_run_id
from backend.app.ingestion.engine import ONTOLOGY_REVIEWS, Engine, cancel, roll_back, settings_for_runs
from backend.app.ingestion.gpu_steps import gpu_plan
from backend.app.ingestion.stages import PREBUILT_STEPS, classes_in, stage_names, statistics_lines
from backend.app.services.prices import is_rented, without_price

NEEDS_USER, FAILED = 3, 1


def add_parser(sub: Any) -> None:
    p = sub.add_parser("ingest", help="Run the whole pipeline: ontology, documents and tables, with checks, "
                                      "resuming, and CHAT on the old graph until the new one is ready.")
    actions = p.add_subparsers(dest="action", required=True)

    _start_args(actions.add_parser("start", help="Plan and start a run."), plan=False)
    _start_args(actions.add_parser("plan", help="Show the plan of a run and stop (the same as start --dry-run). "
                                                "Nothing is paid for or stored."), plan=True)

    for name, text in (("status", "List the runs, or show one."), ("resume", "Continue a paused, stopped or failed run."),
                       ("approve", "Approve what a run is waiting for, and continue it."),
                       ("reject-test", "Reject the test run's results: they are discarded and the test runs again "
                                       "(change the run's settings first if you want it different)."),
                       ("preview-again", "Choose the subset again with another --outlier-sigma."),
                       ("pause", "Stop a run after the replies being written."),
                       ("cancel", "End a run and remove its working copy. The live graph stays."),
                       ("resolve", "Say whether the provider billed requests whose reply never came."),
                       ("rollback", "Give CHAT the graph from before the newest run.")):
        a = actions.add_parser(name, help=text)
        a.add_argument("run", nargs="?" if name != "rollback" else None,
                       help="Run id; without it, the unfinished run." if name != "rollback" else "Run id.")
        if name in cli_skill.DETACHABLE:
            cli_skill.add_detach(a)
        if name == "resume":
            _add_limit(a, "A new spending limit for the whole run, including what is already spent.")
            a.add_argument("--accept-folder", action="store_true",
                           help="The source folder is now on another device (a network share or Docker Desktop folder "
                                "mounted again): continue if the files it was recognised by have the same size and "
                                "content.")
            a.add_argument("--removed-class", action="append", metavar="ADDRESS=CHOICE",
                           help="What to do with a class that is in use but no longer in the ontology; see db-init --help.")
            a.add_argument("--redo-prebuilt", action="store_true",
                           help="For a prebuilt ontology's build waiting at review-prebuilt: filter, describe (paid) and "
                                "check its classes again from the saved expansion, then wait for the review again.")
        if name == "resolve":
            billed = a.add_mutually_exclusive_group()
            billed.add_argument("--charged", action="store_true", help="They were billed: count them as spent.")
            billed.add_argument("--not-charged", action="store_true", help="They were not: release what is held for them.")
        if name == "approve":
            a.add_argument("--apply-edits", action="store_true", help="Apply the changes made in Protégé (or in the table metadata files) after listing and checking them.")
            a.add_argument("--gpu-hours", type=float, metavar="HOURS",
                           help="For a GPU: the longest it may run, its start included. It is then stopped.")
            a.add_argument("--unprotected", action="store_true",
                           help="For a DeepInfra GPU: rent it although the watchdog is not running. A power or network "
                                "failure can then leave it billing past its limit.")
        if name in ("approve", "reject-test"):
            a.add_argument("--claude-code", action="store_true",
                           help="Claude Code gives this decision for the user: the run log says so.")
        if name == "preview-again":
            a.add_argument("--outlier-sigma", type=float, required=True)
    pub = actions.add_parser(
        "publish-to-server",
        help="Send this computer's graph to the server in YEGI_SERVER_DATABASE_URL (such as the Supabase behind "
             "Render). Checks first, backs the server up, loads beside its graph, then switches; its conversations "
             "stay. Asks for your typed yes.")
    pub.add_argument("run", nargs="?", help="A finished run; without it, the newest one.")
    pub.add_argument("--dry-run", action="store_true", help="Show what would be sent, its size and the checks; "
                                                            "nothing is written.")
    pub.add_argument("--replace-in-place", action="store_true",
                     help="When two copies do not fit: pause CHAT on the server and replace its graph in place. "
                          "Roll back is then only a restore of the backup.")
    back = actions.add_parser("server-rollback", help="Give CHAT on the server the graph from before the last publish. "
                                                      "Asks for your typed yes.")
    back.add_argument("run", nargs="?", help=argparse.SUPPRESS)
    restore = actions.add_parser("restore-server-backup",
                                 help="Put a server backup's graph back on the server (its conversations stay as they "
                                      "are now). Asks for your typed yes.")
    restore.add_argument("backup", type=Path, help="A file in backups/ made before a publish.")
    restore.add_argument("--dry-run", action="store_true", help="Only the checks.")
    restore.add_argument("--replace-in-place", action="store_true", help="As for publish-to-server.")
    restore.add_argument("run", nargs="?", help=argparse.SUPPRESS)
    actions.add_parser("server-check", help="Check the server set in .env (YEGI_SERVER_DATABASE_URL): its address, "
                                            "password, extensions and migration, and say what to do. Writes nothing.")
    actions.add_parser("prepare-server", help="Create or migrate YEGI's tables on the server (an older server is backed "
                                              "up first). Asks for your typed yes.")
    cli_skill.add_parsers(actions)
    p.set_defaults(func=run_command)


def _add_limit(p: argparse.ArgumentParser, text: str) -> None:
    limit = p.add_mutually_exclusive_group()
    limit.add_argument("--max-cost-usd", type=_dollars, metavar="USD", help=text)
    limit.add_argument("--no-cost-limit", action="store_true", help="No spending limit.")



def _start_args(s: Any, *, plan: bool) -> None:
    """The options of `start`; `plan` takes the same ones and only shows the plan."""
    s.add_argument("--documents", type=Path, help="Folder with .pdf and .txt files (subfolders included).")
    s.add_argument("--structured-data", type=Path, help="Folder with data tables (CSV, TSV, JSON, Parquet).")
    s.add_argument("--tables-txt", action="store_true",
                   help="Also read .txt files in the tables folder as tables (they are documents otherwise).")
    o = s.add_mutually_exclusive_group(required=True)
    o.add_argument("--ontology", action="append", type=Path, help="Your ontology file, merged with the core ontologies. Repeatable.")
    o.add_argument("--core-only", action="store_true", help="Only the core ontologies.")
    o.add_argument("--ontology-folder", type=Path, help="An ontology folder you have already reviewed.")
    o.add_argument("--current-ontology", action="store_true", help="The ontology already in the graph, unchanged.")
    o.add_argument("--prebuilt", metavar="DOMAIN",
                   help="A prebuilt ontology (see `prebuilt list`), e.g. finance: used as it is (keep, no ontology cost), "
                        "or extended with your documents (--ontology-mode expand-only).")
    o.add_argument("--build-prebuilt", metavar="DOMAIN",
                   help="Build a prebuilt ontology's additions from these documents (expand-only, the generic "
                        "classes only; no graph is changed). See prebuilt_ontologies/README.md.")
    s.add_argument("--no-prebuilt", action="store_true",
                   help="With --choose-for-me --core-only: do not suggest a prebuilt ontology for these documents.")
    s.add_argument("--choose-for-me", action="store_true",
                   help="Let the rules decide everything you do not say, except the spending limit. Without it every choice is asked.")
    s.add_argument("--ontology-mode", choices=[rules.KEEP, rules.EXPAND, rules.PRUNE],
                   help="keep: use the ontology unchanged. expand-only: add classes from the documents, remove none. "
                        "prune-expand: also remove classes the documents do not use.")
    s.add_argument("--corpus", choices=[rules.FULL, rules.SUBSET],
                   help="Documents used for new classes: all, or a chosen subset. Every document is loaded either way.")
    s.add_argument("--confirm-prune-from-subset", action="store_true",
                   help="Accept that pruning from a subset removes classes that only the other documents need.")
    s.add_argument("--outlier-sigma", type=float, help="For a subset: lower keeps more unusual documents.")
    s.add_argument("--tables", action=argparse.BooleanOptionalAction, default=None, help="Also read the tables in PDFs (paid).")
    s.add_argument("--financial", action="store_true", help="These are financial documents: with --tables, take classes from their tables too.")
    s.add_argument("--testset", type=Path, help="Questions to evaluate the finished graph with (paid).")
    s.add_argument("--where", choices=["local", "server"],
                   help="Where the graph will be used. local: this computer only. server: this computer and a server "
                        "(its quota, server.quota_mb, then limits the graph; publish it with publish-to-server).")
    _add_limit(s, "The run pauses before it can cost more than this. Without it you are asked.")
    s.add_argument("--accept-ontologies", action="store_true",
                   help="With --choose-for-me: continue without your review of the ontology.")
    s.add_argument("--skip-unreadable", action="store_true", help="Start although many files cannot be read.")
    s.add_argument("--start-anyway", action="store_true",
                   help="Start although the readiness check says this machine lacks memory or disk space.")
    s.add_argument("--output-dir", type=Path, default=Path("output_ontologies"))
    if plan:
        s.set_defaults(dry_run=True)
    else:
        s.add_argument("--dry-run", action="store_true", help="Show the plan and stop. Nothing is paid for or stored.")
    s.add_argument("--json", action="store_true",
                   help="With --dry-run (or plan): print the plan as JSON (for the UI); questions GUIDED still needs answered "
                        "are listed instead of refused.")
    if plan:
        s.set_defaults(run_id=None, yes=False, detach=False)
        return
    s.add_argument("--run-id", help=argparse.SUPPRESS)  # the ingestion service names the run it starts
    s.add_argument("--yes", action="store_true", help="Do not ask before starting.")
    cli_skill.add_detach(s)

ACTION_FROM = cli_skill.ACTION_FROM  # set to "browser" by the ingestion service


def _dollars(value: str) -> float:
    if not 0 < (usd := float(value)) < float("inf"):
        raise argparse.ArgumentTypeError("give an amount above 0")
    return usd


def run_command(args: argparse.Namespace) -> int:
    if getattr(args, "json", False):
        return _as_json(args)
    if getattr(args, "detach", False):
        try:
            return cli_skill.detach(args)
        except IngestError as exc:
            print(f"\n{exc}", file=sys.stderr)
            return FAILED
    action = cli_skill.COMMANDS.get(args.action) or {"start": _start, "plan": _start, "status": _status, "resume": _resume, "approve": _approve, "pause": _pause,
              "reject-test": _reject_test,
              "preview-again": _preview_again, "cancel": _cancel, "resolve": _resolve, "rollback": _rollback,
              "publish-to-server": _publish, "server-rollback": _server_rollback,
              "restore-server-backup": _restore_backup, "server-check": _server_check,
              "prepare-server": _prepare_server}[args.action]
    try:
        return asyncio.run(action(args))
    except IngestError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return FAILED
    except LeaseLost:
        print("\nAnother program has taken this run over, or the control database was lost. This one stopped.", file=sys.stderr)
        return FAILED


def _as_json(args: argparse.Namespace) -> int:
    """`start --dry-run --json`: everything the plan prints goes to stderr; stdout
    gets one JSON object: the plan, the questions still open, or the error."""
    if not args.dry_run:
        print(json.dumps({"error": "--json needs --dry-run"}))
        return FAILED
    out = sys.stdout
    args.result = {}
    try:
        with contextlib.redirect_stdout(sys.stderr):
            code = asyncio.run(_start(args))
    except IngestError as exc:
        args.result, code = {"error": str(exc)}, FAILED
    out.write(json.dumps(args.result, default=str) + "\n")
    out.flush()
    return code


# --- start ------------------------------------------------------------------

async def _start(args: argparse.Namespace) -> int:
    if not args.documents and not args.structured_data:
        raise IngestError("Give --documents, --structured-data or both.")
    mode = rules.CHOOSE_FOR_ME if args.choose_for_me else rules.GUIDED
    # Started here (or from a Claude Code skill): the preset and Settings saved in
    # the browser, as for a run started there.
    if preset := await cli_skill.apply_saved_settings(getattr(args, "run_id", None) or f"cli-{new_run_id()}", mode):
        print(f"Model preset {preset} and the saved Settings, as in the browser.")
    settings = get_settings()
    config = settings.app_config
    saved = settings_for_runs().get("max_cost_usd")
    cap = args.max_cost_usd or (None if args.no_cost_limit else saved)
    # In a terminal the limit is asked for in both modes, when the estimate is known.
    ask = not (args.max_cost_usd or args.no_cost_limit or args.dry_run) and sys.stdin.isatty()
    if mode == rules.CHOOSE_FOR_ME and not args.dry_run and not ask and cap is None:
        raise IngestError("--choose-for-me needs --max-cost-usd: it is what you authorize the run to spend.")
    _check_models(settings)
    await keys.require(settings.models_config, settings)
    if cap is not None:
        _check_prices(settings)
    await _check_conversations(settings)

    roots = inputs.roots_for(args.documents, settings_for_runs().get("source_roots")) if args.documents else []
    found = inputs.survey(args.documents, roots, inputs.SampleLimits.from_config(settings_for_runs())) \
        if args.documents else inputs.Survey([])
    items = found.items
    figures = inputs.totals(items)
    _show_files(items, figures, found.sample)
    if args.documents and not figures["documents"]:
        raise IngestError(f"There is no readable .pdf or .txt file in {args.documents}.")
    bad, opened = (found.sample.get("unreadable", 0), found.sample.get("files", 0)) if found.sample else (0, 0)
    if opened and bad > 0.2 * opened and not args.skip_unreadable:
        raise IngestError(f"{bad} of {opened} files read cannot be read. Correct them, or start with "
                          "--skip-unreadable.")
    # The run's own documents and test set are never tables (a test set as a table
    # would let CHAT read the answers).
    not_tables = ({str((args.documents / i["path"]).resolve()) for i in items} if args.documents else set()) | (
        {str(args.testset.resolve())} if args.testset else set())
    tables, table_files, tables_skipped = _tables(args.structured_data, not_tables, args.tables_txt)
    ontology, classes = _suggest_prebuilt(args, mode) or _ontology(args)
    if ontology["source"] == "prebuilt" and ontology["build"]:
        if not args.documents:
            raise IngestError("--build-prebuilt needs --documents: the corpus the classes are taken from.")
        if args.ontology_mode not in (None, rules.EXPAND):
            raise IngestError("A prebuilt ontology is built with expand-only, never prune-expand.")
        args.ontology_mode = rules.EXPAND
        from backend.app.prebuilt import catalog as prebuilt_catalog

        checks = prebuilt_catalog.check_folder(args.documents.resolve())
        if checks is None:
            raise IngestError(f"The copy and name check needs a {prebuilt_catalog.CHECK_FOLDER} folder in or above "
                              f"{args.documents} (see prebuilt_ontologies/README.md). Nothing was started.")
        if missing := prebuilt_catalog.missing_check_files(prebuilt_catalog.load(ontology["domain"]), checks):
            raise IngestError(f"{checks} lacks files the copy and name check needs: {', '.join(missing)}. "
                              "Nothing was started.")
    quota = settings_for_runs().get("database_quota_gb")
    if getattr(args, "where", None) == "server":  # the server's database must hold it
        server_quota_mb = float((config.get("server") or {}).get("quota_mb") or 500)
        quota = min(quota or float("inf"), server_quota_mb / 1000)
    facts = rules.Facts(documents=figures["documents"], tokens_high=figures["tokens_high"], pdfs=figures["pdfs"],
                        tables=tables, source_classes=classes, quota_bytes=int(quota * 10**9) if quota else None,
                        financial=args.financial,
                        prebuilt=ontology["title"] if ontology["source"] == "prebuilt" else None)
    told = rules.Choices(ontology_mode=rules.KEEP if args.current_ontology else args.ontology_mode, corpus=args.corpus,
                         pdf_tables=args.tables, subset_with_prune_confirmed=args.confirm_prune_from_subset,
                         where={"local": rules.LOCAL, "server": rules.SERVER}.get(getattr(args, "where", None) or ""))
    decisions = _answered(mode, facts, told, config, listed=getattr(args, "json", False))
    if ontology["source"] == "prebuilt":  # shown with the other choices, and why
        decisions.record.insert(0, {
            "choice": "ontology", "value": ontology["title"] + (" (built here from these documents)" if ontology["build"]
                                                                else ""),
            "source": "rule" if ontology.get("suggested") else "this run",
            "why": ontology.get("suggested") or "chosen by the user"})
    if decisions.questions:  # --json: listed instead of asked
        args.result = {"questions": [dict(zip(("key", "flag", "text", "options"), (q, *_question(q, facts)), strict=True))
                                     for q in decisions.questions],
                       "figures": figures, "data_tables": tables, "decisions": decisions.record}
        return NEEDS_USER

    live = settings.database_url
    reason = await databases.cannot_copy(live)
    run_id = getattr(args, "run_id", None) or new_run_id()
    if not re.fullmatch(r"[0-9a-z]{6,24}", run_id):
        raise IngestError(f"{run_id} cannot be a run id.")
    databases.names(databases.name_of(live), run_id)  # too long a name is refused here
    few = int(settings_for_runs().get("test_documents", 5))
    # A prebuilt build changes no graph, so it has no test run.
    test_run = (figures["documents"] > few or tables > 1) and not (ontology["source"] == "prebuilt" and ontology["build"])
    tested = min(few, figures["documents"])
    # The test covers most of the documents: it runs in the working copy, as the
    # first part of the run, so its work is not done and paid for again.
    in_work = (reason is None and test_run and figures["documents"] > 0
               and tested / figures["documents"] >= float(settings_for_runs().get("test_in_working_copy_from", 0.5)))
    plan = {
        "mode": mode, "documents": str(args.documents.resolve()) if args.documents else None,
        "tables": str(args.structured_data.resolve()) if args.structured_data else None,
        "table_files": table_files, "tables_skipped": tables_skipped, "tables_txt": bool(args.tables_txt),
        "not_tables": sorted(not_tables),
        "files": [i["path"] for i in items if i["status"] == "eligible"], "figures": figures, "data_tables": tables,
        "sample": found.sample, "source_roots": [str(r) for r in roots],
        "sources": {"documents": inputs.marks(args.documents, items)} if args.documents else {},
        "ontology": ontology, **decisions.values, "decisions": decisions.record, "outlier_sigma": args.outlier_sigma,
        "quota_bytes": facts.quota_bytes, "limits": config.get("choose_for_me") or {},
        "copy_database": reason is None, "test_run": test_run, "test_in_working_copy": in_work,
        "test_documents": few, "batch_size": int(settings_for_runs().get("batch_size", 100)),
        "testset": str(args.testset.resolve()) if args.testset else None, "max_cost_usd": cap,
        "accept_ontologies": args.accept_ontologies, "output": str((args.output_dir / f"run-{run_id}").resolve()),
        "server": _server_limits(config) if decisions.values.get("where") == rules.SERVER else None,
        "prebuilt_target_classes": _prebuilt_target(ontology), "source_classes": facts.source_classes}
    names = stage_names(plan)
    try:
        plan["estimate"] = estimates.estimate(plan, items, settings.models_config, await _past_costs(args.dry_run))
        plan["gpu"] = gpu_plan(plan["estimate"], settings.models_config, config, names)
    except (OSError, ValueError) as exc:  # the test set is read for it
        raise IngestError(str(exc)) from exc
    plan["concurrency"] = await _size_concurrency(settings, config, live, structured=bool(tables))
    folder = (REPO_ROOT / (settings_for_runs().get("runs_dir") or ".runs/ingest") / run_id).resolve()
    ready = readiness.check(plan, config, run_dir=folder, cache_dir=cache_root())
    plan["readiness"] = {"verdict": ready.verdict, "blocked": ready.blocked, "warnings": ready.warnings}
    _show_plan(plan, decisions, names, reason)
    for line in readiness.lines(ready):
        print(line)
    if args.dry_run:
        if getattr(args, "json", False):
            args.result = {"plan": {k: v for k, v in plan.items() if k not in ("files", "sources")} | {
                               "files_count": len(plan["files"])},
                           "stages": names, "warnings": decisions.warnings, "no_copy": reason,
                           "review_lines": _review_lines(plan, names),
                           "decisions": decisions.record,
                           "estimate_lines": estimates.lines(plan["estimate"], plan["max_cost_usd"], _stage_limits())
                           if plan.get("estimate") else [],
                           "readiness": readiness.lines(ready),
                           "concurrency_lines": [line.strip() for line in concurrency.lines(
                               plan["concurrency"]["values"], settings.models_config.get("tasks") or {})],
                           "not_measured": plan["concurrency"].get("not_measured") or {},
                           "not_used": [{"path": i["path"], "reason": i["reason"]} for i in items
                                        if i["status"] != "eligible"][:200],
                           "saved_limit": saved,
                           "lowest_limit": _lowest(plan)}
        return 0
    if ready.blocked and not args.start_anyway:
        raise IngestError("This machine cannot do the run as planned (see Readiness above). Fix it, or start with "
                          "--start-anyway to try regardless.")
    if ask:
        plan["max_cost_usd"] = _ask_limit(saved, may_be_none=mode == rules.GUIDED)
        if plan["max_cost_usd"] is not None:
            _check_prices(settings)
    elif cap is None and not args.no_cost_limit:
        raise IngestError("This run needs a spending limit. Add --max-cost-usd, or --no-cost-limit if you want none.")
    low = _lowest(plan)
    if low and plan["max_cost_usd"] is not None and plan["max_cost_usd"] < low["usd"] and not args.start_anyway:
        raise IngestError(f"The limit ${plan['max_cost_usd']:.2f} is below the lowest that works, about "
                          f"${low['usd']:.2f}: {low['why']}. Raise the limit, or start with --start-anyway "
                          "(the run will pause when it reaches the limit).")
    if not args.yes and sys.stdin.isatty() and not _yes("\nStart this run?"):
        return 0

    folder.mkdir(parents=True)
    # Settings changed while the run is going do not affect it.
    shutil.copyfile(config_file(app_config_path()), folder / "config.yaml")
    shutil.copyfile(config_file(models_config_path()), folder / "models.yaml")
    concurrency.write_into(folder / "config.yaml", plan["concurrency"]["values"])  # the ceilings: workers
    concurrency.write_starts(folder, plan["concurrency"]["values"], settings.models_config.get("tasks") or {})
    control = await Control.open()
    try:
        await control.create(run_id, graph=databases.name_of(live), folder=folder, plan=plan,
                             config={"app": config, "models": settings.models_config},
                             state={"ontology": ontology["folder"]} if ontology["folder"] else {}, stages=names, items=items)
        return await _work(control, run_id)
    finally:
        await control.close()


async def _size_concurrency(settings: Any, config: dict[str, Any], dsn: str, *, structured: bool) -> dict[str, Any]:
    """Requests at once per stage, from the rate limits (one tiny request per model,
    recorded in the run's ledger), this machine and the database."""
    from datetime import UTC, datetime

    from backend.app.db.engine import configured_pool_ceiling
    from backend.app.services.prices import price_of

    specs = settings.models_config.get("tasks") or {}
    limits, sent = await concurrency.measure(specs, cache=cache_root() / "rate-limits.json")
    box = concurrency.machine_now()
    box.connections, box.connections_why = concurrency.database_connections(
        await concurrency.server_connections(dsn), configured_pool_ceiling())
    structured = structured or bool((config.get("qa") or {}).get("use_structured_data"))
    probes = []
    for p in sent:
        price = price_of(p["model"])
        probes.append({**p, "usd": price.usd(p["tokens_in"], p["tokens_out"]) if price else None})
    failed = {f"{p}/{m}": r["error"] for (p, m), r in limits.items() if r.get("error")}
    from backend.app.services import rate_gate

    # Seconds and tokens per request measured on earlier runs: the start uses them.
    shapes = rate_gate.load_shapes(cache_root() / rate_gate.SHAPES_FILE)
    return {"values": concurrency.size(limits, specs, config, box, structured=structured, shapes=shapes),
            "probes": probes,
            "not_measured": failed, "measured_at": datetime.now(UTC).isoformat(timespec="seconds")}


def _check_models(settings: Any) -> None:
    tasks = settings.models_config.get("tasks") or {}
    waiting = sorted(t for t, spec in tasks.items() if "__DEEPINFRA_FLASH_MODEL__" in str(spec.get("model")))
    if waiting:
        from backend.app.gpu import registry

        if not registry.providers():
            raise IngestError("This preset needs a rented GPU for " + ", ".join(waiting) + ". Add DEEPINFRA_API_KEY, or "
                              "MODAL_TOKEN_ID and MODAL_TOKEN_SECRET, to .env.")
    keys = {"openai": "openai_api_key", "groq": "groq_api_key", "anthropic": "anthropic_api_key",
            "deepinfra": "deepinfra_api_key", "modal": "modal_llm_base_url"}
    missing = sorted({keys[p].upper() for spec in tasks.values()
                      if (p := spec.get("provider")) in keys and not getattr(settings, keys[p])})
    if missing:
        raise IngestError(f"The selected preset needs {', '.join(missing)} in .env.")


def _check_prices(settings: Any) -> None:
    if missing := without_price(settings.models_config.get("tasks") or {}):
        raise IngestError("The price of " + "; ".join(f"{m} (used for {', '.join(t)})" for m, t in sorted(missing.items()))
                          + " is not known, so a spending limit cannot be kept. Add it under `prices:` in models.yaml, or "
                            "start without a limit (--no-cost-limit).")


def _ask_limit(saved: float | None, *, may_be_none: bool) -> float | None:
    hints = [*(["none for no limit"] if may_be_none else []), *([f"Enter for ${saved:.2f}"] if saved else [])]
    while True:
        answer = input("\nWhat is the most this run may cost, in USD?" + (f" ({', '.join(hints)})" if hints else "")
                       + " ").strip().lower().lstrip("$")
        if answer == "none" and may_be_none:
            return None
        if not answer and saved:
            return float(saved)
        try:
            return _dollars(answer)
        except (ValueError, argparse.ArgumentTypeError):
            continue


async def _past_costs(look_only: bool) -> dict[str, float]:
    control = None
    try:
        control = await Control.open(create=not look_only)
        return estimates.corrections(await control.past_costs(estimates.CALIBRATION))
    except Exception:
        if look_only:  # nothing is stored for a look at the plan, so the tables may not be there yet
            return {}
        raise
    finally:
        if control:
            await control.close()


async def _check_conversations(settings: Any) -> None:
    from backend.app.db.engine import dispose_engine
    from backend.app.services.chat_pause import require_ready

    how = ("set CONVERSATIONS_DATABASE_URL in .env to a database of its own, then run "
           "`uv run python -m backend.app.cli conversation setup`.")
    if not settings.conversations_database_url:
        raise IngestError("A run replaces the graph database as a whole, so saved conversations must be somewhere else: " + how)
    try:
        await require_ready()
    except Exception as exc:
        raise IngestError(f"The conversations database is not ready ({type(exc).__name__}): {how}") from exc
    finally:
        await dispose_engine()
    if await databases.same_database(settings.conversations_database_url, settings.database_url):
        raise IngestError("Saved conversations are in the graph database, which a run replaces: " + how)


def _ontology(args: argparse.Namespace) -> tuple[dict[str, Any], int | None]:
    if args.current_ontology:
        if args.ontology_mode not in (None, rules.KEEP):
            raise IngestError("--current-ontology uses the graph's ontology as it is. To change it, give its folder "
                              "with --ontology-folder.")
        return {"source": "graph", "files": [], "folder": None}, None
    if args.ontology_folder:
        from backend.app.services.ontology_edits import require_no_edits

        folder = args.ontology_folder.resolve()
        if not (folder / "merged.json").is_file():
            raise IngestError(f"{folder} is not an ontology folder: it has no merged.json.")
        require_no_edits(folder)
        return {"source": "folder", "files": [], "folder": str(folder)}, classes_in(str(folder))
    if domain := (getattr(args, "prebuilt", None) or getattr(args, "build_prebuilt", None)):
        return _prebuilt(domain, build=bool(getattr(args, "build_prebuilt", None)))
    for f in args.ontology or []:
        if not f.is_file():
            raise IngestError(f"There is no ontology file {f}.")
    return {"source": "files", "files": [str(f.resolve()) for f in args.ontology or []], "folder": None}, None


def _prebuilt(domain: str, *, build: bool, why: str | None = None) -> tuple[dict[str, Any], int | None]:
    """The prebuilt ontology's files (its base, built once and cached; and the
    approved additions unless this run builds them)."""
    from backend.app.prebuilt import catalog

    try:
        p = catalog.load(domain)
        cache = cache_root() / "prebuilt"
        files = catalog.base_files(p, cache, additions=not build)
        n = catalog.class_count(p, cache, additions=not build)
    except catalog.PrebuiltError as exc:
        raise IngestError(str(exc)) from exc
    return {"source": "prebuilt", "domain": p.id, "title": p.title, "build": build, "suggested": why,
            "approved": bool(p.approved), "files": [str(f) for f in files], "folder": None}, n


def _prebuilt_target(ontology: dict[str, Any]) -> int | None:
    if ontology["source"] != "prebuilt" or not ontology["build"]:
        return None
    from backend.app.prebuilt import catalog

    return int((catalog.load(ontology["domain"]).manifest.get("build") or {}).get("expected_classes") or 300)


def _suggest_prebuilt(args: argparse.Namespace, mode: str) -> tuple[dict[str, Any], int | None] | None:
    """CHOOSE FOR ME with only the core ontologies: a prebuilt ontology when a
    sample of the documents clearly belongs to its domain (free), with why."""
    if mode != rules.CHOOSE_FOR_ME or not args.core_only or args.no_prebuilt or not args.documents:
        return None
    from backend.app.prebuilt import catalog, detect
    from backend.app.services.ontology_io import iter_documents

    files = list(iter_documents(args.documents))
    for p in catalog.available():
        if not p.approved:  # only one built from a corpus and reviewed is suggested
            continue
        found = detect.check(p, files)
        if found.matches:
            print(f"Suggested: the {p.title}: {found.why}. Start with --no-prebuilt to use only the core ontologies.")
            return _prebuilt(p.id, build=False, why=found.why)
    return None


def _tables(folder: Path | None, not_tables: set[str], txt: bool) -> tuple[int, list[str], list[dict[str, str]]]:
    """(how many tables, their files, the files skipped with the reason)."""
    if folder is None:
        return 0, [], []
    from backend.app.services.structured.discovery import discover_tables

    try:
        found = discover_tables(folder, exclude={Path(p) for p in not_tables}, txt=txt)
    except FileNotFoundError as exc:
        raise IngestError(str(exc)) from exc
    files = [t.rel_path for t in found.tables]
    print(f"Data tables: {len(files)} in {folder}" + (f": {', '.join(files[:20])}" if files else ""))
    if len(files) > 20:
        print(f"  ... and {len(files) - 20} more")
    for name, why in found.skipped:
        print(f"  not a table: {name} ({why})")
    if not found.tables:
        raise IngestError(f"There is no CSV, TSV, JSON or Parquet table in {folder}.")
    return len(found.tables), files, [{"path": n, "reason": w} for n, w in found.skipped][:200]


def _server_limits(config: dict[str, Any]) -> dict[str, Any]:
    """What a graph also used on a server must respect: its quota, and the
    connection pin CHAT there uses (database.pool_size + max_overflow, applied to
    pooled servers such as Supabase)."""
    server, db = config.get("server") or {}, config.get("database") or {}
    return {"quota_mb": float(server.get("quota_mb") or 500), "room_share": float(server.get("room_share", 0.2)),
            "chat_connections": int(db.get("pool_size") or 10) + int(db.get("max_overflow") or 2)}


_QUESTIONS = {
    "where": (
        "--where",
        "Where will this graph be used?\n"
        "  local   this computer only\n"
        "  server  this computer and a server (such as Render with Supabase): the server's quota then limits the "
        "graph, and you publish it there after the run. Set the server up first: Settings -> Ingestion -> "
        "Server (or `ingest server-check`) says what to do and can prepare it",
        ["local", "server"]),
    "ontology_mode": (
        "--ontology-mode",
        "What should happen to the ontology?\n"
        "  keep          use it unchanged\n"
        "  expand-only   add classes the documents need, remove none\n"
        "  prune-expand  also remove classes the documents do not use",
        [rules.KEEP, rules.EXPAND, rules.PRUNE]),
    "corpus": (
        "--corpus",
        "Which documents should new classes come from? All documents are loaded into the graph either way.\n"
        "  full    all of them\n"
        "  subset  a chosen, representative part: cheaper, but a concept found in only one ordinary document can be missed",
        [rules.FULL, rules.SUBSET]),
    "confirm_prune_from_subset": (
        "--confirm-prune-from-subset",
        "Pruning from a subset removes classes that only the other documents need. Do it anyway?", ["yes", "no"]),
}


def _question(name: str, facts: rules.Facts) -> tuple[str, str, list[str]]:
    """(flag, text, options). A prebuilt ontology is used as it is or extended, never pruned."""
    if name == "ontology_mode" and facts.prebuilt:
        return ("--ontology-mode",
                f"How should the {facts.prebuilt} be used?\n"
                "  keep         use it as it is (recommended): no ontology is built, so it costs nothing\n"
                "  expand-only  expand it with my documents: classes they need are added (paid), none removed",
                [rules.KEEP, rules.EXPAND])
    return _QUESTIONS[name]


def _answered(mode: str, facts: rules.Facts, told: rules.Choices, config: dict[str, Any], *,
              listed: bool = False) -> rules.Decisions:
    while True:
        try:
            decisions = rules.decide(mode, facts, told, config)
        except ValueError as exc:
            where = "" if "CHOOSE FOR ME" in str(exc) or facts.prebuilt else "config.yaml, ingestion.ontology_mode: "
            raise IngestError(f"{where}{exc}") from exc
        if not decisions.questions or listed:
            return decisions
        if not sys.stdin.isatty():
            flags = [_QUESTIONS[q][0] for q in decisions.questions]
            raise IngestError("This run needs your decision. Add " + " and ".join(flags) + ", or use --choose-for-me.")
        question = decisions.questions[0]
        _, text, options = _question(question, facts)
        answer = ""
        while answer not in options:
            answer = input(f"\n{text}\n[{' / '.join(options)}] ").strip().lower()
        if question == "where":
            told.where = {"local": rules.LOCAL, "server": rules.SERVER}[answer]
        elif question != "confirm_prune_from_subset":
            setattr(told, question, answer)
        elif answer == "yes":
            told.subset_with_prune_confirmed = True
        else:
            told.corpus = None


def _typed(word: str, what: str) -> None:
    """A write to the server needs the user's own yes: typed in a terminal, never a flag."""
    if not sys.stdin.isatty():
        raise IngestError(f"To {what}, this command needs your own yes, typed in a terminal: run the same command yourself "
                          "(in Claude Code, type it with `!` in front), or use the button on the run page. Nothing was "
                          "written to the server.")
    if input(f"\nType {word} to {what}: ").strip().lower() != word:
        raise IngestError("Not confirmed: nothing was written to the server.")


async def _publish(args: argparse.Namespace, *, source: Path | None = None) -> int:
    from backend.app.ingestion import publishing
    from backend.app.ingestion import server_publish as sp

    control = await Control.open()
    try:
        run = await publishing.graph_run(control, getattr(args, "run", None))
        opts = sp.options_for(run["plan"] if run else None, replace_in_place=args.replace_in_place)
        report = await publishing.dry_run(control, run, opts)
        print(report.text())
        ocre = (report.facts.get("local") or {}).get("ocre_classes", 0)
        others = [r for r in report.refusals if "OCRe" not in r]
        if args.dry_run or others:
            if not args.dry_run:
                print("\nNothing was written to the server.")
            return 0 if args.dry_run else FAILED
        if ocre:
            print(f"\nThis graph has {ocre} OCRe classes, which may not be redistributed. Publish only if this is true: "
                  "\"Only I and people I trust with a private copy can use this deployment, and its token is not shared "
                  "publicly.\"")
            _typed("private", "confirm that")
            opts.private_confirmed = True
        if source:
            _typed("restore", "put the backup's graph back on the server")
        else:
            _typed("publish", "write to the server")
        await publishing.publish(control, run, opts, echo=print, source=source)
        return 0
    finally:
        await control.close()


async def _restore_backup(args: argparse.Namespace) -> int:
    path = args.backup
    if not path.is_file():
        raise IngestError(f"There is no backup file {path}.")
    return await _publish(args, source=path.resolve())


SERVER_STATE = {"no_address": "no address", "bad_address": "address not usable", "transaction_pooler":
                "transaction pooler", "cannot_connect": "can't connect", "password_refused": "password refused",
                "not_encrypted": "not encrypted", "missing_extensions": "missing extensions",
                "not_migrated": "not prepared", "older": "older migration", "newer": "newer migration", "ok": "OK"}


def _print_server(state: dict[str, Any]) -> None:
    print(f"Server: {SERVER_STATE[state['state']]}")
    if state.get("documents") is not None:
        print(f"  {state['documents']:,} documents in its graph")
    if state.get("extensions"):
        print("  extensions: " + ", ".join(f"{k} in schema {v}" for k, v in state["extensions"].items()))
    print(f"  {state['fix']}")


async def _server_check(args: argparse.Namespace) -> int:
    from backend.app.ingestion import server_publish as sp

    state = await sp.check_server()
    _print_server(state)
    return 0 if state["state"] == "ok" else FAILED


async def _prepare_server(args: argparse.Namespace) -> int:
    from backend.app.ingestion import server_publish as sp

    state = await sp.check_server()
    _print_server(state)
    if state["state"] not in ("not_migrated", "older"):
        return 0 if state["state"] == "ok" else FAILED
    _typed("prepare", "create or migrate YEGI's tables on the server")
    _print_server(await sp.prepare_server(say=print))
    return 0


async def _server_rollback(args: argparse.Namespace) -> int:
    from backend.app.ingestion import publishing

    control = await Control.open()
    try:
        run = await publishing.graph_run(control, None)
        _typed("rollback", "switch CHAT on the server back to its earlier graph")
        await publishing.roll_back(control, run, echo=print)
        return 0
    finally:
        await control.close()


def _yes(question: str) -> bool:
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def _show_files(items: list[dict[str, Any]], figures: dict[str, int], sample: dict[str, Any]) -> None:
    if not items:
        return
    low, high = figures["tokens_low"], figures["tokens_high"]
    tokens = f"{low:,}" if low == high else f"{low:,} to {high:,}"
    if sample and not sample["all"]:
        margins = ", ".join(f"{k} +/-{v}%" for k, v in sorted(sample["margin_percent"].items()) if v is not None)
        print(f"Documents: {figures['documents']} listed; {sample['files']} of them read "
              f"({sample['megabytes']} MB in {sample['seconds']} s), the rest estimated ({margins}).")
        print(f"  About {tokens} tokens. Files that cannot be read are found while they are loaded, and left out.")
    else:
        print(f"Documents: {figures['documents']} can be read, about {tokens} tokens.")
    rest = [i for i in items if i["status"] != "eligible"]
    for i in rest[:20]:
        print(f"  not used: {i['path']} ({i['reason']})")
    if len(rest) > 20:
        kinds = Counter("." + i["kind"] if i["status"] == "unsupported" else i["status"] for i in rest[20:])
        print(f"  ... and {len(rest) - 20} more: " + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())))


def _lowest(plan: dict[str, Any]) -> dict[str, Any] | None:
    """The lowest spending limit that lets every step send its largest request
    (estimates.lowest_limit), with why; None when nothing is known."""
    e = plan.get("estimate") or {}
    if not e.get("largest_request"):
        return None
    need, worst = estimates.lowest_limit(e)
    big = worst or max(e["largest_request"].values(), key=lambda v: v["usd"])
    return {"usd": need, "why": f"one {big['task']} request ({big['model']}) reserves ${big['usd']:.2f} before it "
                                "is sent, on top of what the run is expected to have spent by then"}


def _stage_limits() -> dict[str, float]:
    """The limits of single steps the run will use (Settings, or this run's own)."""
    return {k: float(v) for k, v in (settings_for_runs().get("stage_limits_usd") or {}).items()}


def _review_lines(plan: dict[str, Any], names: list[str]) -> list[str]:
    """Which reviews the run stops at: the engine's rule (Engine._passes_alone)."""
    reviews = [n for n in names if n.startswith("review-")]
    alone = [n for n in reviews if plan.get("accept_ontologies") and plan["mode"] == rules.CHOOSE_FOR_ME
             and n in ONTOLOGY_REVIEWS]
    out = []
    if waits := [n for n in reviews if n not in alone]:
        out.append("Reviews: the run stops and waits for you at " + ", ".join(waits) + " (also with CHOOSE FOR ME).")
    if alone:
        out.append("Passed without you (--accept-ontologies; the run log says so): " + ", ".join(alone) + ".")
    return out


def _show_plan(plan: dict[str, Any], decisions: rules.Decisions, names: list[str], no_copy: str | None) -> None:
    print("\nChoices:")
    for d in decisions.record:
        print(f"  {d['choice'].replace('_', ' ')}: {d['value']} ({d['source']}: {d['why']})")
    if plan["data_tables"]:
        print(f"  data tables: {plan['data_tables']}")
    print("Steps: " + ", ".join(n for n in names if not n.startswith("test: ")))
    for line in _review_lines(plan, names):
        print(line)
    if no_copy:
        print(f"CHAT will be stopped while the graph is written: {no_copy}, so there can be no working copy, "
              "no separate test and no rollback.")
    for w in decisions.warnings:
        print(f"Note: {w}")
    for line in estimates.lines(plan["estimate"], plan["max_cost_usd"], _stage_limits()):
        print(line)
    if plan.get("concurrency"):
        print("Requests at a time (from your account's rate limits at 70% and this machine; raised while the "
              "provider's replies show room, lowered only near the limit or on a 429):")
        for line in concurrency.lines(plan["concurrency"]["values"], get_settings().models_config.get("tasks") or {}):
            print(line)
        for model, why in (plan["concurrency"].get("not_measured") or {}).items():
            print(f"  limits not read: {model} ({why}); starts at 1 and rises from the provider's replies")


# --- the other actions ------------------------------------------------------

async def _work(control: Control, run_id: str) -> int:
    engine = Engine(control, await control.run(run_id))

    def stop(*_: Any) -> None:
        if engine.request:  # the second time
            raise KeyboardInterrupt
        print("\n[ingest] stopping after the replies being written; press Ctrl-C again to stop at once", flush=True)
        engine.request = "pause"

    before = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        status = await engine.work()
    finally:
        for s, handler in before.items():
            signal.signal(s, handler)
    print(f"\nRun {run_id}: {status}")
    if status.startswith("completed"):
        _show_statistics(engine.state)
    return 0 if status.startswith("completed") else FAILED if status == "failed" else NEEDS_USER


def _show_statistics(state: dict[str, Any]) -> None:
    if state.get("statistics"):
        print("Statistics of the graph:")
        for line in statistics_lines(state["statistics"]):
            print(f"  {line}")


async def _with_run(args: argparse.Namespace, use: Any) -> int:
    control = await Control.open()
    try:
        run_id = args.run
        if run_id is None:
            row = await control.one(
                "SELECT id FROM runs WHERE graph_database = :g AND finished_at IS NULL",
                g=databases.name_of(get_settings().database_url))
            if row is None:
                raise IngestError("No run of this database is unfinished.")
            run_id = row["id"]
        return await use(control, await control.run(run_id))
    finally:
        await control.close()


def _unfinished(run: dict[str, Any]) -> None:
    if run["finished_at"]:
        raise IngestError(f"Run {run['id']} is {run['status']}.")


async def _resume(args: argparse.Namespace) -> int:
    async def use(control: Control, run: dict[str, Any]) -> int:
        _unfinished(run)
        if args.redo_prebuilt and (run["status"] != "awaiting user" or run["leased"]
                                   or (run["problem"] or {}).get("stage") != "review-prebuilt"):
            raise IngestError(f"Run {run['id']} is not waiting at review-prebuilt ({run['status']}).")
        own = Path(run["folder"]) / "models.yaml"  # the models the run started with
        models = (yaml.safe_load(own.read_text(encoding="utf-8")) or {}) if own.exists() else \
            get_settings().models_config
        await keys.require(models, get_settings(), resuming=True)
        plan = run["plan"]
        if args.max_cost_usd is not None:
            plan["max_cost_usd"] = args.max_cost_usd
        if args.no_cost_limit:
            plan["max_cost_usd"] = None
        if args.removed_class:
            plan["removed_classes"] = args.removed_class
        if args.accept_folder:
            for kind, mark in (plan.get("sources") or {}).items():
                folder = Path(plan[kind])
                new = inputs.accept_folder(folder, mark)
                if new["device"] != mark["device"]:
                    plan["sources"][kind] = new
                    await control.event(run["id"], "decision", f"the {kind} folder {folder} was accepted on another "
                                                               "device: the files it is recognised by are the same")
        await control.update(run["id"], plan=plan)
        if args.redo_prebuilt:
            for name in PREBUILT_STEPS[:PREBUILT_STEPS.index("review-prebuilt") + 1]:
                await control.end_stage(run["id"], name, "pending")
            await control.event(run["id"], "decision", "the prebuilt ontology's filter, descriptions and checks run "
                                                       "again from the saved expansion")
        return await _work(control, run["id"])

    return await _with_run(args, use)


async def _pause(args: argparse.Namespace) -> int:
    async def use(control: Control, run: dict[str, Any]) -> int:
        if not run["leased"]:
            raise IngestError(f"Run {run['id']} is not being worked on ({run['status']}).")
        await control.update(run["id"], request="pause")
        print("The run stops after the replies being written.")
        return 0

    return await _with_run(args, use)


async def _cancel(args: argparse.Namespace) -> int:
    async def use(control: Control, run: dict[str, Any]) -> int:
        _unfinished(run)
        await cancel(control, run)
        return 0

    return await _with_run(args, use)


async def _resolve(args: argparse.Namespace) -> int:
    async def use(control: Control, run: dict[str, Any]) -> int:
        if run["leased"]:
            raise IngestError("The run is being worked on. Pause it first.")
        await control.close_open_charges(run["id"])
        open_ones = await control.all("SELECT * FROM charges WHERE run_id = :r AND state = 'uncertain' ORDER BY id", r=run["id"])
        if not open_ones:
            print("Every request of this run has a known cost.")
            return 0
        if not args.charged and not args.not_charged:
            print(f"{len(open_ones)} requests were sent and no complete reply came. The provider may have billed them. Look at your "
                  "usage there for these times, then run this again with --charged or --not-charged.")
            for c in open_ones[:20]:
                print(f"  {c['reserved_at']:%Y-%m-%d %H:%M:%S %Z}  {c['provider']} {c['model']}  {c['stage']} ({c['task']}), "
                      + ("unknown cost" if c["reserved_usd"] is None else f"at most ${c['reserved_usd']:.4f}"))
            if len(open_ones) > 20:
                print(f"  ... and {len(open_ones) - 20} more")
            return 0
        n, usd = await control.resolve(run["id"], charged=args.charged)
        said = f"{n} requests, {'unknown cost' if usd is None else f'${usd:.2f}'}, {'counted as spent' if args.charged else 'released'}"
        await control.event(run["id"], "budget", said)
        return 0

    return await _with_run(args, use)


async def _rollback(args: argparse.Namespace) -> int:
    async def use(control: Control, run: dict[str, Any]) -> int:
        kept = await roll_back(control, run)
        print(f"CHAT uses the earlier graph again. The replaced one is kept as {kept} until the next run.")
        return 0

    return await _with_run(args, use)


async def _preview_again(args: argparse.Namespace) -> int:
    async def use(control: Control, run: dict[str, Any]) -> int:
        _unfinished(run)
        done = {s["name"]: s["status"] for s in await control.stages(run["id"])}
        if done.get("review-subset") in (None, "completed"):
            raise IngestError("This run has no subset waiting for approval.")
        await control.update(run["id"], plan=run["plan"] | {"outlier_sigma": args.outlier_sigma})
        await control.end_stage(run["id"], "preview-subset", "pending")
        return await _work(control, run["id"])

    return await _with_run(args, use)


def _who(args: argparse.Namespace) -> str:
    """Who gave an approval, as the run log says it. Only what is known is said:
    the user, when the command came from the browser or from a real terminal."""
    return {"browser": "the user, in the browser",
            "claude-code": "Claude Code, for the user",
            "terminal": "the user, in a terminal"}.get(
        cli_skill.came_from(args), "a command without a terminal (a script; not known who)")


async def _approve(args: argparse.Namespace) -> int:
    async def use(control: Control, run: dict[str, Any]) -> int:
        problem = run["problem"] or {}
        if run["leased"] and "gpu_wait_until" in problem:  # the session waits with the GPU
            return await _approve_while_waiting(control, run, args)
        if run["status"] != "awaiting user":
            raise IngestError(f"Run {run['id']} is not waiting for an approval ({run['status']}).")
        stage = problem["stage"]
        if problem["kind"] == "gpu":
            return await _approve_gpu(control, run, args)
        if problem["kind"] == "pause":
            await control.approve(run["id"], stage, "pause", by=_who(args))
            return await _work(control, run["id"])
        await _review_edits(control, run, stage, args.apply_edits)
        engine = Engine(control, await control.run(run["id"]))
        await control.approve(run["id"], stage, engine.subject_of(stage)[0], by=_who(args))
        return await _work(control, run["id"])

    return await _with_run(args, use)


async def _reject_test(args: argparse.Namespace) -> int:
    async def use(control: Control, run: dict[str, Any]) -> int:
        problem = run["problem"] or {}
        if run["status"] != "awaiting user" or problem.get("stage") != "review-test" or run["leased"]:
            raise IngestError(f"Run {run['id']} is not waiting for the review of its test ({run['status']}).")
        await control.approve(run["id"], "review-test", "test", by=_who(args), decision="rejected")
        await control.update(run["id"], state={"retest": "you rejected its results"})
        return await _work(control, run["id"])

    return await _with_run(args, use)


async def _approve_while_waiting(control: Control, run: dict[str, Any], args: argparse.Namespace) -> int:
    stage = run["problem"]["stage"]
    await _review_edits(control, run, stage, args.apply_edits)
    subject = Engine(control, run).subject_of(stage)[0]
    # The waiting session claims the same row when its time is up: one of the two wins.
    won = await control.one("UPDATE runs SET problem = problem - 'gpu_wait_until' WHERE id = :r "
                            "AND problem ? 'gpu_wait_until' RETURNING id", r=run["id"])
    await control.approve(run["id"], stage, subject, by=_who(args))
    print("Approved. The running session continues with the GPU." if won else
          f"Approved, but the GPU was just released. Continue with `ingest resume {run['id']}` when that session ends.")
    return 0


async def _approve_gpu(control: Control, run: dict[str, Any], args: argparse.Namespace) -> int:
    """The terms are read again now, at the provider's rate now."""
    import yaml

    from backend.app.gpu import registry
    from backend.app.gpu.providers import GpuError
    from backend.app.gpu.rentals import Rentals, terms_lines
    from backend.app.ingestion.gpu_steps import GpuSteps

    engine = Engine(control, run)
    config = yaml.safe_load((engine.folder / "config.yaml").read_text(encoding="utf-8")) or {}
    steps = GpuSteps(engine, config, registry.providers())
    steps.pending = [s["name"] for s in await control.stages(run["id"])
                     if s["status"] not in ("completed", "completed with warnings", "skipped")]
    try:
        t = await steps.offer_terms(hours=args.gpu_hours, skip=run["problem"].get("skip"), unprotected=args.unprotected)
    except GpuError as exc:
        raise IngestError(str(exc)) from exc
    print("\n".join(terms_lines(t)))
    if sys.stdin.isatty() and not _yes("\nRent this GPU?"):
        return NEEDS_USER
    await Rentals(control, {}).approve(run["id"], t, by=_who(args))
    return await _work(control, run["id"])


async def _review_edits(control: Control, run: dict[str, Any], stage: str, confirmed: bool) -> None:
    """The edits of a review, checked before it is approved. A refusal is also kept
    in the run's log, so it can be seen afterwards ("Approve refused: ...")."""
    try:
        if stage.endswith("ontology") or stage == "review-table-classes":
            await _apply_edits(control, run, confirmed)
        if stage == "review-table-metadata":
            await _check_table_edits(control, run, confirmed)
    except IngestError as exc:
        await control.event(run["id"], "refused", f"Approve refused: {exc}", stage=stage)
        raise


async def _apply_edits(control: Control, run: dict[str, Any], confirmed: bool) -> None:
    from backend.app.services.folder_io import read_merged_json
    from backend.app.services.ontology_edits import apply_changes, apply_edits, find_edits

    folder = Path(run["state"]["ontology"])
    if not (changes := find_edits(folder)):
        return
    apply_changes(read_merged_json(folder), changes)  # stops when something cannot be applied
    print(f"Changes found in {folder / 'merged.owl'}:")
    for line in changes.lines():
        print(f"  {line}")
    if not confirmed and not (sys.stdin.isatty() and _yes("\nApply them?")):
        raise IngestError("Nothing was approved. Check the list, then approve again with --apply-edits.")
    new = apply_edits(folder, folder.parent, changes)
    await control.update(run["id"], state={"ontology": str(new)})
    await control.event(run["id"], "edits", f"your changes are in {new}", details={"changes": changes.lines()})


async def _check_table_edits(control: Control, run: dict[str, Any], confirmed: bool) -> None:
    """Changed table metadata files: listed, then checked by a dry run against the
    run's working database (every query spec compiled and EXPLAINed). Used only
    when confirmed; the apply step then imports them."""
    from backend.app.ingestion.stages import TABLE_METADATA, changed_table_metadata

    folder = Path(run["folder"])
    changed = changed_table_metadata(folder, run["state"].get("table_metadata") or {})
    if not changed:
        await control.update(run["id"], state={"table_metadata_apply": False})
        return
    print(f"Changed in {folder / TABLE_METADATA}: {', '.join(changed)}")
    if not confirmed and not (sys.stdin.isatty() and _yes("\nCheck and apply them?")):
        raise IngestError("Nothing was approved. Check the changes, then approve again with --apply-edits "
                          "(or undo them).")
    engine = Engine(control, run)
    env = os.environ | {"DATABASE_URL": engine.work_dsn, "APP_CONFIG_PATH": str(folder / "config.yaml"),
                        "MODELS_CONFIG_PATH": str(folder / "models.yaml"), "PYTHONUTF8": "1"}
    done = await asyncio.to_thread(subprocess.run, [
        sys.executable, "-m", "backend.app.cli", "table-metadata-import", "--dry-run",
        *[str(folder / TABLE_METADATA / name) for name in changed]],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    said = (done.stdout + done.stderr).strip()
    if done.returncode != 0:
        errors = [line.strip() for line in said.splitlines() if "NOT applied" in line or line.startswith("    ")]
        raise IngestError("The changes were not approved: they do not check out.\n" + "\n".join(errors[-40:] or [said[-2000:]]))
    await control.update(run["id"], state={"table_metadata_apply": True})
    await control.event(run["id"], "edits", f"your changes to {len(changed)} tables are checked; they are applied next",
                        details={"files": changed})


async def _status(args: argparse.Namespace) -> int:
    control = await Control.open()
    try:
        if args.run is None:
            runs = await control.all("SELECT id, status, mode, graph_database, created_at FROM runs ORDER BY created_at DESC LIMIT 20")
            for r in runs:
                print(f"{r['id']}  {r['status']:<24} {r['mode']:<14} {r['graph_database']}  {r['created_at']:%Y-%m-%d %H:%M}")
            if not runs:
                print("No runs yet. Start one with `ingest start`.")
            await _show_gpus(control, None)
            return 0
        run = await control.run(args.run)
        working = " (being worked on)" if run["leased"] else ""
        if run["status"] == "running" and not run["leased"]:
            working = " (its program was stopped; continue with `ingest resume`)"
        print(f"Run {run['id']}: {run['status']}{working}\nFolder: {run['folder']}")
        if ontology := (run["state"] or {}).get("ontology"):
            print(f"Ontology: {ontology} (open its merged.owl in Protégé; see `ingest ontology-file`)")
        if run["problem"]:
            print(run["problem"]["message"])
            if run["problem"].get("log"):
                print(f"Log: {run['problem']['log']}")
        for s in await control.stages(run["id"]):
            said = (s["problem"] or s["result"] or {}).get("message", "")
            print(f"  {s['status']:<24} {s['name']:<28} {_took(s):>9}  {said}")
        _show_statistics(run["state"])
        await _show_gpus(control, run["id"])
        await _show_money(control, run)
        return 0
    finally:
        await control.close()


def _took(stage: dict) -> str:
    """Wall time of a step's last attempt: "12 m 05 s"; blank before it starts."""
    start, end = stage.get("started_at"), stage.get("finished_at")
    if start is None:
        return ""
    if end is None:
        end = datetime.now(start.tzinfo)
    seconds = max(0, int((end - start).total_seconds()))
    return f"{seconds // 60} m {seconds % 60:02d} s" if seconds >= 60 else f"{seconds} s"


async def _show_gpus(control: Control, run_id: str | None) -> None:
    """Rented GPUs: those that may be billing first, with how to stop them by hand."""
    from backend.app.gpu.rentals import OPEN, Rentals, manual_stop

    rent = Rentals(control, {})
    rows = await rent.rows(run_id, states=(*OPEN, "stopped") if run_id else OPEN)
    for g in rows:
        o = g["offer"]
        if g["state"] in OPEN:
            print(f"GPU {g['state'].upper()} (run {g['run_id']}): {o['label']} from {g['provider']}, "
                  f"${o['usd_per_hour']:.2f}/h, ${rent.cost_so_far(g):.2f} so far, stopped by "
                  f"{g['deadline']:%Y-%m-%d %H:%M %Z} at the latest. Release it with `ingest pause {g['run_id']}`.")
            if g["state"] == "stopping":
                print("  " + manual_stop(g["provider"], g["provider_id"], g["tag"]))
        else:
            print(f"GPU stopped: {o['label']} from {g['provider']}, ${g['usd'] or 0:.2f}" + (f" ({g['note']})" if g["note"] else ""))


async def _show_money(control: Control, run: dict[str, Any]) -> None:
    b, e = await control.budget(run["id"]), run["plan"].get("estimate")
    print(f"Spent: {cost_text(cost_figures(b, e))}" + (f" of at most ${b['cap']:.2f}" if b["cap"] is not None else ", no limit")
          + (f"; estimated ${e['expected']:.2f} (${e['low']:.2f} to ${e['high']:.2f})" if e else ""))
    if b["held"] - b["uncertain"] > 1e-9:
        print(f"Reserved for requests being answered: ${b['held'] - b['uncertain']:.2f}")
    if n := b["uncertain_calls"]:
        most = f"up to ${b['uncertain']:.2f}" if b["uncertain"] else "unknown cost"
        print(f"Uncertain: {n} request{'s' if n > 1 else ''} without a complete reply, {most}; see `ingest resolve {run['id']}`.")
    rows = await control.all(
        "SELECT stage, model, sum(calls) AS calls, sum(usd) AS usd, bool_or(usd IS NULL) AS unknown FROM charges "
        "WHERE run_id = :r AND state = 'settled' GROUP BY stage, model ORDER BY bool_or(usd IS NULL) DESC, sum(usd) DESC", r=run["id"])
    for s in rows[:15]:
        usd = "unknown cost" if s["unknown"] else "on the GPU" if is_rented(s["model"]) else f"${s['usd']:.4f}"
        print(f"  {usd}  {s['stage']}  {s['model']} ({s['calls']} calls)")
