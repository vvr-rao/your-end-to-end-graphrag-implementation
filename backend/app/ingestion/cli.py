"""`cli ingest ...`: start a run, look at it, approve a review, continue, undo."""
from __future__ import annotations

import argparse
import asyncio
import shutil
import signal
import sys
from pathlib import Path
from typing import Any

from backend.app.core.config import REPO_ROOT, app_config_path, config_file, get_settings, models_config_path
from backend.app.ingestion import databases, inputs, rules
from backend.app.ingestion.control import Control, IngestError, LeaseLost, new_run_id
from backend.app.ingestion.engine import Engine, cancel, roll_back, settings_for_runs
from backend.app.ingestion.stages import classes_in, stage_names, statistics_lines

NEEDS_USER, FAILED = 3, 1


def add_parser(sub: Any) -> None:
    p = sub.add_parser("ingest", help="Run the whole pipeline: ontology, documents and tables, with checks, "
                                      "resuming, and CHAT on the old graph until the new one is ready.")
    actions = p.add_subparsers(dest="action", required=True)

    s = actions.add_parser("start", help="Plan and start a run.")
    s.add_argument("--documents", type=Path, help="Folder with .pdf and .txt files (subfolders included).")
    s.add_argument("--structured-data", type=Path, help="Folder with data tables (CSV, TSV, JSON, Parquet).")
    o = s.add_mutually_exclusive_group(required=True)
    o.add_argument("--ontology", action="append", type=Path, help="Your ontology file, merged with the core ontologies. Repeatable.")
    o.add_argument("--core-only", action="store_true", help="Only the core ontologies.")
    o.add_argument("--ontology-folder", type=Path, help="An ontology folder you have already reviewed.")
    o.add_argument("--current-ontology", action="store_true", help="The ontology already in the graph, unchanged.")
    s.add_argument("--choose-for-me", action="store_true",
                   help="Let the rules decide what you do not say. Needs --max-cost-usd. Without it every choice is asked.")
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
    s.add_argument("--max-cost-usd", type=float, help="Pause when this much is spent. PDF table reading is not counted yet.")
    s.add_argument("--accept-ontologies", action="store_true",
                   help="With --choose-for-me: continue without your review of the ontology.")
    s.add_argument("--skip-unreadable", action="store_true", help="Start although many files cannot be read.")
    s.add_argument("--output-dir", type=Path, default=Path("output_ontologies"))
    s.add_argument("--dry-run", action="store_true", help="Show the plan and stop. Nothing is paid for or stored.")
    s.add_argument("--yes", action="store_true", help="Do not ask before starting.")

    for name, text in (("status", "List the runs, or show one."), ("resume", "Continue a paused, stopped or failed run."),
                       ("approve", "Approve what a run is waiting for, and continue it."),
                       ("preview-again", "Choose the subset again with another --outlier-sigma."),
                       ("pause", "Stop a run after the replies being written."),
                       ("cancel", "End a run and remove its working copy. The live graph stays."),
                       ("rollback", "Give CHAT the graph from before the newest run.")):
        a = actions.add_parser(name, help=text)
        a.add_argument("run", nargs="?" if name != "rollback" else None,
                       help="Run id; without it, the unfinished run." if name != "rollback" else "Run id.")
        if name == "resume":
            a.add_argument("--max-cost-usd", type=float)
            a.add_argument("--removed-class", action="append", metavar="ADDRESS=CHOICE",
                           help="What to do with a class that is in use but no longer in the ontology; see db-init --help.")
        if name == "approve":
            a.add_argument("--apply-edits", action="store_true", help="Apply the changes made in Protégé after listing them.")
        if name == "preview-again":
            a.add_argument("--outlier-sigma", type=float, required=True)
    p.set_defaults(func=run_command)


def run_command(args: argparse.Namespace) -> int:
    action = {"start": _start, "status": _status, "resume": _resume, "approve": _approve, "pause": _pause,
              "preview-again": _preview_again, "cancel": _cancel, "rollback": _rollback}[args.action]
    try:
        return asyncio.run(action(args))
    except IngestError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return FAILED
    except LeaseLost:
        print("\nAnother program has taken this run over, or the control database was lost. This one stopped.", file=sys.stderr)
        return FAILED


# --- start ------------------------------------------------------------------

async def _start(args: argparse.Namespace) -> int:
    if not args.documents and not args.structured_data:
        raise IngestError("Give --documents, --structured-data or both.")
    mode = rules.CHOOSE_FOR_ME if args.choose_for_me else rules.GUIDED
    if mode == rules.CHOOSE_FOR_ME and args.max_cost_usd is None and not args.dry_run:
        raise IngestError("--choose-for-me needs --max-cost-usd: it is what you authorize the run to spend.")
    settings = get_settings()
    config = settings.app_config
    _check_models(settings)
    await _check_conversations(settings)

    items = inputs.scan(args.documents) if args.documents else []
    figures = inputs.totals(items)
    _show_files(items, figures)
    bad = figures["unreadable"]
    if args.documents and not figures["documents"]:
        raise IngestError(f"There is no readable .pdf or .txt file in {args.documents}.")
    if bad > 0.2 * (bad + figures["documents"]) and not args.skip_unreadable:
        raise IngestError(f"{bad} of {bad + figures['documents']} files cannot be read. Correct them, or start with "
                          "--skip-unreadable.")
    tables = _tables(args.structured_data)
    ontology, classes = _ontology(args)
    quota = settings_for_runs().get("database_quota_gb")
    facts = rules.Facts(documents=figures["documents"], tokens_high=figures["tokens_high"], pdfs=figures["pdfs"],
                        tables=tables, source_classes=classes, quota_bytes=int(quota * 10**9) if quota else None,
                        financial=args.financial)
    told = rules.Choices(ontology_mode=rules.KEEP if args.current_ontology else args.ontology_mode, corpus=args.corpus,
                         pdf_tables=args.tables, subset_with_prune_confirmed=args.confirm_prune_from_subset)
    decisions = _answered(mode, facts, told, config)

    live = settings.database_url
    reason = await databases.cannot_copy(live)
    run_id = new_run_id()
    databases.names(databases.name_of(live), run_id)  # too long a name is refused here
    few = int(settings_for_runs().get("test_documents", 5))
    plan = {
        "mode": mode, "documents": str(args.documents.resolve()) if args.documents else None,
        "tables": str(args.structured_data.resolve()) if args.structured_data else None,
        "files": [i["path"] for i in items if i["status"] == "eligible"], "figures": figures, "data_tables": tables,
        "ontology": ontology, **decisions.values, "decisions": decisions.record, "outlier_sigma": args.outlier_sigma,
        "quota_bytes": facts.quota_bytes, "limits": config.get("choose_for_me") or {},
        "copy_database": reason is None, "test_run": figures["documents"] > few or tables > 1,
        "test_documents": few, "batch_size": int(settings_for_runs().get("batch_size", 100)),
        "testset": str(args.testset.resolve()) if args.testset else None, "max_cost_usd": args.max_cost_usd,
        "accept_ontologies": args.accept_ontologies, "output": str((args.output_dir / f"run-{run_id}").resolve())}
    names = stage_names(plan)
    _show_plan(plan, decisions, names, reason)
    if args.dry_run:
        return 0
    if not args.yes and sys.stdin.isatty() and not _yes("\nStart this run?"):
        return 0

    folder = (REPO_ROOT / (settings_for_runs().get("runs_dir") or ".runs/ingest") / run_id).resolve()
    folder.mkdir(parents=True)
    # Settings changed while the run is going do not affect it.
    shutil.copyfile(config_file(app_config_path()), folder / "config.yaml")
    shutil.copyfile(config_file(models_config_path()), folder / "models.yaml")
    control = await Control.open()
    try:
        await control.create(run_id, graph=databases.name_of(live), folder=folder, plan=plan,
                             config={"app": config, "models": settings.models_config},
                             state={"ontology": ontology["folder"]} if ontology["folder"] else {}, stages=names, items=items)
        return await _work(control, run_id)
    finally:
        await control.close()


def _check_models(settings: Any) -> None:
    tasks = settings.models_config.get("tasks") or {}
    waiting = sorted(t for t, spec in tasks.items() if "__DEEPINFRA_FLASH_MODEL__" in str(spec.get("model")))
    if waiting:
        raise IngestError("This preset needs a rented GPU for " + ", ".join(waiting) + ". Start one with "
                          "scripts/gpu_provision.py up, then start this run. (Renting from here is not built yet.)")
    keys = {"openai": "openai_api_key", "groq": "groq_api_key", "anthropic": "anthropic_api_key",
            "deepinfra": "deepinfra_api_key", "modal": "modal_llm_base_url"}
    missing = sorted({keys[p].upper() for spec in tasks.values()
                      if (p := spec.get("provider")) in keys and not getattr(settings, keys[p])})
    if missing:
        raise IngestError(f"The selected preset needs {', '.join(missing)} in .env.")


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
    for f in args.ontology or []:
        if not f.is_file():
            raise IngestError(f"There is no ontology file {f}.")
    return {"source": "files", "files": [str(f.resolve()) for f in args.ontology or []], "folder": None}, None


def _tables(folder: Path | None) -> int:
    if folder is None:
        return 0
    from backend.app.services.structured.discovery import discover_tables

    try:
        found = discover_tables(folder)
    except FileNotFoundError as exc:
        raise IngestError(str(exc)) from exc
    for name, why in found.skipped:
        print(f"  not used: {name} ({why})")
    if not found.tables:
        raise IngestError(f"There is no CSV, TSV, JSON or Parquet table in {folder}.")
    return len(found.tables)


_QUESTIONS = {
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


def _answered(mode: str, facts: rules.Facts, told: rules.Choices, config: dict[str, Any]) -> rules.Decisions:
    while True:
        try:
            decisions = rules.decide(mode, facts, told, config)
        except ValueError as exc:
            raise IngestError(f"config.yaml, ingestion.ontology_mode: {exc}") from exc
        if not decisions.questions:
            return decisions
        if not sys.stdin.isatty():
            flags = [_QUESTIONS[q][0] for q in decisions.questions]
            raise IngestError("This run needs your decision. Add " + " and ".join(flags) + ", or use --choose-for-me.")
        question = decisions.questions[0]
        _, text, options = _QUESTIONS[question]
        answer = ""
        while answer not in options:
            answer = input(f"\n{text}\n[{' / '.join(options)}] ").strip().lower()
        if question != "confirm_prune_from_subset":
            setattr(told, question, answer)
        elif answer == "yes":
            told.subset_with_prune_confirmed = True
        else:
            told.corpus = None


def _yes(question: str) -> bool:
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def _show_files(items: list[dict[str, Any]], figures: dict[str, int]) -> None:
    if not items:
        return
    low, high = figures["tokens_low"], figures["tokens_high"]
    tokens = f"{low:,}" if low == high else f"{low:,} to {high:,}"
    print(f"Documents: {figures['documents']} can be read, about {tokens} tokens.")
    rest = [i for i in items if i["status"] != "eligible"]
    for i in rest[:20]:
        print(f"  not used: {i['path']} ({i['reason']})")
    if len(rest) > 20:
        print(f"  ... and {len(rest) - 20} more")


def _show_plan(plan: dict[str, Any], decisions: rules.Decisions, names: list[str], no_copy: str | None) -> None:
    print("\nChoices:")
    for d in decisions.record:
        print(f"  {d['choice'].replace('_', ' ')}: {d['value']} ({d['source']}: {d['why']})")
    if plan["data_tables"]:
        print(f"  data tables: {plan['data_tables']}")
    print("Steps: " + ", ".join(n for n in names if not n.startswith("test: ")))
    if no_copy:
        print(f"CHAT will be stopped while the graph is written: {no_copy}, so there can be no working copy, "
              "no separate test and no rollback.")
    for w in decisions.warnings:
        print(f"Note: {w}")
    print("The cost is not estimated yet. " + (f"The run pauses at ${plan['max_cost_usd']:.2f}."
                                              if plan["max_cost_usd"] is not None else "There is no spending limit."))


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
        plan = run["plan"]
        if args.max_cost_usd is not None:
            plan["max_cost_usd"] = args.max_cost_usd
        if args.removed_class:
            plan["removed_classes"] = args.removed_class
        await control.update(run["id"], plan=plan)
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


async def _approve(args: argparse.Namespace) -> int:
    async def use(control: Control, run: dict[str, Any]) -> int:
        problem = run["problem"] or {}
        if run["status"] != "awaiting user":
            raise IngestError(f"Run {run['id']} is not waiting for an approval ({run['status']}).")
        stage = problem["stage"]
        if problem["kind"] == "pause":
            await control.approve(run["id"], stage, "pause", by="the user")
            return await _work(control, run["id"])
        if stage.endswith("ontology") or stage == "review-table-classes":
            await _apply_edits(control, run, args.apply_edits)
        engine = Engine(control, await control.run(run["id"]))
        await control.approve(run["id"], stage, engine.subject_of(stage)[0], by="the user")
        return await _work(control, run["id"])

    return await _with_run(args, use)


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


async def _status(args: argparse.Namespace) -> int:
    control = await Control.open()
    try:
        if args.run is None:
            runs = await control.all("SELECT id, status, mode, graph_database, created_at FROM runs ORDER BY created_at DESC LIMIT 20")
            for r in runs:
                print(f"{r['id']}  {r['status']:<24} {r['mode']:<14} {r['graph_database']}  {r['created_at']:%Y-%m-%d %H:%M}")
            if not runs:
                print("No runs yet. Start one with `ingest start`.")
            return 0
        run = await control.run(args.run)
        working = " (being worked on)" if run["leased"] else ""
        if run["status"] == "running" and not run["leased"]:
            working = " (its program was stopped; continue with `ingest resume`)"
        print(f"Run {run['id']}: {run['status']}{working}\nFolder: {run['folder']}")
        if run["problem"]:
            print(run["problem"]["message"])
            if run["problem"].get("log"):
                print(f"Log: {run['problem']['log']}")
        for s in await control.stages(run["id"]):
            said = (s["problem"] or s["result"] or {}).get("message", "")
            print(f"  {s['status']:<24} {s['name']:<28} {said}")
        _show_statistics(run["state"])
        spent = await control.all("SELECT * FROM spending WHERE run_id = :r AND usd > 0 ORDER BY usd DESC", r=run["id"])
        if spent:
            print(f"Spent: ${sum(s['usd'] for s in spent):.2f}")
            for s in spent[:10]:
                print(f"  ${s['usd']:.4f}  {s['stage']}  {s['model']} ({s['calls']} calls)")
        return 0
    finally:
        await control.close()
