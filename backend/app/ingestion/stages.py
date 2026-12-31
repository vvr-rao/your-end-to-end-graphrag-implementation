"""The steps of a run, in order: the command each one starts, and how to tell
from its results, not from its exit code alone, that it worked.

A check needs positive evidence. "Nothing added" counts as success only when the
command says what it looked at and why nothing was to be added.
"""
from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from backend.app.core.files import atomic_write_json
from backend.app.ingestion.control import cost_text
from backend.app.ingestion.databases import connect
from backend.app.ingestion.rules import EXPAND, FULL, KEEP, SUBSET, Facts, large_ontology
from backend.app.services.core_ontologies import CORE

MAX_FILES_FAILED = 0.2
MAX_CHUNKS_FAILED = 0.1
NO_CAP = "1000000"  # the engine watches the run's total; a stage's own default would stop a large run


@dataclass
class Context:
    """What a stage may use. `state` is what earlier stages left for later ones."""
    plan: dict[str, Any]
    state: dict[str, Any]
    output: Path  # ontology folders of this run
    folder: Path = Path()  # the run's own folder
    dsn: str = ""  # the database this stage works on
    test: bool = False  # one of the steps of the test run


@dataclass
class Check:
    ok: bool
    message: str
    warning: bool = False
    state: dict[str, Any] = field(default_factory=dict)


CheckFunction = Callable[[Context, dict[str, Any]], Awaitable[Check]]


@dataclass
class Stage:
    command: Callable[[Context], list[str]]
    check: CheckFunction
    skip: Callable[[Context], str | None] = lambda c: None
    reads: str | None = None  # 'documents' or 'tables': the source folder it needs
    optional: bool = False  # its failure leaves the result usable


# --- ontology ---------------------------------------------------------------

def _merge(c: Context) -> list[str]:
    files = [f for f in CORE] + c.plan["ontology"]["files"]
    # Used as it is, no later step makes equivalent classes one (expand-only does it itself).
    link = c.plan["ontology"]["source"] == "prebuilt" and c.plan["ontology_mode"] == KEEP
    return ["merge", *[a for f in files for a in ("--ontology", f)], "--output-dir", str(c.output),
            *(["--link-equivalents"] if link else [])]


def _expand(c: Context) -> list[str]:
    p = c.plan
    out = [p["ontology_mode"], "--input", c.state["ontology"], "--documents", p["documents"],
           "--output-dir", str(c.output), "--max-cost-usd", NO_CAP]
    if p["pdf_tables"]:
        out.append("--tables")
    if p["table_mining"]:
        out.append("--table-mining")
    if p.get("tables"):
        out += ["--structured-data", p["tables"]]
    return out


def _preview(c: Context) -> list[str]:
    sigma = c.plan.get("outlier_sigma")
    return [*_expand(c), "--select-subset", *(["--outlier-sigma", str(sigma)] if sigma is not None else [])]


def _expand_approved(c: Context) -> list[str]:
    if c.plan["corpus"] == FULL:
        return _expand(c)
    return [*_expand(c), "--use-selection", c.state["selection"], "--selection-sha256", c.state["selection_sha256"]]


def _classes(folder: str) -> dict[str, Any]:
    return json.loads((Path(folder) / "merged.json").read_text(encoding="utf-8"))["classes_dict"]


def classes_in(folder: str) -> int:
    return len(_classes(folder))


async def _ontology_made(c: Context, report: dict[str, Any]) -> Check:
    folder = report.get("folder")
    n = classes_in(folder) if folder else 0
    return Check(n > 0, f"{n:,} classes in {folder}", state={"ontology": folder})


async def _merged(c: Context, report: dict[str, Any]) -> Check:
    made = await _ontology_made(c, report)
    if made.ok and c.plan["ontology_mode"] == EXPAND:
        facts = Facts(source_classes=classes_in(report["folder"]), quota_bytes=c.plan.get("quota_bytes"))
        made.message = " ".join([made.message + ".", *large_ontology(facts, c.plan["limits"])])
    return made


async def _ontology_expanded(c: Context, report: dict[str, Any]) -> Check:
    made = await _ontology_made(c, report)
    if not made.ok:
        return made
    folder = Path(report["folder"])
    created = len(json.loads((folder / "stats.json").read_text(encoding="utf-8")).get("created_classes") or [])
    made.state["ontology_before"] = c.state.get("ontology_before", c.state["ontology"])
    made.state["expanded"] = str(folder)  # its audit: which documents proposed each class (a prebuilt build)
    if created:
        made.message = f"{created:,} new classes; {made.message}"
        return made
    audit = folder / "llm_audit.jsonl"
    asked = sum(1 for _ in audit.open(encoding="utf-8")) if audit.exists() else 0
    return Check(asked > 0, f"no new classes: {asked} model replies were read and matched only existing ones" if asked
                 else "no new classes, and no model reply was recorded", warning=True, state=made.state)


async def _subset_chosen(c: Context, report: dict[str, Any]) -> Check:
    from backend.app.services.corpus_selection import file_sha256

    path = Path(report.get("folder") or "") / "selection.json"
    if not path.is_file():
        return Check(False, "no subset was written")
    r = json.loads(path.read_text(encoding="utf-8"))
    return Check(r["n_selected"] > 0, f"{r['n_selected']} of {r['n_documents']} documents chosen; see {path}",
                 state={"selection": str(path), "selection_sha256": file_sha256(path)})


def _load_ontology(c: Context) -> list[str]:
    if c.plan["ontology"]["source"] == "graph":
        return ["db-migrate"]
    removed = [a for r in c.plan.get("removed_classes") or [] for a in ("--removed-class", r)]
    return ["db-init", "--input", c.state["ontology"], *removed]


async def _ontology_loaded(c: Context, report: dict[str, Any]) -> Check:
    n = await _count(c.dsn, "SELECT count(*) FROM graphrag.ontology_classes")
    want = 1 if c.plan["ontology"]["source"] == "graph" else classes_in(c.state["ontology"])
    return Check(n >= want, f"{n:,} classes in the database" + ("" if n >= want else f", {want:,} in the ontology"))


# --- documents --------------------------------------------------------------

async def _count(dsn: str, sql: str, **args: Any) -> int:
    async with connect(dsn) as con:
        return (await con.execute(text(sql), args)).scalar_one()


def _register(c: Context) -> list[str]:
    # Abbreviations are collected once, by mine-aliases at the end.
    return ["register-documents", "--input", c.plan["documents"], "--no-mine-aliases",
            *(["--tables"] if c.plan["pdf_tables"] else [])]


async def _documents_loaded(c: Context, report: dict[str, Any]) -> Check:
    r = report.get("documents") or {}
    listed = len(c.state["test_documents"]) if c.test else c.plan["figures"]["documents"]
    unread = listed - r.get("docs_found", 0)
    new = r.get("docs_inserted", 0) + r.get("docs_restored", 0)
    if not new and not r.get("docs_skipped_existing"):
        return Check(False, "no document was loaded, and none was there already")
    empty = await _count(c.dsn, "SELECT count(*) FROM graphrag.documents d WHERE d.status = 'ACTIVE' AND NOT EXISTS "
                                "(SELECT 1 FROM graphrag.chunks c WHERE c.document_id = d.id)")
    said = f"{new} documents loaded with {r['chunks_inserted']:,} passages, {r['docs_skipped_existing']} already there"
    if empty or unread > MAX_FILES_FAILED * listed:
        return Check(False, f"{said}; {empty} without text; {unread} of {listed} could not be read")
    return Check(True, said + (f"; {unread} could not be read" if unread else ""), warning=unread > 0)


def _extract(c: Context) -> list[str]:
    # A batch size, so that finished batches are stored while the stage runs.
    return ["extract-entities", "--batch-size", str(c.plan["batch_size"]), "--max-cost-usd", NO_CAP]


def _chunks(r: dict[str, Any], already: str) -> tuple[int, int, int]:
    return r.get("chunks_scanned", 0), r.get(already, 0), r.get("chunks_failed", 0)


async def _entities_found(c: Context, report: dict[str, Any]) -> Check:
    r = report.get("entities") or {}
    done, before, failed = _chunks(r, "chunks_skipped_already")
    named = r.get("entities_minted", 0) + r.get("entities_reused", 0)
    said = (f"{done:,} passages read, {before:,} done before, {failed:,} failed; {r.get('entities_minted', 0):,} new "
            f"entities, {r.get('entity_relationship_edges', 0):,} relationships")
    return _judge(said, done, before, failed, named)


def _judge(said: str, done: int, before: int, failed: int, made: int) -> Check:
    nothing = done + before == 0 or (done > 0 and made == 0)
    if nothing or failed > MAX_CHUNKS_FAILED * (done + failed):
        return Check(False, said)
    return Check(True, said, warning=failed > 0)


async def _dates_linked(c: Context, report: dict[str, Any]) -> Check:
    r = report.get("dates") or {}
    read = r.get("chunks_processed", 0) + r.get("chunks_skipped", 0)
    before = r.get("chunks_done_before", 0)  # linked by the test run, or a run that was stopped
    return Check(read + before > 0, f"{read:,} passages read, {before:,} done before, "
                                    f"{r.get('chunk_time_edges', 0):,} new links to dates")


async def _places_linked(c: Context, report: dict[str, Any]) -> Check:
    r = report.get("places")
    if r is None:
        return Check(False, "the command reported nothing")
    looked = sum(r[k] for k in ("edges_created", "edges_existing", "unresolved", "rejected_by_level", "ontology_edges"))
    said = f"{r['place_entities']:,} places, {r['edges_created'] + r['ontology_edges']:,} new links between them"
    return Check(r["place_entities"] == 0 or looked > 0, said)


async def _relationships_embedded(c: Context, report: dict[str, Any]) -> Check:
    r = report.get("embedded")
    if r is None:
        return Check(False, "the command reported nothing")
    return Check(r["considered"] == r["embedded"] + r["skipped_no_text"],
                 f"{r['embedded']:,} of {r['considered']:,} relationships that were missing one have a search vector")


async def _artifacts_made(c: Context, report: dict[str, Any]) -> Check:
    r = report.get("artifacts") or {}
    done, before, failed = _chunks(r, "chunks_skipped_already_processed")
    n = r.get("artifacts_inserted", 0)
    return _judge(f"{done:,} passages read, {before:,} done before, {failed:,} failed; {n:,} new artifacts",
                  done, before, failed, n)


async def _aliases_mined(c: Context, report: dict[str, Any]) -> Check:
    r = report.get("aliases") or {}
    read = r.get("chunks_scanned", 0) + r.get("classes_scanned", 0)
    return Check(read > 0, f"{r.get('chunks_scanned', 0):,} passages and {r.get('classes_scanned', 0):,} classes read, "
                           f"{r.get('pairs_written', 0):,} other names kept")


# --- data tables ------------------------------------------------------------

def _tables(c: Context) -> list[str]:
    return ["extract-entities", "--structured-only", "--structured-data", c.plan["tables"],
            *(["--structured-limit", "1"] if c.test else [])]


async def _tables_loaded(c: Context, report: dict[str, Any]) -> Check:
    from backend.app.services.structured.db_load import registered_tables
    from backend.app.services.structured.metadata import selectable_items

    r = report.get("tables") or {}
    there, bad = len(r.get("loaded", [])) + len(r.get("unchanged", [])), [n for n, _ in
                                                                         r.get("failed", []) + r.get("not_loaded", [])]
    async with connect(c.dsn) as con:
        registered = await registered_tables(AsyncSession(bind=con))
    queries = sum(len(selectable_items(t["meta"])[0]) for t in registered.values())
    return Check(there > 0 and queries > 0,
                 f"{there} tables loaded, {queries} queries ready" + (f"; failed: {', '.join(bad)}" if bad else ""),
                 warning=bool(bad))


async def _table_classes(c: Context, report: dict[str, Any]) -> Check:
    folder = report.get("folder")
    if not folder:
        return Check(False, "no ontology folder was written")
    return Check(True, f"{report['created']} new classes for the tables, from {report['proposals']} proposals",
                 state={"table_classes": report["created"], "ontology_before": c.state.get(
                     "ontology_before", c.state["ontology"]), **({"ontology": folder} if report["created"] else {})})


def _no_table_classes(c: Context) -> str | None:
    return None if c.state.get("table_classes") else "the tables need no new classes"


def _eval_corpus(c: Context) -> list[str]:
    """Compares the ontologies, so classes you added or removed in a review count too.
    Not uploaded here: the run uploads its statistics at the end, with what it cost."""
    before, now = c.state.get("ontology_before"), c.state["ontology"]
    command = ["eval-corpus", "--label", c.folder.name, "--no-langsmith"]
    try:
        created = len(_classes(now).keys() - _classes(before).keys()) if before else 0
    except OSError:  # an ontology folder was deleted: the number is unknown, the rest is not
        return command
    return [*command, "--classes-created", str(created)]


async def _corpus_measured(c: Context, report: dict[str, Any]) -> Check:
    r = report.get("corpus")
    if not r:
        return Check(False, "no statistics were written")
    path = c.folder / "statistics.json"
    atomic_write_json(path, r)
    return Check(True, f"statistics saved in {path}", state={"statistics": r})


def statistics_lines(r: dict[str, Any]) -> list[str]:
    """The graph after the run, including what was there before it."""
    created = r.get("classes_created")
    rel = r["relationships"]
    out = [f"Classes: {r['ontology_classes']:,}" + (f", {created:,} of them new" if created is not None else ""),
           f"Entities: {r['entities']:,}, {r['places']:,} of them places",
           f"Concepts: {r['concepts']:,}",
           f"Relationships: {rel['total']:,} ({rel['entity_entity']:,} between entities, {rel['entity_concept']:,} between "
           f"an entity and a concept, {rel['concept_concept']:,} between concepts)"]
    if cost := r.get("cost"):
        out.append(f"Cost: {cost_text(cost)}")
    if s := r["chunks"].get("summary"):  # entities are read from these, not from the full text
        out += [f"Summary chunks: {s['chunks']:,}, on average with {s['entities_per_chunk_mean']} entities and "
                f"{s['concepts_per_chunk_mean']} concepts",
                f"Chunks without entities and concepts: {s['chunks_without_entities_or_concepts']:,}; without entities: "
                f"{s['chunks_without_entities']:,}; without concepts: {s['chunks_without_concepts']:,}"]
    return out


async def _finished(c: Context, report: dict[str, Any]) -> Check:
    return Check(True, "done")


# --- table metadata review (GUIDED) ---------------------------------------------

TABLE_METADATA = "table-metadata"  # in the run's folder: one Markdown file per table


def table_metadata_files(folder: Path) -> dict[str, str]:
    """file name -> sha256 of the review folder's Markdown files."""
    from backend.app.services.versioning import sha256_of_file

    where = folder / TABLE_METADATA
    return {p.name: sha256_of_file(p) for p in sorted(where.glob("*.md"))} if where.is_dir() else {}


def changed_table_metadata(folder: Path, exported: dict[str, str]) -> list[str]:
    """The files changed since the export (a removed file counts as unchanged:
    removing a file never removes a table)."""
    now = table_metadata_files(folder)
    return [name for name, sha in now.items() if exported.get(name) != sha]


async def _table_metadata_exported(c: Context, report: dict[str, Any]) -> Check:
    files = table_metadata_files(c.folder)
    return Check(bool(files), f"{len(files)} tables written to {c.folder / TABLE_METADATA}" if files
                 else "no table metadata was written", state={"table_metadata": files, "table_metadata_apply": False})


def _no_table_edits(c: Context) -> str | None:
    # Only the files changed since they were written (and checked when approved).
    if not c.state.get("table_metadata_apply"):
        return "no changes to apply"
    return None if changed_table_metadata(c.folder, c.state.get("table_metadata") or {}) else "no changes to apply"


# --- building a prebuilt ontology (ingest start --build-prebuilt) ----------------

PREBUILT_STEPS = ["prebuilt-generalize", "prebuilt-describe", "prebuilt-check", "review-prebuilt", "save-prebuilt"]


def prebuilt_folder(c: Context) -> Path:
    return c.output / f"prebuilt-{c.plan['ontology']['domain']}"


def _prebuilt_step(step: str) -> Callable[[Context], list[str]]:
    def command(c: Context) -> list[str]:
        out = ["prebuilt", step, "--domain", c.plan["ontology"]["domain"], "--output", str(prebuilt_folder(c))]
        if step == "generalize":
            out += ["--expanded", c.state["expanded"], "--reviewed", c.state["ontology"]]
        if step in ("generalize", "check"):  # the check-sources folder is beside the documents
            out += ["--documents", c.plan["documents"]]
        return out
    return command


async def _generalized(c: Context, report: dict[str, Any]) -> Check:
    kept = int(report.get("kept") or 0)
    return Check(kept > 0, f"{kept:,} of {report.get('created', 0):,} new classes kept as generic; "
                           f"{report.get('dropped', 0):,} dropped (see {prebuilt_folder(c)})" if kept
                 else "no new class was proposed from the documents of two or more companies")


async def _described(c: Context, report: dict[str, Any]) -> Check:
    n, of = int(report.get("described") or 0), int(report.get("kept") or 0)
    return Check(n > 0, f"{n:,} of {of:,} kept classes described")


async def _checked(c: Context, report: dict[str, Any]) -> Check:
    kept = int(report.get("kept") or 0)
    return Check(kept > 0, f"{kept:,} classes passed the copy and name check, {report.get('dropped', 0):,} dropped "
                           f"in all; lists in {prebuilt_folder(c) / 'classes.md'}")


async def _saved(c: Context, report: dict[str, Any]) -> Check:
    from backend.app.prebuilt import build, catalog

    p = catalog.load(c.plan["ontology"]["domain"])
    problem = build.verify_approved(p)
    return Check(problem is None and p.approved is not None,
                 problem or f"saved as {p.folder / catalog.ADDITIONS} (sha256 {p.approved['sha256'][:12]}); commit it "
                 "together with manifest.yaml, so everyone gets it")


# --- the whole list ---------------------------------------------------------

EVALUATION_REPORT = "evaluation-questions.json"  # in the run's folder

COMMANDS: dict[str, Stage] = {
    "merge": Stage(_merge, _merged),
    "preview-subset": Stage(_preview, _subset_chosen, reads="documents"),
    "expand-ontology": Stage(_expand_approved, _ontology_expanded, reads="documents"),
    "load-ontology": Stage(_load_ontology, _ontology_loaded),
    "register-documents": Stage(_register, _documents_loaded, reads="documents"),
    "extract-entities": Stage(_extract, _entities_found),
    "load-tables": Stage(_tables, _tables_loaded, reads="tables"),
    "add-table-classes": Stage(
        lambda c: ["table-ontology-update", "--input", c.state["ontology"], "--no-import", "--output-dir", str(c.output)],
        _table_classes),
    "load-table-classes": Stage(_load_ontology, _ontology_loaded, skip=_no_table_classes),
    "relink-tables": Stage(lambda c: ["table-metadata-refine", "--relink"], _finished, skip=_no_table_classes),
    "export-table-metadata": Stage(lambda c: ["table-metadata-export", "-o", str(c.folder / TABLE_METADATA)],
                                   _table_metadata_exported),
    # Checked again when approved (a dry run); applied only with your --apply-edits.
    "apply-table-metadata": Stage(lambda c: ["table-metadata-import", *(
        str(c.folder / TABLE_METADATA / n) for n in changed_table_metadata(c.folder, c.state.get("table_metadata") or {}))],
                                  _finished, skip=_no_table_edits),
    "enrich-time": Stage(lambda c: ["enrich-time"], _dates_linked),
    "enrich-geo": Stage(lambda c: ["enrich-geo"], _places_linked),
    "embed-relationships": Stage(lambda c: ["embed-relationships"], _relationships_embedded),
    "generate-artifacts": Stage(
        lambda c: ["generate-artifacts", "--batch-size", str(c.plan["batch_size"]), "--max-cost-usd", NO_CAP],
        _artifacts_made),
    "prebuilt-generalize": Stage(_prebuilt_step("generalize"), _generalized, reads="documents"),
    "prebuilt-describe": Stage(_prebuilt_step("describe"), _described),
    "prebuilt-check": Stage(_prebuilt_step("check"), _checked, reads="documents"),
    "save-prebuilt": Stage(_prebuilt_step("approve"), _saved),
    "mine-aliases": Stage(lambda c: ["mine-aliases"], _aliases_mined),
    "graph-stats": Stage(lambda c: ["graph-stats"], _finished, optional=True),
    "eval-corpus": Stage(_eval_corpus, _corpus_measured, optional=True),
    # With answers, as the estimate counts them; the report is shown on the run page.
    "eval-questions": Stage(lambda c: ["eval-questions", c.plan["testset"], "--answer",
                                       "--out", str(c.folder / EVALUATION_REPORT),
                                       *(["--use-structured-data"] if c.plan.get("tables") else [])],
                            _finished, optional=True),
}

TEST = "test: "  # the same steps, on a few documents in a separate database


def stage_names(plan: dict[str, Any]) -> list[str]:
    documents, tables = bool(plan.get("documents")), bool(plan.get("tables"))
    out = []
    if plan["ontology"]["source"] in ("files", "prebuilt"):
        out.append("merge")
        # An approved prebuilt ontology was reviewed when it was built: nothing new to look at here.
        if not (plan["ontology"].get("approved") and not plan["ontology"].get("build")):
            out.append("review-merged-ontology")
    if plan["ontology_mode"] != KEEP:
        if plan["corpus"] == SUBSET:
            out += ["preview-subset", "review-subset"]
        out += ["expand-ontology", "review-expanded-ontology"]
    if plan["ontology"].get("build"):  # a prebuilt ontology's additions: no graph is changed
        return [*out, *PREBUILT_STEPS]
    out += ["copy-database", "load-ontology"]
    build = [
        *(["register-documents", "extract-entities"] if documents else []),
        *(["load-tables"] if tables else []),
        *(["enrich-time", "enrich-geo", "embed-relationships", "generate-artifacts"] if documents else [])]
    if plan["test_run"]:
        out += ["copy-for-test", *[TEST + s for s in build], "review-test"]
    out += build
    if tables and plan.get("mode") == "guided":  # required in GUIDED; CHOOSE FOR ME uses the checked catalog as is
        out += ["export-table-metadata", "review-table-metadata", "apply-table-metadata"]
    if plan["classes_from_tables"]:
        out += ["add-table-classes", "review-table-classes", "load-table-classes", "relink-tables"]
    out += ["mine-aliases", "graph-stats"]
    if documents:
        out.append("eval-corpus")
    if plan.get("testset"):
        out.append("eval-questions")
    return [*out, "check-graph", "publish"]


async def new_documents(con: AsyncConnection, paths: list[str], folder: Path) -> list[str]:
    """Those not in the graph under this path yet."""
    known = set((await con.execute(text("SELECT file_path FROM graphrag.documents WHERE status = 'ACTIVE'"))).scalars())
    return [p for p in paths if str((folder / p).resolve()) not in known]
