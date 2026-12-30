"""The ingestion service's routes for the UI (INGESTION tab). Local installs only:
never deployed to Render, never an MCP tool (CHAT's app is a separate one).

Everything a run does is done by `cli ingest`, started here as its own program:
the same commands, checks and recovery as in a terminal. A run keeps going when
the browser is closed; what it does is read from the control database.

    GET  /info                       roots, settings in use, presets, keys present (names only)
    GET  /folders?root=&path=        folders under the documents or tables root
    GET  /ontologies                 reviewed ontology folders a run can use
    POST /plan                       the plan of a run (start --dry-run --json): nothing stored
    POST /runs                       start a run; returns its id at once
    GET  /runs, GET /runs/{id}       runs, and one with its stages, events, costs, GPUs
    POST /runs/{id}/{action}         approve, reject-test, resume, preview-again, pause, cancel, resolve, rollback
    GET  /runs/{id}/review           the chosen subset, the test run's cost and the revised estimate, or a
                                     prebuilt ontology's kept and dropped classes
    GET  /runs/{id}/prebuilt/additions.owl   what a prebuilt ontology's review would save
    GET  /runs/{id}/evaluation       the results of the run's test set
    GET  /runs/{id}/table-metadata   the tables' metadata under review (Markdown, one file per table)
    PUT  /runs/{id}/table-metadata/{file}  save one edited file (used when approved with apply_edits)
    GET  /testsets                   test sets a run can be evaluated with
    GET  /runs/{id}/ontology         the classes under review (new ones first)
    POST /runs/{id}/ontology/edits   reject, rename or move classes: a new version folder
    GET/PUT /runs/{id}/ontology/merged.owl   download for Protégé, upload the edited file
    GET  /documents                  the documents in the live graph, and those a run could not read
    GET  /uploads                    files uploaded in the browser, by folder
    PUT  /uploads/{folder}/{file}    upload one file (streamed; refused when the disk would be too full)
    DELETE /uploads/{folder}[/{file}]  remove uploaded files (not what the graph holds)
    GET  /tables                     the data tables in the live graph
    GET  /tables/{name}/metadata     one table's metadata (Markdown)
    GET  /tables/{name}/impact       what deleting it would change (reads only)
    DELETE /tables/{name}            remove it with its metadata (the file stays)
    GET  /documents/{iri}/impact     what deleting it would change and keep (reads only)
    POST /documents/{iri}/restore    use a soft-deleted document again (nothing paid for the document itself)
    DELETE /documents/{iri}          remove one from YEGI (the original file stays)
    GET/PUT /settings                ingestion settings (services/ui_settings.py)
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from backend.app.core.config import REPO_ROOT, app_config_path, config_file, get_settings, models_config_path
from backend.app.core.files import atomic_write_json, atomic_write_text
from backend.app.ingestion import ui_words
from backend.app.ingestion.control import Control, IngestError, new_run_id
from backend.app.services import ui_settings

router = APIRouter()
ALL_STATES = ("approved", "expired", "intended", "starting", "running", "stopping", "stopped", "failed")
LONG = {"approve", "reject-test", "resume", "preview-again"}  # they continue the run: started in the background
SHORT = {"pause", "cancel", "resolve", "rollback"}
DOCUMENT_KINDS = {".pdf": "pdf", ".txt": "txt"}
TABLE_KINDS = {".csv", ".tsv", ".json", ".jsonl", ".parquet"}


# --- where things are ----------------------------------------------------------

def roots() -> dict[str, Path]:
    """The folders the UI may choose from: what docker-compose.yml mounts
    (YEGI_DOCUMENTS at /data/documents, YEGI_TABLES at /data/tables), or the
    project's source_documents when run from source."""
    documents = Path(os.environ.get("YEGI_DOCUMENTS_DIR") or REPO_ROOT / "source_documents").resolve()
    tables = Path(os.environ.get("YEGI_TABLES_DIR") or documents).resolve()
    # Test sets: YEGI_TESTSETS_DIR, else the project's eval_questions/testsets when
    # run from source, else the documents folder (the image has no eval_questions).
    bundled = REPO_ROOT / "eval_questions" / "testsets"
    testsets = Path(os.environ.get("YEGI_TESTSETS_DIR") or (bundled if bundled.is_dir() else documents)).resolve()
    # Files uploaded in the browser: a volume of their own in the containers.
    uploads = Path(os.environ.get("YEGI_UPLOADS_DIR") or REPO_ROOT / ".runs" / "uploads").resolve()
    return {"documents": documents, "tables": tables, "testsets": testsets, "uploads": uploads}


def _inside(root: str, relative: str | None) -> Path:
    if root not in ("documents", "tables", "testsets", "uploads"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "root is documents, tables, testsets or uploads")
    base = roots()[root]
    path = (base / (relative or "")).resolve()
    if path != base and base not in path.parents:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{relative} is outside the {root} folder")
    return path


def _runs_dir() -> Path:
    from backend.app.ingestion.engine import settings_for_runs

    return (REPO_ROOT / (settings_for_runs().get("runs_dir") or ".runs/ingest")).resolve()


def _output_dir() -> Path:
    return (REPO_ROOT / "output_ontologies").resolve()


# --- settings -------------------------------------------------------------------

async def _stored(control: Control) -> dict[str, Any]:
    return {r["key"]: r["value"] for r in await control.all("SELECT key, value FROM settings")}


def _base_config() -> dict[str, Any]:
    return yaml.safe_load(config_file(app_config_path()).read_text(encoding="utf-8")) or {}


def _models_text(stored: dict[str, Any]) -> str:
    preset = ui_settings.preset_file(stored.get("models.preset"))
    return (preset or config_file(models_config_path())).read_text(encoding="utf-8")


def _base_models(stored: dict[str, Any]) -> dict[str, Any]:
    """The models of the preset in effect: the tasks whose model can be chosen."""
    try:
        return yaml.safe_load(_models_text(stored)) or {}
    except (OSError, ValueError, yaml.YAMLError):
        return {}


def check_overrides(mode: str, overrides: dict[str, Any], stored: dict[str, Any]) -> dict[str, Any]:
    """A GUIDED run's own values for ingestion settings, checked like Settings
    (CHOOSE FOR ME runs with the saved settings only)."""
    if not overrides:
        return {}
    if mode != "guided":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Values for one run are a GUIDED choice.")
    merged = stored | {k: v for k, v in overrides.items() if k == "models.preset"}
    try:
        return ui_settings.validate((ui_settings.INGESTION,), _base_config(), overrides, _base_models(merged))
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc


# Set for a plan or run the service starts with the files below, so `ingest start`
# does not apply the saved settings a second time (it does when started by hand or
# from a Claude Code skill: the same preset and settings as the browser).
SETTINGS_APPLIED = "YEGI_SETTINGS_APPLIED"


async def _launch_files(tag: str, mode: str = "choose-for-me",
                        overrides: dict[str, Any] | None = None) -> dict[str, str]:
    """config.yaml and models.yaml with the stored settings (and a GUIDED run's own
    values) applied, for one plan or run. The run copies them into its own folder,
    so later changes never reach it."""
    control = await Control.open()
    try:
        stored = await _stored(control)
    finally:
        await control.close()
    own = check_overrides(mode, overrides or {}, stored)
    used = dict(stored)
    for key, value in own.items():  # None: this run uses the default, whatever Settings say
        if value is None:
            used.pop(key, None)
        else:
            used[key] = value
    folder = _runs_dir() / "ui" / tag
    folder.mkdir(parents=True, exist_ok=True)
    atomic_write_text(folder / "config.yaml", yaml.safe_dump(ui_settings.effective_config(_base_config(), used),
                                                             sort_keys=False, allow_unicode=True))
    models, notes = ui_settings.apply_task_models(_models_text(used), used)
    atomic_write_text(folder / "models.yaml", models)
    atomic_write_json(folder / "settings-used.json", {"this_run": own, "notes": notes})
    return {"APP_CONFIG_PATH": str(folder / "config.yaml"), "MODELS_CONFIG_PATH": str(folder / "models.yaml"),
            SETTINGS_APPLIED: "1"}


# --- running the CLI ---------------------------------------------------------------

def _cli(*args: str) -> list[str]:
    return [sys.executable, "-m", "backend.app.cli", "ingest", *args]


async def _run(command: list[str], env: dict[str, str] | None = None, timeout: float = 900) -> tuple[int, str, str]:
    process = await asyncio.create_subprocess_exec(
        *command, cwd=REPO_ROOT, env=os.environ | {"PYTHONUTF8": "1"} | (env or {}),
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(process.communicate(), timeout)
    except TimeoutError:
        process.kill()
        raise HTTPException(status.HTTP_504_GATEWAY_TIMEOUT, "The command took too long.") from None
    return process.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")


def _spawn(command: list[str], log: Path, env: dict[str, str] | None = None) -> subprocess.Popen:
    """In the background, in its own session: the browser, this request and this
    service may go away; the run does not depend on them."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as out:
        out.write(f"\n--- {datetime.now(UTC):%Y-%m-%d %H:%M:%S} UTC: {' '.join(command[2:])}\n")
        out.flush()
        process = subprocess.Popen(
            command, cwd=REPO_ROOT, env=os.environ | {"PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"} | (env or {}),
            stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
            **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
               if sys.platform == "win32" else {"start_new_session": True}))
    return process


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # a finished child stays a zombie until waited for
        done, _ = os.waitpid(pid, os.WNOHANG)
        return done == 0
    except (ChildProcessError, OSError, AttributeError):
        return True


def _tail(path: Path, lines: int = 40) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


# --- what the UI sends ------------------------------------------------------------

class RunOptions(BaseModel):
    mode: Literal["choose-for-me", "guided"]
    documents: str | None = Field(None, description="A folder under the documents root, relative to it.")
    tables: str | None = Field(None, description="A folder under the tables root, relative to it.")
    documents_root: Literal["documents", "uploads"] = Field(
        "documents", description="Where `documents` is: the attached documents folder, or the uploaded files.")
    tables_root: Literal["tables", "uploads"] = Field(
        "tables", description="Where `tables` is: the attached tables folder, or the uploaded files.")
    ontology: Literal["core", "folder", "current", "prebuilt"] = "core"
    ontology_folder: str | None = Field(None, description="A version folder in output_ontologies (its name).")
    prebuilt: str | None = Field(None, description="With ontology 'prebuilt': its id (GET /prebuilt), e.g. finance.")
    no_prebuilt: bool = Field(False, description="CHOOSE FOR ME with the core ontologies: do not suggest a prebuilt "
                                                 "ontology for these documents.")
    ontology_mode: Literal["keep", "expand-only", "prune-expand"] | None = None
    corpus: Literal["full", "subset"] | None = None
    where: Literal["local", "server"] | None = Field(
        None, description="GUIDED step 11: this computer only, or this computer and a server.")
    confirm_prune_from_subset: bool = False
    outlier_sigma: float | None = Field(None, gt=0, le=10)
    pdf_tables: bool | None = None
    financial: bool = False
    accept_ontologies: bool = False
    skip_unreadable: bool = False
    start_anyway: bool = False
    tables_txt: bool = Field(False, description="Also read .txt files in the tables folder as tables.")
    testset: str | None = Field(None, description="A test set (.json) under the test sets folder, relative to it: "
                                                  "the finished graph is evaluated with its questions (paid).")
    overrides: dict[str, Any] = Field(
        default_factory=dict, description="GUIDED only: values for this run of ingestion settings (the keys of "
                                          "GET /settings; null: the default for this run). Settings stay unchanged.")


class StartRequest(RunOptions):
    max_cost_usd: float | None = Field(None, gt=0)
    no_cost_limit: bool = False


class ActionRequest(BaseModel):
    apply_edits: bool = False
    gpu_hours: float | None = Field(None, gt=0, le=72)
    unprotected: bool = False
    max_cost_usd: float | None = Field(None, gt=0)
    no_cost_limit: bool = False
    accept_folder: bool = False
    removed_class: list[str] = []
    outlier_sigma: float | None = Field(None, gt=0, le=10)
    charged: bool | None = None


class Edit(BaseModel):
    op: Literal["reject", "rename", "move"]
    iri: str
    label: str | None = None
    parent: str | None = None
    move_children_to: str | None = None


class EditsRequest(BaseModel):
    edits: list[Edit] = Field(..., min_length=1, max_length=500)


class SettingsChange(BaseModel):
    values: dict[str, Any]


def _start_args(o: RunOptions) -> list[str]:
    args = ["start", "--output-dir", str(_output_dir())]
    if o.documents is not None:
        args += ["--documents", str(_inside(o.documents_root, o.documents))]
    if o.tables is not None:
        r = roots()
        if o.tables_root == "tables" and r["tables"] == r["documents"] and not o.tables.strip("/. "):
            raise HTTPException(status.HTTP_400_BAD_REQUEST,
                                "No separate tables folder is attached (YEGI_TABLES), so the tables folder is the "
                                "documents folder: choose the subfolder that holds the tables, not its top.")
        args += ["--structured-data", str(_inside(o.tables_root, o.tables))]
    if o.documents is None and o.tables is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Choose a documents folder, a tables folder or both.")
    if o.ontology == "core":
        args.append("--core-only")
    elif o.ontology == "current":
        args.append("--current-ontology")
    elif o.ontology == "prebuilt":
        if not o.prebuilt or not re.fullmatch(r"[a-z0-9_-]{1,40}", o.prebuilt):
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Choose the prebuilt ontology.")
        args += ["--prebuilt", o.prebuilt]
    else:
        args += ["--ontology-folder", str(_ontology_folder(o.ontology_folder))]
    if o.mode == "choose-for-me":
        args.append("--choose-for-me")
    for flag, value in (("--ontology-mode", o.ontology_mode), ("--corpus", o.corpus), ("--outlier-sigma", o.outlier_sigma),
                        ("--where", o.where)):
        if value is not None:
            args += [flag, str(value)]
    if o.pdf_tables is not None:
        args.append("--tables" if o.pdf_tables else "--no-tables")
    if o.testset:
        found = _inside("testsets", o.testset)
        if found.suffix.lower() != ".json" or not found.is_file():
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{o.testset} is not a test set (.json) file")
        args += ["--testset", str(found)]
    for flag, on in (("--confirm-prune-from-subset", o.confirm_prune_from_subset), ("--financial", o.financial),
                     ("--accept-ontologies", o.accept_ontologies), ("--skip-unreadable", o.skip_unreadable),
                     ("--start-anyway", o.start_anyway), ("--tables-txt", o.tables_txt),
                     ("--no-prebuilt", o.no_prebuilt)):
        if on:
            args.append(flag)
    return args


def _ontology_folder(name: str | None) -> Path:
    if not name:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Choose the ontology folder.")
    folder = (_output_dir() / name).resolve()
    if folder.parent != _output_dir() or not (folder / "merged.json").is_file():
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{name} is not an ontology folder of this installation.")
    return folder


# --- routes: what is there -----------------------------------------------------

@router.get("/info")
async def info() -> dict[str, Any]:
    from backend.app.ingestion.diagnose import KEYS

    s = get_settings()
    r = roots()
    return {"deployment": "local", "roots": {k: str(v) for k, v in r.items()},
            "tables_separate": r["tables"] != r["documents"],
            "keys_set": [k for k in KEYS if getattr(s, k.lower(), None)],
            "presets": list(ui_settings._presets())}


@router.get("/folders")
async def folders(root: Literal["documents", "tables", "uploads"] = "documents", path: str = "") -> dict[str, Any]:
    folder = _inside(root, path)
    if root == "uploads" and not path:
        folder.mkdir(parents=True, exist_ok=True)
    if not folder.is_dir():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"There is no folder {path or '/'} in the {root} folder.")
    base = roots()[root]
    subfolders, counts = [], {"pdf": 0, "txt": 0, "tables": 0, "other": 0}
    for entry in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
        if entry.name.startswith("."):
            continue
        try:
            target = entry.resolve()
            if entry.is_dir():
                outside = target != base and base not in target.parents
                subfolders.append({"name": entry.name, "outside": outside})
                continue
        except OSError:
            continue
        suffix = entry.suffix.lower()
        counts["pdf" if suffix == ".pdf" else "txt" if suffix == ".txt" else "tables" if suffix in TABLE_KINDS
               else "other"] += 1
    return {"root": root, "path": "" if folder == base else folder.relative_to(base).as_posix(),
            "folders": subfolders, "files": counts}


_HASHES: dict[tuple[str, int, int], str] = {}


TESTSETS_MAX = 200  # files looked at


def _testsets(base: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """(test sets, JSON files skipped with the reason)."""
    from backend.app.evals.testset import load_testset

    found: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    looked = 0
    for path in sorted(base.rglob("*.json")):
        relative = path.relative_to(base)
        if any(part.startswith(".") for part in relative.parts):
            continue  # hidden: never meant to be listed
        if len(relative.parts) > 4:
            skipped.append({"path": relative.as_posix(), "reason": "more than 3 folders deep"})
            continue
        if looked >= TESTSETS_MAX:
            skipped.append({"path": "…", "reason": f"only the first {TESTSETS_MAX} JSON files are read"})
            break
        looked += 1
        if not path.resolve().is_relative_to(base):  # a link out of the folder
            skipped.append({"path": relative.as_posix(), "reason": "a link to a file outside the test sets folder"})
            continue
        try:
            ts = load_testset(path)
        except Exception as exc:  # not a test set: any other JSON file
            skipped.append({"path": relative.as_posix(), "reason": f"not a test set: {_short_reason(exc)}"})
            continue
        if not ts.questions:
            skipped.append({"path": relative.as_posix(), "reason": "it has no questions"})
            continue
        found.append({"path": relative.as_posix(), "name": ts.name, "questions": len(ts.questions),
                      "with_gold_documents": sum(1 for q in ts.questions if q.gold_documents),
                      "with_answers": sum(1 for q in ts.questions if q.answer_strings),
                      "use_structured_data": ts.use_structured_data})
    return found, skipped


def _short_reason(exc: Exception) -> str:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return text[:160]


@router.get("/testsets")
async def testsets() -> dict[str, Any]:
    """Test sets a run can be evaluated with: JSON files in the test sets folder."""
    base = roots()["testsets"]
    found, skipped = await run_in_threadpool(_testsets, base) if base.is_dir() else ([], [])
    return {"root": str(base), "testsets": found, "skipped": skipped}


def _hash(path: Path) -> str:
    """merged.json can be hundreds of MB: hashed once per (path, size, time)."""
    from backend.app.services.versioning import sha256_of_file

    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _HASHES:
        _HASHES[key] = sha256_of_file(path)
    return _HASHES[key]


@router.get("/ontologies")
async def ontologies() -> list[dict[str, Any]]:
    """Reviewed ontology folders a run can start from, with the hash "Keep this
    ontology" stores (a later change to the folder is noticed)."""
    def listed() -> list[dict[str, Any]]:
        out = []
        for folder in sorted(_output_dir().glob("v*"), reverse=True):
            if (folder / "merged.json").is_file():
                out.append({"name": folder.name, "sha256": _hash(folder / "merged.json")})
            if len(out) == 200:
                break
        return out

    return await run_in_threadpool(listed)


@router.get("/prebuilt")
async def prebuilt() -> list[dict[str, Any]]:
    """The prebuilt ontologies a run can start from: what each holds, what it was
    built on and its licences (GUIDED shows them), and whether it can be used."""
    from backend.app.prebuilt import build, catalog

    def listed() -> list[dict[str, Any]]:
        out = []
        for p in catalog.available():
            problem = build.verify_approved(p) or "; ".join(catalog.verify_sources(p)) or None
            out.append({"id": p.id, "title": p.title, "summary": (p.manifest.get("summary") or "").strip(),
                        "approved": p.approved is not None, "built_on": (p.approved or {}).get("provenance"),
                        "classes_added": (p.approved or {}).get("classes_added"),
                        "licences": [f"{x['name']}: {x['licence']}" for x in p.manifest.get("licences") or []],
                        "licence_statement": " ".join(str(p.manifest.get("licence_statement") or "").split()),
                        "problem": problem})
        return out

    return await run_in_threadpool(listed)


# --- routes: settings ------------------------------------------------------------

@router.get("/settings")
async def get_settings_route() -> dict[str, Any]:
    control = await Control.open()
    try:
        stored = await _stored(control)
    finally:
        await control.close()
    return {"settings": ui_settings.describe((ui_settings.INGESTION,), _base_config(), stored, _base_models(stored)),
            "note": "A run keeps the settings it started with. API keys are set in .env, never here."}


@router.put("/settings")
async def put_settings(body: SettingsChange) -> dict[str, Any]:
    try:
        control = await Control.open()
        try:
            stored = await _stored(control)
        finally:
            await control.close()
        preset = {k: v for k, v in body.values.items() if k == "models.preset" and v}
        checked = ui_settings.validate((ui_settings.INGESTION,), _base_config(), body.values,
                                       _base_models(stored | preset))
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    control = await Control.open()
    try:
        for key, value in checked.items():
            if value is None:
                await control.all("DELETE FROM settings WHERE key = :k", k=key)
            else:
                await control.all("INSERT INTO settings (key, value) VALUES (:k, CAST(:v AS jsonb)) ON CONFLICT (key) "
                                  "DO UPDATE SET value = EXCLUDED.value, changed_at = now()", k=key, v=json.dumps(value))
    finally:
        await control.close()
    return await get_settings_route()


# --- routes: plan and start --------------------------------------------------------

# --- model preset and keys ---------------------------------------------------------
#
# The preset is chosen once, on the first visit, and nothing is planned, started or
# resumed until every key it needs is OK. Keys stay in .env: only a status is sent.

def _key_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: r[k] for k in ("provider", "status", "message", "models", "not_offered", "checked_at")}
            for r in rows]


@router.get("/presets")
async def presets() -> dict[str, Any]:
    from backend.app.services import presets as described

    control = await Control.open()
    try:
        stored = await _stored(control)
    finally:
        await control.close()
    return {"chosen": stored.get("models.preset"), "recommended": described.RECOMMENDED, "measured_on": described.EXAMPLE,
            "presets": described.describe()}


@router.get("/keys")
async def keys_status() -> dict[str, Any]:
    """The last check (without the keys), for Settings."""
    from backend.app.ingestion import keys

    control = await Control.open()
    try:
        stored, rows = await _stored(control), await keys.stored(control)
    finally:
        await control.close()
    return {"preset": stored.get("models.preset"), "checks": _key_rows(rows), "fix": _KEY_FIX}


_KEY_FIX = ("Keys are set in .env, never here. After changing .env, run `docker compose up -d` (it recreates the "
            "services whose settings changed), then press Check again.")


@router.post("/keys/check")
async def keys_check() -> dict[str, Any]:
    """Check every key the chosen preset needs now, with each provider's free model list."""
    from backend.app.ingestion import keys

    control = await Control.open()
    try:
        stored = await _stored(control)
        await keys.check_and_store(control, _base_models(stored), get_settings())
        rows = await keys.stored(control)
    finally:
        await control.close()
    return {"preset": stored.get("models.preset"), "checks": _key_rows(rows), "fix": _KEY_FIX}


async def _keys_ready(models: dict[str, Any], *, resuming: bool = False) -> None:
    """409 with every reason unless each key is OK; checked again at Start and Resume."""
    from backend.app.ingestion import keys
    from backend.app.ingestion.control import IngestError

    try:
        await keys.require(models, get_settings(), resuming=resuming)
    except IngestError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc


async def _preset_chosen() -> dict[str, Any]:
    control = await Control.open()
    try:
        stored = await _stored(control)
    finally:
        await control.close()
    if not stored.get("models.preset"):
        raise HTTPException(status.HTTP_409_CONFLICT, "Choose a model preset first (it lists the keys it needs).")
    return stored


@router.post("/plan")
async def plan(options: RunOptions) -> dict[str, Any]:
    """Nothing is stored or paid for. GUIDED without all its choices gets the
    questions still open, with their options."""
    await _preset_chosen()
    tag = f"plan-{time.time_ns()}"
    env = await _launch_files(tag, options.mode, options.overrides)
    # Every reason at once, before the plan is made (the plan program stops at the first).
    await _keys_ready(yaml.safe_load(Path(env["MODELS_CONFIG_PATH"]).read_text(encoding="utf-8")) or {})
    _, out, err = await _run(_cli(*_start_args(options), "--dry-run", "--json"), env)
    try:
        answer = json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR,
                            "The plan could not be made: " + ui_words.for_ui(
                                (err.strip().splitlines() or ["no output"])[-1])) from None
    answer["log"] = [ui_words.for_ui(line) for line in err.strip().splitlines()[-30:]]
    used = json.loads((_runs_dir() / "ui" / tag / "settings-used.json").read_text(encoding="utf-8"))
    answer["this_run"] = used["this_run"]  # shown as "this run" beside each value
    answer["model_notes"] = used["notes"]
    if answer.get("lowest_limit"):  # Start checks a lower limit against it at once
        atomic_write_json(_plan_record(options), answer["lowest_limit"])
    return answer


def _plan_record(options: RunOptions) -> Path:
    """Where the last plan of these options keeps its lowest working limit."""
    import hashlib

    same = options.model_dump(include=set(RunOptions.model_fields) - {"start_anyway"}, mode="json")
    key = hashlib.sha256(json.dumps(same, sort_keys=True).encode()).hexdigest()[:24]
    return _runs_dir() / "ui" / "plans" / f"{key}.json"


def _below_lowest(body: StartRequest) -> None:
    """409 when the limit is below the lowest that works for the plan just made
    (the run would stop at its largest request); "Start anyway" sends start_anyway."""
    if body.start_anyway or body.max_cost_usd is None:
        return
    try:
        low = json.loads(_plan_record(body).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return  # no plan here: the run itself checks (cli ingest start)
    if body.max_cost_usd < float(low["usd"]):
        raise HTTPException(status.HTTP_409_CONFLICT, {
            "below_lowest_limit": True, "lowest": low["usd"],
            "message": f"The limit ${body.max_cost_usd:.2f} is below the lowest that works, about "
                       f"${float(low['usd']):.2f}: {low['why']}. Raise the limit, or press Start anyway "
                       "(the run will pause when it reaches the limit)."})


@router.post("/runs", status_code=status.HTTP_202_ACCEPTED)
async def start_run(body: StartRequest) -> dict[str, Any]:
    """The spending limit is required in both modes (GUIDED may choose none
    explicitly). The run starts in the background; follow it with GET /runs/{id}."""
    if body.max_cost_usd is None and not body.no_cost_limit:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Give the most this run may cost.")
    if body.no_cost_limit and body.mode == "choose-for-me":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "CHOOSE FOR ME needs a spending limit.")
    await _preset_chosen()
    _below_lowest(body)
    run_id = new_run_id()
    args = [*_start_args(body), "--yes", "--run-id", run_id,
            *(["--no-cost-limit"] if body.no_cost_limit else ["--max-cost-usd", str(body.max_cost_usd)])]
    env = await _launch_files(run_id, body.mode, body.overrides)
    await _keys_ready(yaml.safe_load(Path(env["MODELS_CONFIG_PATH"]).read_text(encoding="utf-8")) or {})
    log = _runs_dir() / "ui" / run_id / "launch.log"
    process = _spawn(_cli(*args), log, env)
    atomic_write_json(_runs_dir() / "ui" / run_id / "launch.json",
                      {"pid": process.pid, "log": str(log), "at": time.time()})
    return {"run": run_id}


# --- routes: runs ------------------------------------------------------------------

def _run_row(r: dict[str, Any]) -> dict[str, Any]:
    out = {k: r.get(k) for k in ("id", "status", "mode", "graph_database", "created_at", "finished_at", "problem",
                                 "request")}
    out["problem"] = ui_words.problem_for_ui(out["problem"])
    return out


@router.get("/runs")
async def runs() -> list[dict[str, Any]]:
    control = await Control.open()
    try:
        rows = await control.all("SELECT id, status, mode, graph_database, created_at, finished_at, problem, request "
                                 "FROM runs ORDER BY created_at DESC LIMIT 50")
    finally:
        await control.close()
    known = {r["id"] for r in rows}
    starting = []
    for launch in sorted((_runs_dir() / "ui").glob("*/launch.json"), reverse=True)[:20]:
        run_id = launch.parent.name
        if run_id not in known:
            starting.append(_launch_status(run_id))
    return [*starting, *[_run_row(r) for r in rows]]


def _launch_status(run_id: str) -> dict[str, Any]:
    """A run started here that is not in the control database yet: still being
    planned, or it stopped before it was created (the reason is in its log)."""
    launch = json.loads((_runs_dir() / "ui" / run_id / "launch.json").read_text(encoding="utf-8"))
    alive = _alive(launch["pid"])
    return {"id": run_id, "status": "starting" if alive else "not started",
            "problem": None if alive else {"kind": "start", "message": ui_words.for_ui(_tail(Path(launch["log"]), 15))}}


@router.get("/runs/{run_id}")
async def run_detail(run_id: str, events: int = Query(100, ge=1, le=2000)) -> dict[str, Any]:
    from backend.app.gpu.rentals import Rentals

    control = await Control.open()
    try:
        row = await control.one("SELECT * FROM runs WHERE id = :r", r=run_id)
        if row is None:
            if (_runs_dir() / "ui" / run_id / "launch.json").exists():
                return _launch_status(run_id)
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"There is no run {run_id}.")
        stages = await control.stages(run_id)
        said = await control.all("SELECT stage, kind, message, at FROM events WHERE run_id = :r ORDER BY id DESC "
                                 "LIMIT :n", r=run_id, n=events)
        budget = await control.budget(run_id)
        by_stage = await control.all(
            "SELECT stage, model, sum(calls) AS calls, sum(usd) AS usd, bool_or(usd IS NULL) AS unknown, "
            "sum(input_tokens) AS input_tokens, sum(output_tokens) AS output_tokens, "
            "sum(cached_tokens) AS cached_tokens, bool_or(cached_tokens IS NULL) AS cached_unknown FROM charges "
            "WHERE run_id = :r AND state = 'settled' GROUP BY stage, model ORDER BY sum(usd) DESC NULLS FIRST", r=run_id)
        rent = Rentals(control, {})
        gpus = [{"state": g["state"], "provider": g["provider"], "label": g["offer"].get("label"),
                 "usd_per_hour": g["offer"].get("usd_per_hour"), "deadline": g["deadline"], "usd": g["usd"],
                 "so_far": rent.cost_so_far(g) if g["state"] not in ("stopped", "failed", "expired") else None}
                for g in await rent.rows(run_id, states=ALL_STATES)]
        items = await control.all("SELECT status, count(*) AS n FROM items WHERE run_id = :r GROUP BY status", r=run_id)
    finally:
        await control.close()
    plan = row["plan"]
    return {**_run_row(row), "leased": bool(row["lease_until"] and row["lease_until"] > datetime.now(UTC)),
            "plan": {k: v for k, v in plan.items() if k not in ("files", "sources")},
            "state": {k: v for k, v in row["state"].items() if k not in ("live_before",)},
            "stages": [{k: s[k] for k in ("name", "status", "attempts", "started_at", "finished_at")}
                       | {"result": ui_words.result_for_ui(s["result"]), "problem": ui_words.problem_for_ui(s["problem"])}
                       for s in stages],
            "events": [e | {"message": ui_words.for_ui(e["message"])} for e in said], "budget": budget, "costs": by_stage, "gpus": gpus,
            "items": {i["status"]: i["n"] for i in items}, "folder": row["folder"],
            "requests": _requests_now(Path(row["folder"]), row["status"])}


def _requests_now(folder: Path, run_status: str) -> dict[str, Any]:
    """Requests at a time: the run's own values (lowered under memory pressure), and
    while a step works, what its rate gates allow now (backend/app/services/rate_gate.py)."""
    from backend.app.services.rate_gate import STATUS_FILE

    out: dict[str, Any] = {"values": {}, "now": None}
    with contextlib.suppress(OSError, ValueError, AttributeError):
        config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")) or {}
        out["values"] = {k: v for k, v in (config.get("concurrency") or {}).items() if isinstance(v, int)}
    path = folder / STATUS_FILE
    with contextlib.suppress(OSError, ValueError):
        if run_status == "running" and time.time() - path.stat().st_mtime < 120:
            out["now"] = json.loads(path.read_text(encoding="utf-8"))
    return out


def _expected(estimate: dict[str, Any], keep: Any) -> float:
    return round(sum(v.get("expected", 0.0) for k, v in (estimate.get("stages") or {}).items() if keep(k)), 4)


async def _subset_details(row: dict[str, Any], control: Control) -> dict[str, Any]:
    """The chosen documents by reason, those left out, and what building the
    ontology from them saves (estimated from the run's own models)."""
    from backend.app.ingestion import estimates

    selection = Path(row["state"]["selection"])
    report = json.loads(selection.read_text(encoding="utf-8"))
    docs = report.get("documents") or []
    chosen = [{"path": d["relative_path"], "type": d.get("doc_type"), "reasons": d.get("reasons") or []}
              for d in docs if d.get("selected")]
    left = [{"path": d["relative_path"], "type": d.get("doc_type"),
             "distance_to_nearest_chosen": d.get("distance_to_nearest_selected")} for d in docs if not d.get("selected")]
    reasons: dict[str, int] = {}
    for d in chosen:
        for r in d["reasons"]:
            key = "type-coverage" if r.startswith("type-coverage") else r
            reasons[key] = reasons.get(key, 0) + 1
    items = await control.all("SELECT * FROM items WHERE run_id = :r", r=row["id"])
    by_path = {i["path"]: i for i in items}
    eligible = [i for i in items if i["status"] == "eligible"]
    picked = [by_path[d["relative_path"]] for d in docs if d.get("selected") and d.get("relative_path") in by_path]
    mid = lambda xs: sum(((i["tokens_low"] or 0) + (i["tokens_high"] or 0)) / 2 for i in xs)  # noqa: E731
    share = mid(picked) / mid(eligible) if eligible and mid(eligible) else None
    saving = None
    models_file = Path(row["folder"]) / "models.yaml"
    if share is not None and models_file.exists():
        models = yaml.safe_load(models_file.read_text(encoding="utf-8")) or {}
        full = estimates.estimate({**row["plan"], "corpus": "full"}, eligible, models)
        whole = full["stages"].get("expand-ontology", {}).get("expected", 0.0)
        saving = {"ontology_all_documents_usd": round(whole, 2), "ontology_chosen_usd": round(whole * share, 2),
                  "saves_usd": round(whole * (1 - share), 2), "chosen_share_of_tokens": round(share, 3),
                  "time": "not estimated"}
    return {"kind": "subset", "documents": report.get("n_documents"), "chosen": chosen, "left_out": left,
            "by_reason": reasons, "clustering": report.get("clustering") or {}, "outlier_sigma": report.get("outlier_sigma"),
            "saving": saving}


async def _test_details(row: dict[str, Any], control: Control) -> dict[str, Any]:
    """What the test cost against its estimate, and the rest of the run
    estimated again from that: each step scaled by what its test step cost
    against its own estimate."""
    from backend.app.ingestion.stages import TEST

    estimate = row["plan"].get("estimate") or {}
    stages = estimate.get("stages") or {}
    spent = {r["stage"]: float(r["usd"] or 0) for r in await control.all(
        "SELECT stage, sum(usd) AS usd FROM charges WHERE run_id = :r AND state = 'settled' GROUP BY stage", r=row["id"])}
    done = {s["name"] for s in await control.stages(row["id"]) if s["status"] in ("completed", "completed with warnings",
                                                                                "skipped")}
    test_spent = round(sum(v for k, v in spent.items() if k.startswith(TEST)), 4)
    test_estimate = _expected(estimate, lambda k: k.startswith(TEST))
    remaining, revised, scaled = 0.0, 0.0, []
    for name, usd in stages.items():
        if name.startswith(TEST) or name in done:
            continue
        expected = usd.get("expected", 0.0)
        tried = stages.get(TEST + name, {}).get("expected", 0.0)
        factor = spent.get(TEST + name, 0.0) / tried if tried > 0 and TEST + name in spent else 1.0
        if factor != 1.0:
            scaled.append({"step": name, "factor": round(factor, 2)})
        remaining += expected
        revised += expected * factor
    budget = await control.budget(row["id"])
    so_far = round(budget["spent"], 4) if budget else round(sum(spent.values()), 4)
    folder = Path(row["plan"]["documents"]) if row["plan"].get("documents") else None
    names = [Path(p).relative_to(folder).as_posix() if folder and Path(p).is_relative_to(folder) else p
             for p in row["state"].get("test_documents") or []]
    return {"kind": "test", "documents": names, "test_spent_usd": test_spent, "test_estimate_usd": test_estimate,
            "rest_estimate_usd": round(remaining, 2), "rest_revised_usd": round(revised, 2), "scaled_steps": scaled,
            "spent_usd": so_far, "projected_total_usd": round(so_far + revised, 2),
            "limit_usd": budget["cap"] if budget else None, "unknown_prices": estimate.get("unknown") or []}


@router.get("/runs/{run_id}/review")
async def review_details(run_id: str) -> dict[str, Any]:
    """The details of the review the run waits for: the chosen subset, the test
    run's results, or the classes of a prebuilt ontology. Other reviews have
    their own pages."""
    control = await Control.open()
    try:
        row = await control.one("SELECT * FROM runs WHERE id = :r", r=run_id)
        if row is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"There is no run {run_id}.")
        stage = (row["problem"] or {}).get("stage")
        if stage == "review-subset" and row["state"].get("selection"):
            return await _subset_details(row, control)
        if stage == "review-test":
            return await _test_details(row, control)
        if stage == "review-prebuilt":
            return await run_in_threadpool(_prebuilt_details, row)
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The run waits for no subset, test or prebuilt review.")
    finally:
        await control.close()


def _prebuilt_out(row: dict[str, Any]) -> Path:
    from backend.app.ingestion.stages import Context, prebuilt_folder

    if not (row["plan"].get("ontology") or {}).get("build"):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This run builds no prebuilt ontology.")
    return prebuilt_folder(Context(row["plan"], row["state"], output=Path(row["plan"]["output"])))


def _prebuilt_details(row: dict[str, Any]) -> dict[str, Any]:
    out = _prebuilt_out(row)
    if not (out / "review.json").is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The classes are not ready for the review yet.")
    look_alikes = out / "duplicates.md"
    return {"kind": "prebuilt", "title": row["plan"]["ontology"].get("title"),
            **json.loads((out / "review.json").read_text(encoding="utf-8")),
            "duplicates": look_alikes.read_text(encoding="utf-8") if look_alikes.is_file() else ""}


@router.get("/runs/{run_id}/prebuilt/additions.owl")
async def download_additions(run_id: str) -> FileResponse:
    control = await Control.open()
    try:
        row = await control.one("SELECT * FROM runs WHERE id = :r", r=run_id)
    finally:
        await control.close()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"There is no run {run_id}.")
    path = _prebuilt_out(row) / "additions.owl"
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "There is no additions.owl yet.")
    return FileResponse(path, media_type="application/rdf+xml", filename="additions.owl")


@router.get("/runs/{run_id}/evaluation")
async def evaluation(run_id: str) -> dict[str, Any]:
    """The results of the run's test set (`eval-questions`), once that step ran."""
    from backend.app.ingestion.stages import EVALUATION_REPORT

    control = await Control.open()
    try:
        row = await control.one("SELECT folder, plan FROM runs WHERE id = :r", r=run_id)
    finally:
        await control.close()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"There is no run {run_id}.")
    report = Path(row["folder"]) / EVALUATION_REPORT
    if not row["plan"].get("testset"):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This run has no test set.")
    if not report.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The questions have not been evaluated yet.")
    data = json.loads(report.read_text(encoding="utf-8"))
    k = (data.get("summary") or {}).get("k", 10)
    questions = [{"id": q.get("id"), "question": q.get("question"), "answer": (q.get("answer") or "")[:2000],
                  "recall": (q.get("retrieval") or {}).get(f"recall@{k}"),
                  "gold_missed": (q.get("retrieval") or {}).get("gold_missed") or [],
                  "answer_in_reply": (q.get("answers") or {}).get("answer_in_reply"),
                  "answer_found": (q.get("answers") or {}).get("answer_found"),
                  "cost_usd": q.get("cost_usd"), "seconds": q.get("seconds")}
                 for q in data.get("questions") or []]
    return {"testset": Path(row["plan"]["testset"]).name, "summary": data.get("summary") or {}, "questions": questions}


async def _run_models(run_id: str) -> dict[str, Any]:
    """The models file the run copied when it started."""
    control = await Control.open()
    try:
        row = await control.one("SELECT folder FROM runs WHERE id = :r", r=run_id)
    finally:
        await control.close()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"There is no run {run_id}.")
    path = Path(row["folder"]) / "models.yaml"
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else get_settings().models_config


# --- routes: publish to a server ------------------------------------------------------
#
# The address is in .env (YEGI_SERVER_DATABASE_URL), read by this service only,
# and never returned. A publish runs here, in the background: its lines go to
# the run's events and log. The button is the user's yes.

class PublishRequest(BaseModel):
    dry_run: bool = True
    replace_in_place: bool = False
    private_confirmed: bool = False


_publishing: set[asyncio.Task] = set()


def _publish_refused(exc: Exception) -> HTTPException:
    from backend.app.ingestion.server_publish import scrub
    return HTTPException(status.HTTP_409_CONFLICT, ui_words.for_ui(scrub(str(exc))))


@router.get("/server")
async def server_state() -> dict[str, Any]:
    from backend.app.ingestion import server_publish as sp
    try:
        out = await sp.status()
    except IngestError as exc:
        return {"configured": True, "error": sp.scrub(str(exc))}
    out["publishing"] = any(not t.done() for t in _publishing)
    return out


@router.post("/runs/{run_id}/publish")
async def publish_run(run_id: str, body: PublishRequest) -> dict[str, Any]:
    from backend.app.ingestion import publishing
    from backend.app.ingestion import server_publish as sp

    if any(not t.done() for t in _publishing):
        raise HTTPException(status.HTTP_409_CONFLICT, "A publish is already running.")
    control = await Control.open()
    try:
        run = await publishing.graph_run(control, run_id)
        config = ui_settings.effective_config(_base_config(), await _stored(control))
        opts = sp.options_for(run["plan"] if run else None, config, replace_in_place=body.replace_in_place,
                              private_confirmed=body.private_confirmed)
        report = await publishing.dry_run(control, run, opts)
    except IngestError as exc:
        await control.close()
        raise _publish_refused(exc) from None
    if body.dry_run or report.refusals:
        await control.close()
        return {"text": report.text(), "refusals": report.refusals, "started": False,
                "ocre_classes": (report.facts.get("local") or {}).get("ocre_classes", 0)}

    async def work() -> None:
        try:
            await publishing.publish(control, run, opts)
        except BaseException:  # recorded in the run's events by publishing.publish
            pass
        finally:
            await control.close()

    task = asyncio.create_task(work())
    _publishing.add(task)
    task.add_done_callback(_publishing.discard)
    return {"text": report.text(), "refusals": [], "started": True}


@router.post("/server/rollback")
async def server_rollback() -> dict[str, Any]:
    from backend.app.ingestion import publishing

    if any(not t.done() for t in _publishing):
        raise HTTPException(status.HTTP_409_CONFLICT, "A publish is running.")
    control = await Control.open()
    lines: list[str] = []
    try:
        run = await publishing.graph_run(control, None)
        await publishing.roll_back(control, run, echo=lines.append)
    except IngestError as exc:
        raise _publish_refused(exc) from None
    finally:
        await control.close()
    return {"output": "\n".join(lines)}


@router.get("/server/check")
async def server_check() -> dict[str, Any]:
    """The server's state and what to do (Settings -> Ingestion -> Server). Never the address."""
    from backend.app.ingestion import server_publish as sp

    return await sp.check_server()


class PrepareRequest(BaseModel):
    confirmed: bool = False


@router.post("/server/prepare")
async def server_prepare(body: PrepareRequest) -> dict[str, Any]:
    """Create or migrate YEGI's tables on the server: only with the user's yes."""
    from backend.app.ingestion import server_publish as sp

    if not body.confirmed:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Preparing the server needs your yes.")
    if any(not t.done() for t in _publishing):
        raise HTTPException(status.HTTP_409_CONFLICT, "A publish is running.")
    lines: list[str] = []
    try:
        state = await sp.prepare_server(say=lines.append)
    except IngestError as exc:
        raise _publish_refused(exc) from None
    return state | {"output": "\n".join(lines)}


@router.post("/runs/{run_id}/{action}")
async def act(run_id: str, action: str, body: ActionRequest | None = None) -> dict[str, Any]:
    b = body or ActionRequest()
    if action not in LONG | SHORT:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"There is no action {action}.")
    args = [action, run_id]
    if action == "approve":
        args += [*(["--apply-edits"] if b.apply_edits else []), *(["--unprotected"] if b.unprotected else []),
                 *(["--gpu-hours", str(b.gpu_hours)] if b.gpu_hours else [])]
    elif action == "resume":
        args += [*(["--max-cost-usd", str(b.max_cost_usd)] if b.max_cost_usd else []),
                 *(["--no-cost-limit"] if b.no_cost_limit else []), *(["--accept-folder"] if b.accept_folder else [])]
        for choice in b.removed_class:
            args += ["--removed-class", choice]
    elif action == "preview-again":
        if b.outlier_sigma is None:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Give outlier_sigma.")
        args += ["--outlier-sigma", str(b.outlier_sigma)]
    elif action == "resolve" and b.charged is not None:
        args.append("--charged" if b.charged else "--not-charged")
    if action in LONG:
        await _keys_ready(await _run_models(run_id), resuming=action == "resume")
        log = _runs_dir() / "ui" / run_id / "actions.log"
        process = _spawn(_cli(*args), log, {"YEGI_ACTION_FROM": "browser"})  # the run log names who approved
        for _ in range(6):  # most refusals come at once: show them
            await asyncio.sleep(0.5)
            if process.poll() is not None:
                break
        code = process.poll()
        if code not in (None, 0, 3):
            said = _tail(log, 8).splitlines()
            raise HTTPException(status.HTTP_409_CONFLICT, ui_words.for_ui(said[-1]) if said else f"{action} failed")
        return {"run": run_id, "action": action, "started": True, "finished": code is not None}
    code, out, err = await _run(_cli(*args), timeout=300)
    text = (out + err).strip()
    if code not in (0, 3):
        raise HTTPException(status.HTTP_409_CONFLICT, ui_words.for_ui(text.splitlines()[-1]) if text else f"{action} failed")
    return {"run": run_id, "action": action, "output": ui_words.for_ui(text)}


# --- routes: files uploaded in the browser --------------------------------------------
#
# For permanent ingestion from a computer the documents folder is not attached
# to (or a few files): uploads go to a folder of their own, and a run is then
# started on it like on any folder. Each file is streamed to disk, never held in
# memory, and refused when it would leave less than the free disk a run needs.

UPLOAD_KINDS = {".pdf", ".txt", ".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".parquet"}
_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def _upload_name(name: str, what: str) -> str:
    name = name.strip()
    if not name or name in (".", "..") or name.startswith(".") or _UNSAFE.search(name) or len(name) > 120:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{what} {name!r} cannot be used: no slashes, no leading dot, "
                                                         "at most 120 characters.")
    return name


def _upload_folder(name: str) -> Path:
    root = roots()["uploads"]
    folder = (root / _upload_name(name, "The folder name")).resolve()
    if folder.parent != root:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{name} is outside the uploads folder")
    return folder


def upload_limits() -> tuple[int, int]:
    """(largest file, free disk to keep), in bytes, from the settings."""
    from backend.app.ingestion.engine import settings_for_runs

    settings = settings_for_runs()
    return (int(settings.get("upload_max_mb", 2048)) * 2**20, int(settings.get("min_free_disk_mb", 500)) * 10**6)


async def _runs_reading(folder: Path) -> list[str]:
    control = await Control.open()
    try:
        rows = await control.all("SELECT id, plan FROM runs WHERE finished_at IS NULL AND status NOT IN "
                                 "('completed', 'completed with warnings', 'cancelled')")
    finally:
        await control.close()
    return [r["id"] for r in rows for key in ("documents", "tables")
            if (r["plan"] or {}).get(key) and Path(r["plan"][key]).resolve().is_relative_to(folder)]


@router.get("/uploads")
async def uploads() -> dict[str, Any]:
    root = roots()["uploads"]
    found = []
    if root.is_dir():
        for folder in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            files = [{"name": f.name, "size": f.stat().st_size} for f in sorted(folder.iterdir())
                     if f.is_file() and not f.name.startswith(".")]
            found.append({"name": folder.name, "files": files, "size": sum(f["size"] for f in files)})
    largest, keep = upload_limits()
    return {"root": str(root), "folders": found, "largest_file": largest,
            "free": max(0, shutil.disk_usage(root if root.is_dir() else root.parent).free - keep) if
            (root if root.is_dir() else root.parent).exists() else None}


# Bytes still to come for each upload in progress (its declared length minus what
# it has written). One process serves the uploads, so this is every upload; a
# new one may only use the free disk the others have not claimed.
_INCOMING: dict[str, int] = {}
_RECHECK_EVERY = 8 * 2**20  # an upload with no declared length checks the disk this often


def _claimed(own: str) -> int:
    return sum(v for k, v in _INCOMING.items() if k != own)


def place_new(part: Path, target: Path) -> None:
    """Moves the finished upload to its name, never replacing a file: a hard link
    fails if the name exists. Where links are not possible, the file is copied to
    a name opened with O_EXCL (which also fails if it exists). FileExistsError when
    the name is taken; `part` stays for the caller to remove."""
    try:
        os.link(part, target)
    except FileExistsError:
        raise
    except OSError:  # no hard links here (some network or Windows shares)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(target, flags, 0o644)
        try:
            with os.fdopen(fd, "wb") as out, part.open("rb") as src:
                shutil.copyfileobj(src, out, 2**20)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    part.unlink(missing_ok=True)


def clean_upload_parts() -> int:
    """Removes what unfinished uploads left (`.<hex>.part`), when the service
    starts: no upload is in progress then. Returns how many were removed."""
    root = roots()["uploads"]
    removed = 0
    if root.is_dir():
        for part in root.glob("*/.*.part"):
            try:
                part.unlink()
                removed += 1
            except OSError:
                pass
    return removed


@router.put("/uploads/{folder}/{name}")
async def upload_file(folder: str, name: str, request: Request) -> dict[str, Any]:
    """One file, streamed. A file already there is not replaced: delete it first.
    Free disk that other uploads in progress will need is not used."""
    import secrets

    target_folder = _upload_folder(folder)
    name = _upload_name(name, "The file name")
    if Path(name).suffix.lower() not in UPLOAD_KINDS:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{name}: only {', '.join(sorted(UPLOAD_KINDS))} files are read.")
    if await _runs_reading(target_folder):
        raise HTTPException(status.HTTP_409_CONFLICT, "An unfinished run reads this folder; upload to another one.")
    target = target_folder / name
    if target.exists():
        raise HTTPException(status.HTTP_409_CONFLICT, f"{folder}/{name} is there already; delete it first to replace it.")
    largest, keep = upload_limits()
    target_folder.mkdir(parents=True, exist_ok=True)
    me = secrets.token_hex(4)
    room = shutil.disk_usage(target_folder).free - keep - _claimed(me)
    limit = min(largest, max(0, room))
    declared_header = request.headers.get("content-length")
    declared = int(declared_header) if declared_header and declared_header.isdigit() else None
    if declared is not None and declared > limit:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, _no_room(declared, largest, room, _claimed(me)))
    _INCOMING[me] = declared or 0  # claimed before the first await that reads the body
    part = target_folder / f".{me}.part"
    size, checked = 0, 0
    try:
        with part.open("wb") as out:
            async for piece in request.stream():
                size += len(piece)
                if size > limit:
                    raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, _no_room(None, largest, room, _claimed(me)))
                out.write(piece)
                if declared is not None:
                    _INCOMING[me] = max(0, declared - size)
                elif size - checked >= _RECHECK_EVERY:  # no length given: the others' claims still hold
                    checked = size
                    out.flush()
                    if shutil.disk_usage(target_folder).free - keep - _claimed(me) < 0:
                        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE,
                                            _no_room(None, largest, 0, _claimed(me)))
        if size == 0:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "The file is empty.")
        try:
            await run_in_threadpool(place_new, part, target)
        except FileExistsError:  # another upload of the same name finished first
            raise HTTPException(status.HTTP_409_CONFLICT, f"{folder}/{name} is there already.") from None
    finally:
        _INCOMING.pop(me, None)
        part.unlink(missing_ok=True)
    return {"folder": target_folder.name, "name": name, "size": size}


def _no_room(size: int | None, largest: int, room: int, others: int = 0) -> str:
    what = f"The file ({size / 2**20:,.0f} MB)" if size else "The file"
    if room < largest:
        waiting = (f", after {others / 2**20:,.0f} MB kept for the uploads in progress" if others else "")
        return (f"{what} does not fit: {max(0, room) / 2**20:,.0f} MB can be used before the disk is too full for a "
                f"run (ingestion.min_free_disk_mb){waiting}. Free some space first, or wait for them.")
    return f"{what} is larger than {largest / 2**20:,.0f} MB (ingestion.upload_max_mb)."


@router.delete("/uploads/{folder}/{name}")
async def delete_upload(folder: str, name: str) -> dict[str, Any]:
    target_folder = _upload_folder(folder)
    target = target_folder / _upload_name(name, "The file name")
    if await _runs_reading(target_folder):
        raise HTTPException(status.HTTP_409_CONFLICT, "An unfinished run reads this folder.")
    if not target.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"There is no {folder}/{name}.")
    target.unlink()
    return {"deleted": f"{folder}/{name}"}


@router.delete("/uploads/{folder}")
async def delete_upload_folder(folder: str) -> dict[str, Any]:
    """The uploaded files only. Documents and tables already in the graph stay:
    the graph keeps their text and rows."""
    target = _upload_folder(folder)
    if busy := await _runs_reading(target):
        raise HTTPException(status.HTTP_409_CONFLICT, f"Run {busy[0]} is unfinished and reads this folder.")
    if not target.is_dir():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"There is no upload folder {folder}.")
    await run_in_threadpool(shutil.rmtree, target)
    return {"deleted": folder}


# --- routes: the table metadata under review --------------------------------------------

TABLE_METADATA_MAX = 2 * 1024 * 1024  # one table's Markdown file; they are a few kB


async def _table_review(run_id: str, *, editing: bool) -> tuple[dict[str, Any], Path]:
    from backend.app.ingestion.stages import TABLE_METADATA

    control = await Control.open()
    try:
        row = await control.one("SELECT * FROM runs WHERE id = :r", r=run_id)
    finally:
        await control.close()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"There is no run {run_id}.")
    folder = Path(row["folder"]) / TABLE_METADATA
    if not folder.is_dir():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This run has no table metadata to review.")
    waiting = row["status"] == "awaiting user" and (row["problem"] or {}).get("stage") == "review-table-metadata"
    if editing and (not waiting or (row["lease_until"] and row["lease_until"] > datetime.now(UTC))):
        raise HTTPException(status.HTTP_409_CONFLICT, "The table metadata can be changed only while its review is waiting.")
    return row, folder


@router.get("/runs/{run_id}/table-metadata")
async def table_metadata(run_id: str) -> dict[str, Any]:
    """The tables' Markdown files, and which you changed since they were written."""
    from backend.app.ingestion.stages import changed_table_metadata

    row, folder = await _table_review(run_id, editing=False)
    changed = set(changed_table_metadata(folder.parent, row["state"].get("table_metadata") or {}))
    files = [{"name": p.name, "table": p.stem, "changed": p.name in changed,
              "text": p.read_text(encoding="utf-8", errors="replace")} for p in sorted(folder.glob("*.md"))]
    return {"folder": str(folder), "files": files}


class TableMetadataText(BaseModel):
    text: str = Field(..., max_length=TABLE_METADATA_MAX)


@router.put("/runs/{run_id}/table-metadata/{name}")
async def save_table_metadata(run_id: str, name: str, body: TableMetadataText) -> dict[str, Any]:
    """Saves one table's edited Markdown. It is checked when the review is
    approved with apply_edits; until then nothing in the graph changes."""
    _, folder = await _table_review(run_id, editing=True)
    target = folder / name
    if "/" in name or "\\" in name or not name.endswith(".md") or not target.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"{name} is not one of the run's table files.")
    atomic_write_text(target, body.text)
    return {"name": name, "size": len(body.text.encode("utf-8"))}


# --- routes: the ontology under review ------------------------------------------------

async def _reviewed(run_id: str, *, editing: bool) -> tuple[dict[str, Any], Path]:
    control = await Control.open()
    try:
        row = await control.one("SELECT * FROM runs WHERE id = :r", r=run_id)
    finally:
        await control.close()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"There is no run {run_id}.")
    folder = row["state"].get("ontology")
    if not folder:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This run has no ontology to review yet.")
    stage = (row["problem"] or {}).get("stage") or ""
    if editing and (row["status"] != "awaiting user" or not (stage.endswith("ontology") or stage == "review-table-classes")
                    or (row["lease_until"] and row["lease_until"] > datetime.now(UTC))):
        raise HTTPException(status.HTTP_409_CONFLICT, "The ontology can be changed only while its review is waiting.")
    return row, Path(folder)


def _label(rec: dict[str, Any], iri: str) -> str:
    return (rec.get("labels") or [rec.get("name") or iri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]])[0]


@router.get("/runs/{run_id}/ontology")
async def ontology(run_id: str, q: str = "", new_only: bool = True, offset: int = Query(0, ge=0),
                   limit: int = Query(200, ge=1, le=1000)) -> dict[str, Any]:
    from backend.app.ingestion.stages import _classes
    from backend.app.services import folder_io
    from backend.app.services.ontology_edits import named_parents

    row, folder = await _reviewed(run_id, editing=False)
    data = folder_io.read_merged_json(folder)
    classes = data.get("classes_dict") or {}
    before = row["state"].get("ontology_before")
    try:
        new = set(classes) - set(_classes(before)) if before else {k for k, r in classes.items() if not r.get("sources")}
    except OSError:
        new = {k for k, r in classes.items() if not r.get("sources")}
    wanted = q.strip().lower()
    chosen = [k for k in classes if (k in new or not new_only) and (not wanted or wanted in _label(classes[k], k).lower())]
    chosen.sort(key=lambda k: (k not in new, _label(classes[k], k).lower()))
    page = chosen[offset:offset + limit]
    return {"folder": folder.name, "total": len(classes), "new": len(new), "matching": len(chosen),
            "classes": [{"iri": k, "label": _label(classes[k], k), "new": k in new,
                         "comment": (classes[k].get("comments") or [""])[0][:400],
                         "parents": [{"iri": p, "label": _label(classes.get(p) or {}, p)}
                                     for p in named_parents(classes[k])]} for k in page]}


@router.post("/runs/{run_id}/ontology/edits")
async def ontology_edits(run_id: str, body: EditsRequest) -> dict[str, Any]:
    """All or nothing, into a new version folder; the run then reviews that one."""
    from backend.app.services import folder_io, versioning
    from backend.app.services.ontology_edits import OntologyEditError, reject_class, set_parents, set_text

    _, folder = await _reviewed(run_id, editing=True)
    data = folder_io.read_merged_json(folder)
    done = []
    try:
        for e in body.edits:
            rec = (data.get("classes_dict") or {}).get(e.iri)
            if rec is None:
                raise OntologyEditError(f"{e.iri} is not a class in this ontology")
            name = _label(rec, e.iri)
            if e.op == "reject":
                reject_class(data, e.iri, move_children_to=e.move_children_to)
                done.append(f"rejected {name}")
            elif e.op == "rename":
                if not (e.label or "").strip():
                    raise OntologyEditError(f"{name}: the new label is empty")
                set_text(data, e.iri, "label", rec.get("labels") or [], [e.label.strip()])
                done.append(f"renamed {name} to {e.label.strip()}")
            else:
                if not e.parent:
                    raise OntologyEditError(f"{name}: choose the new parent")
                set_parents(data, e.iri, [e.parent])
                done.append(f"moved {name} under {_label(data['classes_dict'][e.parent], e.parent)}")
    except OntologyEditError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Nothing was changed: {exc}") from exc
    out = versioning.new_version_dir(folder.parent, "edited")
    folder_io.save_ontology(out, data)
    versioning.write_manifest(out, operation="edited", parent_version=folder, extra={"changes": done})
    versioning.write_stats(out, {"counts": folder_io.count_entities(data)})
    versioning.ensure_audit_log(out)
    control = await Control.open()
    try:
        await control.update(run_id, state={"ontology": str(out)})
        await control.event(run_id, "edits", f"your changes in the review are in {out}", details={"changes": done})
    finally:
        await control.close()
    return {"folder": out.name, "changes": done}


@router.get("/runs/{run_id}/ontology/merged.owl")
async def download_owl(run_id: str) -> FileResponse:
    _, folder = await _reviewed(run_id, editing=False)
    return FileResponse(folder / "merged.owl", media_type="application/rdf+xml", filename=f"{folder.name}.owl")


# Measured: parsing RDF/XML with rdflib takes about 8 times the file's size in
# memory (a 21 MB merged.owl: 167 MB). Comparing an upload holds two graphs, the
# reference copy and the upload, so the limit leaves room for both.
OWL_MEMORY_PER_BYTE = 10
OWL_MEMORY_SHARE = 0.8         # of the memory free now; the rest stays for running runs
OWL_UPLOAD_MAX = 500 * 2**20   # whatever the memory
OWL_UNKNOWN_MEMORY = 100 * 2**20  # when free memory cannot be read
_UPLOADS = asyncio.Lock()      # one comparison at a time: two would need twice the memory


def _mb(n: int) -> str:
    return f"{n / 2**20:,.0f} MB" if n < 2**30 else f"{n / 2**30:,.1f} GB"


def free_memory() -> int | None:
    """Bytes free for this service now: the container's limit minus what it uses,
    when it has one, and never more than the host has free. None when unknown."""
    from backend.app.ingestion import machine

    host = machine.host_memory()
    group = machine.container()
    if group is not None and group.memory_limit:
        used = machine.memory_used(group) if group.memory_file else group.memory_used
        free = group.memory_limit - (used or 0)
        return max(0, min(free, host[0]) if host else free)
    return host[0] if host else None


def _reference_size(folder: Path) -> int:
    """Uncompressed size of the copy an upload is compared with."""
    from backend.app.services import folder_io

    exported = folder / folder_io.EXPORTED_OWL
    if exported.exists():
        with exported.open("rb") as fh:  # gzip keeps the size (mod 4 GB) in its last 4 bytes
            fh.seek(-4, os.SEEK_END)
            return int.from_bytes(fh.read(4), "little")
    owl = folder / folder_io.MERGED_OWL
    return owl.stat().st_size if owl.exists() else 0


def owl_upload_limit(folder: Path) -> tuple[int, str]:
    """(largest upload in bytes, why). Set by the memory free now."""
    free = free_memory()
    if free is None:
        return OWL_UNKNOWN_MEMORY, "the free memory cannot be read here"
    limit = int(free * OWL_MEMORY_SHARE / OWL_MEMORY_PER_BYTE) - _reference_size(folder)
    why = (f"{_mb(free)} of memory is free in the ingestion service, and comparing an OWL file with the "
           f"ontology under review holds both in memory, about {OWL_MEMORY_PER_BYTE} times their size")
    return max(0, min(limit, OWL_UPLOAD_MAX)), why


def _too_large(size: int | None, limit: int, why: str) -> HTTPException:
    this = f"This file is {_mb(size)}" if size is not None else "This file is larger than that"
    return HTTPException(status.HTTP_413_CONTENT_TOO_LARGE,
                         f"{this}; at most {_mb(limit)} can be compared now: {why}. Give the ingestion container "
                         f"more memory (Docker Desktop: Settings, Resources), stop other programs, or make the "
                         f"changes with reject, rename and move on this page.")


def _place(source: Path, target: Path) -> None:
    """Put `source` at `target` in one step, also from another disk or volume."""
    import shutil

    try:
        os.replace(source, target)
    except OSError:  # another device: copy next to the target, then rename
        nearby = target.with_name(target.name + ".upload")
        shutil.copyfile(source, nearby)
        os.replace(nearby, target)
        source.unlink(missing_ok=True)


def place_owl(folder: Path, received: Path) -> Any:
    """Put an edited merged.owl in the reviewed folder and list its changes (they
    are applied only when the review is approved with apply_edits). A file that
    cannot be compared leaves the ontology as it was. Used by the upload and by
    `ingest ontology-file --put`."""
    from backend.app.services import folder_io
    from backend.app.services.ontology_edits import find_edits

    target = folder / folder_io.MERGED_OWL
    before = target.with_name(target.name + ".before-upload")
    if target.exists():
        os.replace(target, before)
    try:
        _place(received, target)
        changes = find_edits(folder)
    except BaseException:
        if before.exists():
            os.replace(before, target)
        raise
    before.unlink(missing_ok=True)
    return changes


@router.put("/runs/{run_id}/ontology/merged.owl")
async def upload_owl(run_id: str, request: Request) -> dict[str, Any]:
    """The file edited in Protégé. Streamed to a file in the run's folder (never
    held in memory), refused above what the memory free now can compare, and read
    once, by the comparison. The changes are listed, and applied only when the
    review is approved with apply_edits; a file that cannot be read leaves the
    ontology as it was."""
    import secrets

    from backend.app.services.ontology_edits import OntologyEditError

    row, folder = await _reviewed(run_id, editing=True)
    limit, why = owl_upload_limit(folder)
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise _too_large(int(declared), limit, why)
    if _UPLOADS.locked():
        raise HTTPException(status.HTTP_409_CONFLICT, "Another OWL file is being compared; try again when it is done.")
    async with _UPLOADS:
        run_folder = Path(row["folder"])
        run_folder.mkdir(parents=True, exist_ok=True)
        received = run_folder / f"upload-{secrets.token_hex(4)}.owl.part"
        size = 0
        try:
            with received.open("wb") as out:
                async for piece in request.stream():
                    size += len(piece)
                    if size > limit:
                        raise _too_large(None, limit, why)
                    out.write(piece)
            if size == 0:
                raise HTTPException(status.HTTP_400_BAD_REQUEST, "Send the OWL file.")
            try:
                changes = await run_in_threadpool(place_owl, folder, received)
            except OntologyEditError as exc:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                    f"This is not an OWL (RDF/XML) file YEGI can compare: {exc}") from exc
        finally:
            received.unlink(missing_ok=True)
    return {"changes": changes.lines(), "unsupported": list(changes.unsupported), "size": size}


# --- routes: documents ------------------------------------------------------------------

@router.get("/documents")
async def documents(status_filter: str | None = Query(None, alias="status")) -> dict[str, Any]:
    from backend.app.services.db_document_lifecycle import list_documents

    try:
        docs = await list_documents(status=status_filter, limit=5000)
    finally:
        from backend.app.db.engine import dispose_engine

        await dispose_engine()
    control = await Control.open()
    try:
        last = await control.one("SELECT id, plan FROM runs ORDER BY created_at DESC LIMIT 1")
        not_read = await control.all("SELECT path, status, reason FROM items WHERE run_id = :r AND status <> 'eligible' "
                                     "ORDER BY path LIMIT 500", r=last["id"]) if last else []
        busy = await control.one("SELECT id FROM runs WHERE finished_at IS NULL AND status NOT IN "
                                 "('completed', 'completed with warnings', 'cancelled') LIMIT 1")
    finally:
        await control.close()
    return {"documents": docs, "not_read": not_read, "last_run": last["id"] if last else None,
            "last_run_folders": _relative_folders(last["plan"]) if last else None,
            "run_unfinished": busy["id"] if busy else None}


def _relative_folders(plan: dict[str, Any]) -> dict[str, str | None]:
    """The run's folders as the UI names them (relative to their root), so a new
    run can be started on the same ones; None when outside the roots."""
    base, out = roots(), {}
    for key in ("documents", "tables"):
        path = Path(plan[key]).resolve() if plan.get(key) else None
        rel = path.relative_to(base[key]).as_posix() if path and path.is_relative_to(base[key]) else None
        out[key] = "" if rel == "." else rel
    return out


async def _no_unfinished_run() -> None:
    """Changing the live graph while a run is unfinished: publishing the run would
    undo the change."""
    control = await Control.open()
    try:
        busy = await control.one("SELECT id FROM runs WHERE finished_at IS NULL AND status NOT IN "
                                 "('completed', 'completed with warnings', 'cancelled') LIMIT 1")
    finally:
        await control.close()
    if busy:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Run {busy['id']} is unfinished; finish or cancel it first.")


async def _on_the_graph(work: Any) -> Any:
    from backend.app.db.engine import dispose_engine

    try:
        return await work
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    finally:
        await dispose_engine()


@router.get("/tables")
async def data_tables() -> dict[str, Any]:
    """The data tables in the live graph."""
    from backend.app.services.structured.table_admin import list_tables

    return {"tables": await _on_the_graph(list_tables())}


@router.get("/tables/{name}/metadata", response_class=PlainTextResponse)
async def data_table_metadata(name: str) -> str:
    """One table's metadata, as the Markdown the review shows."""
    from backend.app.services.structured.table_admin import table_markdown

    return await _on_the_graph(table_markdown(name))


@router.get("/tables/{name}/impact")
async def data_table_impact(name: str) -> dict[str, Any]:
    """What deleting the table changes. Reads only."""
    from backend.app.services.structured.table_admin import deletion_impact

    return await _on_the_graph(deletion_impact(name))


@router.delete("/tables/{name}")
async def delete_data_table(name: str) -> dict[str, Any]:
    """Removes the table, its metadata and its links; the file is never touched.
    Not while a run is unfinished: publishing it would bring the table back."""
    from backend.app.services.structured.table_admin import delete_table

    await _no_unfinished_run()
    return await _on_the_graph(delete_table(name))


@router.get("/documents/{iri:path}/impact")
async def document_impact(iri: str, hard: bool = False) -> dict[str, Any]:
    """What deleting the document would change and keep. Reads only."""
    from backend.app.services.db_document_lifecycle import deletion_impact

    return await _on_the_graph(deletion_impact(iri, hard=hard))


@router.post("/documents/{iri:path}/restore")
async def restore_document(iri: str) -> dict[str, Any]:
    """A soft-deleted document, its passages, tables and artifacts are used again,
    from what is stored: no model calls for the document itself. Synonyms are
    refreshed afterwards, as after a delete; pairs judged before are not judged
    again."""
    from backend.app.services.db_document_lifecycle import restore_document as restore

    await _no_unfinished_run()
    return await _on_the_graph(restore(iri))


@router.delete("/documents/{iri:path}")
async def delete_document(iri: str, hard: bool = False) -> dict[str, Any]:
    """Removes it from YEGI; the original file is never touched. Information other
    documents support stays. Not while a run is unfinished: publishing it would
    bring the document back."""
    await _no_unfinished_run()
    code, out, err = await _run([sys.executable, "-m", "backend.app.cli", "delete-document", "--iri", iri,
                                 *(["--hard"] if hard else [])], timeout=600)
    text = (out + err).strip()
    if code != 0:
        raise HTTPException(status.HTTP_409_CONFLICT, text.splitlines()[-1] if text else "The document was not deleted.")
    return {"deleted": iri, "hard": hard, "output": text}
