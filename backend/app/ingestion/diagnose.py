"""`diagnose`: what this installation can see, for a user without Python on
their computer (`docker compose run --rm ingestion diagnose`). Read-only: it
creates nothing, sends nothing and never prints a key, a password or a
document's text. Exit code 1 when something needed is missing."""
from __future__ import annotations

import asyncio
import os
import platform
import shutil
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import make_url

from backend.app.core.config import (
    REPO_ROOT,
    app_config_path,
    cache_root,
    config_file,
    get_settings,
    models_config_path,
)
from backend.app.ingestion import machine

OK, WARN, FAIL = "ok", "warn", "FAIL"
KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY", "DEEPINFRA_API_KEY", "MODAL_TOKEN_ID",
        "LANGSMITH_API_KEY", "BEARER_TOKEN")


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []

    def add(self, status: str, what: str, detail: str) -> None:
        self.rows.append((status, what, detail))

    @property
    def failed(self) -> bool:
        return any(s == FAIL for s, _, _ in self.rows)

    def lines(self) -> list[str]:
        width = max((len(w) for _, w, _ in self.rows), default=0)
        return [f"  {s:<4}  {w:<{width}}  {d}" for s, w, d in self.rows]


def _where(dsn: str) -> str:
    """Host, port and database name, never the user or password."""
    u = make_url(dsn)
    return f"{u.host or 'local socket'}:{u.port or 5432}/{u.database}"


def _machine(r: Report) -> None:
    in_container = Path("/.dockerenv").exists()
    r.add(OK, "system", f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"
                        f"{', in a container' if in_container else ''}"
                        f"{', app ' + os.environ['YEGI_COMMIT'][:12] if os.environ.get('YEGI_COMMIT') else ''}")
    group = machine.container()
    host = machine.host_memory()
    free, total = machine.limit_memory((host[0] >> 20, host[1] >> 20) if host else (-1, -1), group)
    if total >= 0:
        source = "container limit" if group and group.memory_limit else "computer"
        r.add(OK if free >= 600 else WARN, "memory", f"{total:,} MB ({source}), {free:,} MB free"
              + ("" if free >= 600 else "; a build may not fit: see the readiness report of `ingest start`"))
    else:
        r.add(WARN, "memory", "cannot be read on this system")
    quota = group.cpus if group else None
    r.add(OK, "CPUs", f"{machine.cpus(group):g}" + (" (container limit)" if quota else ""))


def _folder(r: Report, what: str, path: Path, *, write: bool) -> None:
    if not path.exists():
        r.add(FAIL if write else WARN, what, f"{path} does not exist")
        return
    readable = os.access(path, os.R_OK | os.X_OK)
    writable = os.access(path, os.W_OK)
    free = shutil.disk_usage(path).free >> 20
    problems = ([] if readable else ["cannot be read"]) + (["cannot be written"] if write and not writable else [])
    if not problems and what == "documents":
        try:
            with os.scandir(path) as it:
                entries = sum(1 for e in it if not e.name.startswith("."))
            problems = [] if entries else ["is empty (is the right folder attached?)"]
        except OSError as exc:
            problems = [f"cannot be listed ({exc.strerror})"]
    r.add(FAIL if problems and (write or (what == "documents" and "cannot" in problems[0])) else WARN if problems else OK,
          what, f"{path} " + ("; ".join(problems) if problems else f"({free:,} MB free{'' if writable else ', read-only'})"))


def _folders(r: Report) -> None:
    from backend.app.services.core_ontologies import CORE

    runs = settings_value("ingestion", "runs_dir") or ".runs/ingest"
    documents = Path(os.environ.get("YEGI_DOCUMENTS_DIR") or "/data/documents")
    if documents.exists() or os.environ.get("YEGI_DOCUMENTS_DIR"):
        _folder(r, "documents", documents, write=False)
    tables = Path(os.environ.get("YEGI_TABLES_DIR") or "/data/tables")
    if tables.exists() or os.environ.get("YEGI_TABLES_DIR"):
        _folder(r, "tables", tables, write=False)
    _folder(r, "cache", cache_root(), write=True)
    for what, path in (("runs", REPO_ROOT / runs), ("ontologies", REPO_ROOT / "output_ontologies")):
        if path.exists() or not Path("/.dockerenv").exists():
            _folder(r, what, path, write=True)
    missing = [f for f in CORE if not (REPO_ROOT / f).exists()]
    r.add(FAIL if missing else OK, "core ontologies",
          f"missing: {', '.join(missing)}" if missing else f"{len(CORE)} files")


def settings_value(section: str, key: str) -> Any:
    try:
        return (get_settings().app_config.get(section) or {}).get(key)
    except Exception:
        return None


def _settings(r: Report) -> None:
    for what, path in (("settings", app_config_path()), ("models", models_config_path())):
        try:
            used = config_file(path)
            r.add(OK, what, str(used) + (" (the shipped example)" if used.name.endswith(".example.yaml") else ""))
        except Exception as exc:
            r.add(FAIL, what, f"{path}: {type(exc).__name__}")
    s = get_settings()
    present = [k for k in KEYS if getattr(s, k.lower(), None)]
    r.add(OK if "BEARER_TOKEN" in present else FAIL, "keys set", ", ".join(present) or "none"
          + "  (names only; values are never shown)")
    from backend.app.core.token_check import MAKE_ONE, token_problem

    problem = token_problem(s.bearer_token)
    r.add(FAIL if problem else OK, "bearer token", f"{problem} {MAKE_ONE}" if problem else
          "long enough and not the example's placeholder (the value is never shown)")


async def _database(r: Report, what: str, dsn: str | None, *, required: bool, graph: bool = False) -> None:
    from backend.app.ingestion.databases import connect

    if not dsn:
        r.add(FAIL if required else WARN, what, "not set")
        return
    try:
        async with asyncio.timeout(15), connect(dsn) as con:
            version = (await con.execute(text("SHOW server_version"))).scalar()
            vector = (await con.execute(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'"))).scalar()
            size = (await con.execute(text("SELECT pg_database_size(current_database())"))).scalar() or 0
    except Exception as exc:
        message = str(exc).splitlines()[0][:160] if str(exc) else type(exc).__name__
        missing = "does not exist" in message
        r.add(WARN if missing and not required else FAIL, what, f"{_where(dsn)}: "
              + ("not created yet; the first run creates it" if missing and not required else message))
        return
    detail = (f"{_where(dsn)}: Postgres {version}" + (f", pgvector {vector or 'not installed'}" if graph else "")
              + f", {size >> 20:,} MB")
    status = OK if vector or not graph else FAIL
    if graph:
        from backend.app.services.schema_check import OK as SCHEMA_OK
        from backend.app.services.schema_check import _Last, check_schema

        if await check_schema() != SCHEMA_OK:
            status, detail = WARN, f"{detail}; {_Last.message}"
    r.add(status, what, detail)


async def _databases(r: Report) -> None:
    from backend.app.ingestion.control import control_dsn

    s = get_settings()
    await _database(r, "graph database", s.database_url, required=True, graph=True)
    await _database(r, "conversations", s.conversations_database_url, required=False)
    try:
        control = control_dsn()
    except Exception:
        control = None
    await _database(r, "control database", control, required=False)


def _origins(r: Report) -> None:
    """Whether CHAT lets the bundled UI call it (CORS). A browser shows a refused
    origin only as "Failed to fetch"."""
    s = get_settings()
    port = os.environ.get("YEGI_UI_PORT")
    if not port:
        return  # not in compose: no bundled UI to check
    ui = f"http://localhost:{port}"
    allowed = s.frontend_origins
    own = [o.strip() for o in s.frontend_origin.split(",") if o.strip()]
    if ui in allowed:
        note = "" if ui in own else " (FRONTEND_ORIGIN does not list it; compose adds the UI's own address)"
        r.add(OK, "UI may call CHAT", ui + note)
    else:
        r.add(WARN, "UI may call CHAT", f"no: CHAT allows only {', '.join(allowed) or 'nothing'}, so the UI at {ui} "
                                        "gets \"Failed to fetch\". Add it to FRONTEND_ORIGIN in .env, or remove that line.")


def collect() -> Report:
    r = Report()
    _machine(r)
    try:
        _settings(r)
    except Exception as exc:  # a missing DATABASE_URL or BEARER_TOKEN: settings cannot load
        r.add(FAIL, "settings", f"cannot be loaded: {str(exc).splitlines()[0][:200]}")
        return r
    _origins(r)
    _folders(r)
    asyncio.run(_databases(r))
    return r


def run() -> int:
    r = collect()
    print("YEGI diagnose (read-only)")
    print("\n".join(r.lines()))
    print("Everything needed is in place." if not r.failed else "Something needed is missing: see FAIL above.")
    return 1 if r.failed else 0
