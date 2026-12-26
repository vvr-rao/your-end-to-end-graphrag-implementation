"""How many requests each stage of a run sends at once, decided at plan time.

Per setting under `concurrency:` the value is the lowest of
* what the provider's rate limits allow for that stage's tasks, with the size of
  their requests and replies (backend/app/services/concurrency_sizing.py, measured
  with one tiny request per model);
* what this machine's memory and CPUs allow;
* the database connections, for the stages that use the database;
* the user's own cap (Settings, or a value for one GUIDED run), when there is one.

Blank caps are the default: then nothing here is a fixed number from a file. The
result is written into the run's own config.yaml, so every stage reads it as it
always read `concurrency:`. While a stage runs, the router sends fewer requests
when the provider answers 429 or says little of its limit is left
(backend/app/services/rate_gate.py).
"""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.app.ingestion import machine
from backend.app.ingestion.readiness import CONTAINER_RESERVE_MB, RESERVE_MB, STEP_BASE_MB
from backend.app.services import concurrency_sizing as sizing

MB = 1024 * 1024

# Every `concurrency:` setting a stage reads, and what sizes it.
#   rate: the rate limits of these tasks (concurrency_sizing.STAGE_TASKS)
#   database: the stage holds database connections
#   memory: sized by memory alone (PDF table workers)
RATE = {stage: stage for stage in sizing.STAGE_TASKS}
RATE["class_judges"] = "dedup"  # the dedup judges of a rented GPU: dedup's tasks
DATABASE = frozenset({"entity_extraction", "artifact_generation", "evaluation", "table_sql"})
MEMORY_ONLY = ("table_extraction", "table_page_vision")
KNOBS: tuple[str, ...] = sizing.CONCURRENCY_KNOBS
assert set(KNOBS) == {*RATE, "table_sql", *MEMORY_ONLY}

# Where each setting is used, for the plan.
USED_IN = {
    "summarization": "summaries (expand-ontology, register-documents)",
    "chunk_classification": "expand-ontology, step 1",
    "class_proposal": "expand-ontology, class proposals",
    "dedup": "expand-ontology, duplicate classes",
    "class_judges": "expand-ontology, judges on a rented GPU",
    "table_mining": "expand-ontology, PDF tables",
    "table_profile": "data table profiles",
    "table_refine": "data tables checked at once",
    "table_sql": "data table queries",
    "entity_extraction": "extract-entities",
    "artifact_generation": "generate-artifacts",
    "evaluation": "eval-questions",
    "table_extraction": "PDFs read for tables at once",
    "table_page_vision": "pages read by the vision model at once, per PDF",
}

# Memory one request in flight keeps (prompt, reply, parsed JSON), proposed, not
# measured: a large reply (class proposals, dedup batches, table profiles) is
# tens of thousands of tokens of JSON.
CALL_MB = 4
LARGE_CALL_MB = 16
# CPU: a request waiting for its reply costs nothing, but each one is counted,
# parsed and written when it comes back. Proposed, not measured.
CALLS_PER_CPU = 48
# Connections the database must keep for CHAT and the supervising program.
DATABASE_RESERVE = 10
# A model whose limits could not be read: few, until the provider says more.
UNKNOWN = 4
# Limits read from a provider are used again for this long (Plan, then Start).
PROBE_TTL_SECONDS = 15 * 60


@dataclass
class Machine:
    memory_mb: int | None  # free for the run, after the reserve and one step
    cpus: float | None
    connections: int | None  # the database's, for one stage
    connections_why: str = ""


def machine_now(group: machine.Container | None | bool = True,
                host: tuple[int, int] | None | bool = True) -> Machine:
    group = machine.container() if group is True else group
    host = machine.host_memory() if host is True else host
    memory = None
    if host or (group and group.memory_limit):
        mb_host = (host[0] // MB, host[1] // MB) if host else (-1, -1)
        available, _ = machine.limit_memory(mb_host, group or None)
        if available >= 0:
            reserve = CONTAINER_RESERVE_MB if group and group.memory_limit else RESERVE_MB
            memory = max(0, available - reserve - STEP_BASE_MB)
    return Machine(memory, machine.cpus(group or None), None)


def _caps(config: dict[str, Any]) -> dict[str, int]:
    """The user's caps: numbers under `concurrency:`. Blank means automatic."""
    out = {}
    for key, value in (config.get("concurrency") or {}).items():
        if isinstance(value, bool) or value in (None, ""):
            continue
        try:
            out[key] = max(1, int(value))
        except (TypeError, ValueError):
            continue
    return out


def _models(specs: dict[str, dict], stages: dict[str, tuple[str, ...]]) -> list[tuple[str, str]]:
    seen: list[tuple[str, str]] = []
    for tasks in stages.values():
        for t in tasks:
            spec = specs.get(t) or {}
            key = (spec.get("provider"), str(spec.get("model") or ""))
            if key[0] and key[1] and key not in seen:
                seen.append(key)
    return seen


Probe = Callable[[str, str], Awaitable[dict]]


async def measure(specs: dict[str, dict], *, cache: Path | None, probe: Probe = sizing.probe,
                  now: float | None = None) -> tuple[dict[tuple[str, str], dict], list[dict]]:
    """The limits of every model the stages use, and the probe requests sent for
    them (tokens and model, for the ledger). Limits read in the last
    PROBE_TTL_SECONDS are used again without a request."""
    now = time.time() if now is None else now
    saved: dict[str, Any] = {}
    if cache is not None and cache.exists():
        try:
            saved = json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
    limits: dict[tuple[str, str], dict] = {}
    todo = []
    for provider, model in _models(specs, sizing.STAGE_TASKS):
        old = saved.get(f"{provider}/{model}")
        if old and not old.get("error") and now - float(old.get("at", 0)) < PROBE_TTL_SECONDS:
            limits[(provider, model)] = old
        else:
            todo.append((provider, model))
    rows = await asyncio.gather(*(probe(p, m) for p, m in todo))
    sent = []
    for (provider, model), row in zip(todo, rows, strict=True):
        limits[(provider, model)] = row
        if row.get("tokens_in") or row.get("tokens_out"):
            sent.append({"provider": provider, "model": model, "tokens_in": row.get("tokens_in", 0),
                         "tokens_out": row.get("tokens_out", 0)})
        if not row.get("error"):
            saved[f"{provider}/{model}"] = {**row, "at": now}
    if cache is not None and todo:
        try:
            from backend.app.core.files import atomic_write_json

            cache.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(cache, saved)
        except OSError:
            pass
    return limits, sent


def size(limits: dict[tuple[str, str], dict], specs: dict[str, dict], config: dict[str, Any], box: Machine, *,
         structured: bool = True) -> dict[str, dict[str, Any]]:
    """Per setting: {"value", "limited_by", "used_in"}."""
    caps = _caps(config)
    by_rate = sizing.stage_suggestions(limits, structured, specs=specs)
    out: dict[str, dict[str, Any]] = {}
    for knob in KNOBS:
        bounds: list[tuple[int, str]] = []
        large = False
        if knob in RATE:
            stage = RATE[knob]
            sg = by_rate.get(stage) or {}
            tasks = [t for t in sizing.STAGE_TASKS[stage] if t in specs]
            large = any(t in sizing.LARGE_CALL_TASKS for t in tasks)
            if sg.get("value"):
                bounds.append((int(sg["value"]), str(sg.get("why") or "the rate limits")))
            elif tasks:
                failed = "; ".join(sg.get("unknown") or [])
                bounds.append((UNKNOWN, f"the rate limits are unknown ({failed or 'no reply'})"))
        if knob in MEMORY_ONLY:
            if box.memory_mb is not None:
                workers, pages = sizing.table_concurrency_for_budget(box.memory_mb)
                bounds.append((workers if knob == "table_extraction" else pages,
                               f"memory: {box.memory_mb:,} MB free for the run"))
        elif box.memory_mb is not None:
            per = LARGE_CALL_MB if large else CALL_MB
            bounds.append((max(1, box.memory_mb // per), f"memory: {box.memory_mb:,} MB free for the run"))
        if box.cpus and knob not in MEMORY_ONLY:
            bounds.append((max(1, int(box.cpus * CALLS_PER_CPU)), f"CPUs: {box.cpus:g}"))
        if knob in DATABASE and box.connections is not None:
            n = box.connections - (2 if knob == "table_sql" else 0)
            bounds.append((max(1, n), box.connections_why or f"database connections: {box.connections}"))
        if knob in caps:
            bounds.append((caps[knob], "your cap in Settings"))
        if not bounds:
            bounds.append((UNKNOWN, "nothing could be measured"))
        value, why = min(bounds, key=lambda b: b[0])
        out[knob] = {"value": max(1, value), "limited_by": why, "used_in": USED_IN.get(knob, knob)}
    return out


def database_connections(found: tuple[int, int] | None, configured: int | None) -> tuple[int | None, str]:
    """Connections one stage may use: the server's free ones (max_connections less
    those in use and DATABASE_RESERVE), `database.pool_size + max_overflow` when set,
    and the most any program asks for."""
    from backend.app.db.engine import _ABS_MAX_POOL

    bounds = [(_ABS_MAX_POOL, f"database connections: at most {_ABS_MAX_POOL} per program")]
    if configured:
        bounds.append((configured, f"database.pool_size + max_overflow: {configured}"))
    if found:
        most, used = found
        bounds.append((max(1, most - used - DATABASE_RESERVE),
                       f"database connections: {most - used} of {most} free"))
    n, why = min(bounds, key=lambda b: b[0])
    return n, why


async def server_connections(dsn: str) -> tuple[int, int] | None:
    """(max_connections, connections in use) of the graph database's server."""
    try:
        from sqlalchemy import text

        from backend.app.db.engine import make_small_engine

        engine = make_small_engine(dsn, size=1, overflow=0)

        async def ask() -> tuple[int, int]:
            async with engine.connect() as con:
                most = int((await con.execute(text("SELECT current_setting('max_connections')::int"))).scalar_one())
                used = int((await con.execute(text("SELECT count(*) FROM pg_stat_activity"))).scalar_one())
            return most, used

        try:
            return await asyncio.wait_for(ask(), 10)
        finally:
            await engine.dispose()
    except Exception:  # not reachable now: the pool settings still bound it
        return None


def write_into(path: Path, sized: dict[str, dict[str, Any]]) -> None:
    """The values into a run's own config.yaml, which every stage reads."""
    import yaml

    from backend.app.core.files import atomic_write_text

    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    config["concurrency"] = {**(config.get("concurrency") or {}),
                             **{k: v["value"] for k, v in sized.items()}}
    atomic_write_text(path, yaml.safe_dump(config, sort_keys=False, allow_unicode=True))


def lines(sized: dict[str, dict[str, Any]], specs: dict[str, dict]) -> list[str]:
    """The plan's lines: the settings this preset uses."""
    out = []
    for knob, s in sized.items():
        if knob in RATE and not any(t in specs for t in sizing.STAGE_TASKS[RATE[knob]]):
            continue
        out.append(f"  {knob}: {s['value']}, limited by {s['limited_by']}")
    return out
