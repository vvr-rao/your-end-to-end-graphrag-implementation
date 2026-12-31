"""How many requests each stage of a run sends at once, decided at plan time.

Only two things decide it: the account's rate limits for each model the stage
uses, and this machine. Per setting under `concurrency:`
* START: about 70% of the provider's rate limits (RPM, TPM) for the stage's
  tasks, with the seconds and tokens per request measured on earlier runs, or
  the probe's own round trip before anything was measured (read with one tiny
  request per model; backend/app/services/concurrency_sizing.py). Limits that
  could not be read, and a rented GPU, start at 1.
* CEILING (`value`, which sizes the stage's workers): what this machine's memory
  and CPUs allow, the database's free connections for the stages that hold one
  while waiting for a reply, and DeepInfra's own requests at once.

No number from Settings, config.yaml or a GUIDED run takes part. The ceiling is
written into the run's own config.yaml, so every stage reads it as it always
read `concurrency:`; the starts go to `requests-start.json`. While a stage runs,
backend/app/services/rate_gate.py raises the number from the start while the
provider shows room and lowers it near the limit, on a 429, or (a rented GPU)
when throughput stops rising or replies slow down.
"""
from __future__ import annotations

import asyncio
import json
import os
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
# Only the stages whose workers hold a connection while they wait for a reply.
# extract-entities and generate-artifacts take one for each short read or write
# and hold none during an LLM call (test_pool_and_conflict_guards enforces it),
# so connections never bound them.
DATABASE = frozenset({"evaluation", "table_sql"})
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
    "embeddings": "search vectors, in every step that makes them",
    "class_descriptions": "prebuilt ontology build, class descriptions",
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


# Providers whose replies state the per-minute limits left: the gate raises their
# number while there is room. DeepInfra's serverless models say only requests at
# once (read at plan time); a rented GPU says nothing: their gates grow from the
# replies, one more per round, until a 429 or the machine's ceiling.
HEADER_PROVIDERS = frozenset({"openai", "anthropic", "groq"})


def _shape(task: str, spec: dict, lim: dict, shapes: dict[str, dict] | None) -> tuple[int, int, float, str]:
    """(tokens in, tokens out, seconds, where the seconds come from) of one request."""
    tin, tout, _ = sizing.call_shape(task, spec)
    seen = (shapes or {}).get(f"{spec.get('provider')}/{spec.get('model')}/{task}") or {}
    if seen.get("n") and seen.get("seconds"):
        return (int(seen.get("tokens_in") or tin), int(seen.get("tokens_out") or tout), float(seen["seconds"]),
                f"{task} measured {float(seen['seconds']):g} s a request")
    # Nothing measured yet: the probe's own round trip, a real but short time, so the
    # start is low; the gate raises it as soon as the task's first replies are timed.
    seconds = float(lim.get("seconds") or 0) or 0.5
    return tin, tout, seconds, f"{task} estimated from a first probe, then adjusted from the replies"


def _rate_start(lim: dict, provider: str, model: str, tin: int, tout: int, seconds: float) -> tuple[int, str] | None:
    """What the stated limits allow at TARGET: a slot sends 60 / seconds requests a minute."""
    from backend.app.services.rate_gate import TARGET

    turn = max(0.1, seconds) / 60.0
    bounds: list[tuple[float, str]] = []
    if lim.get("itpm"):
        bounds.append((lim["itpm"] * turn / max(1, tin), f"input tokens per minute {sizing._short(lim['itpm'])}"))
    if lim.get("otpm"):
        bounds.append((lim["otpm"] * turn / max(1, tout), f"output tokens per minute {sizing._short(lim['otpm'])}"))
    if lim.get("tpm") and not (lim.get("itpm") or lim.get("otpm")):
        bounds.append((lim["tpm"] * turn / max(1, tin + tout), f"TPM {sizing._short(lim['tpm'])}"))
    if lim.get("rpm"):
        bounds.append((lim["rpm"] * turn, f"RPM {sizing._short(lim['rpm'])}"))
    if lim.get("concurrent"):  # DeepInfra: requests in flight, not per minute
        bounds.append((float(lim["concurrent"]), f"{lim['concurrent']} requests at once"))
    if not bounds:
        return None
    n, why = min(bounds, key=lambda b: b[0])
    return max(1, int(n * TARGET)), f"{model} {why} at {TARGET:.0%}"


def size(limits: dict[tuple[str, str], dict], specs: dict[str, dict], config: dict[str, Any], box: Machine, *,
         structured: bool = True, shapes: dict[str, dict] | None = None) -> dict[str, dict[str, Any]]:
    """Per setting: {"start", "limited_by", "value", "ceiling_by", "used_in"}.

    Only the account's limits and this machine decide; there is no user number and
    no default. `start`: what the limits read at plan time allow at rate_gate.TARGET
    (70%), with the seconds and tokens per request measured on earlier runs
    (`shapes`), else the probe's own round trip (low; the gate raises it from the
    first replies). A model whose limits could not be read starts at one and rises
    from its replies. `value`: the most at once this machine allows (memory, CPUs,
    database connections; DeepInfra's own requests at once). It is written into the
    run's config.yaml and sizes the step's workers; the gate moves between them."""
    del config  # no concurrency number from config.yaml or Settings decides a run
    out: dict[str, dict[str, Any]] = {}
    for knob in KNOBS:
        hard: list[tuple[int, str]] = []
        start: tuple[int, str] | None = None
        by_model: dict[str, int] = {}  # each model's own start: one slow provider must not hold back another
        large = False
        if knob in RATE:
            stage = RATE[knob]
            tasks = [t for t in sizing.STAGE_TASKS[stage] if t in specs
                     and (structured or t not in sizing.STRUCTURED_ONLY_TASKS)]
            large = any(t in sizing.LARGE_CALL_TASKS for t in tasks)
            for t in tasks:
                spec = specs[t]
                provider, model = str(spec.get("provider") or ""), str(spec.get("model") or "")
                lim = limits.get((provider, model)) or {}
                tin, tout, seconds, timed = _shape(t, spec, lim, shapes)
                found = None if lim.get("error") or lim.get("rented") else _rate_start(
                    lim, provider, model, tin, tout, seconds)
                if found is None:
                    why = ("a rented GPU has no rate limit" if lim.get("rented") else
                           f"{provider}/{model} limits not read ({lim.get('error') or 'no reply'})")
                    found = (1, f"{why}: starts at 1 and rises from the provider's replies")
                else:
                    found = (found[0], f"{found[1]}; {timed}")
                    if lim.get("concurrent"):  # a hard limit of the provider, not a per-minute one
                        from backend.app.services.rate_gate import TARGET
                        hard.append((max(1, int(lim["concurrent"] * TARGET)),
                                     f"{model} {lim['concurrent']} requests at once at {TARGET:.0%}"))
                key = f"{provider}/{model}"
                by_model[key] = min(by_model.get(key, found[0]), found[0])
                if start is None or found[0] < start[0]:
                    start = found
        if knob in MEMORY_ONLY:
            if box.memory_mb is not None:
                workers, pages = sizing.table_concurrency_for_budget(box.memory_mb)
                hard.append((workers if knob == "table_extraction" else pages,
                             f"memory: {box.memory_mb:,} MB free for the run"))
        elif box.memory_mb is not None:
            per = LARGE_CALL_MB if large else CALL_MB
            hard.append((max(1, box.memory_mb // per), f"memory: {box.memory_mb:,} MB free for the run"))
        cpus = box.cpus or float(os.cpu_count() or 1)
        if knob not in MEMORY_ONLY:
            hard.append((max(1, int(cpus * CALLS_PER_CPU)), f"CPUs: {cpus:g}"))
        if knob in DATABASE and box.connections is not None:
            n = box.connections - (2 if knob == "table_sql" else 0)
            hard.append((max(1, n), box.connections_why or f"database connections: {box.connections}"))
        if not hard:  # the PDF-table workers with memory unknown: as many as there are CPUs
            hard.append((max(1, int(cpus)), f"CPUs: {cpus:g}"))
        ceiling, ceiling_by = min(hard, key=lambda b: b[0])
        ceiling = max(1, ceiling)
        first, first_by = (ceiling, ceiling_by) if start is None or start[0] >= ceiling else start
        out[knob] = {"start": max(1, first), "limited_by": first_by, "value": ceiling, "ceiling_by": ceiling_by,
                     "used_in": USED_IN.get(knob, knob),
                     "model_starts": {k: max(1, min(v, ceiling)) for k, v in by_model.items()}}
    return out


# The `concurrency:` settings each step reads (the gate's start and ceiling per model).
STEP_KNOBS: dict[str, tuple[str, ...]] = {
    "expand-ontology": ("summarization", "chunk_classification", "class_proposal", "dedup", "class_judges",
                        "table_mining"),
    "preview-subset": ("summarization",),
    "register-documents": ("summarization",),
    "extract-entities": ("entity_extraction",),
    "generate-artifacts": ("artifact_generation",),
    "load-tables": ("table_profile", "table_refine"),
    "eval-questions": ("evaluation",),
    "eval-corpus": ("evaluation",),
    "prebuilt-describe": ("class_descriptions",),
    "prebuilt-check": ("class_descriptions",),
}


def starts(sized: dict[str, dict[str, Any]], specs: dict[str, dict]) -> dict[str, dict[str, dict[str, int]]]:
    """{step: {"provider/model": {"start", "ceiling"}}} for rate_gate; "*" for a step
    not listed (every setting whose tasks use the model)."""
    def for_knobs(knobs: tuple[str, ...]) -> dict[str, dict[str, int]]:
        found: dict[str, dict[str, int]] = {}
        for knob in knobs:
            if knob not in RATE or knob not in sized:
                continue
            for task in sizing.STAGE_TASKS[RATE[knob]]:
                spec = specs.get(task) or {}
                if not spec.get("provider") or not spec.get("model"):
                    continue
                key = f"{spec['provider']}/{spec['model']}"
                own = (sized[knob].get("model_starts") or {}).get(key, sized[knob]["start"])
                row = found.setdefault(key, {"start": own, "ceiling": sized[knob]["value"]})
                row["start"] = min(row["start"], own)
                row["ceiling"] = max(row["ceiling"], sized[knob]["value"])
        return found

    out = {step: for_knobs(knobs) for step, knobs in STEP_KNOBS.items()}
    out["*"] = for_knobs(tuple(RATE))
    return out


def write_starts(folder: Path, sized: dict[str, dict[str, Any]], specs: dict[str, dict]) -> None:
    from backend.app.core.files import atomic_write_json
    from backend.app.services.rate_gate import START_FILE

    atomic_write_json(folder / START_FILE, starts(sized, specs))


def database_connections(found: tuple[int, int] | None, configured: int | None) -> tuple[int | None, str]:
    """Connections one stage may hold: the server's free ones (max_connections less
    those in use and DATABASE_RESERVE) and, on a pooled server only,
    `database.pool_size + max_overflow`. None: nothing known bounds it."""
    bounds = []
    if configured:
        bounds.append((configured, f"database.pool_size + max_overflow on a pooled server: {configured}"))
    if found:
        most, used = found
        bounds.append((max(1, most - used - DATABASE_RESERVE),
                       f"database connections: {most - used} of {most} free"))
    if not bounds:
        return None, ""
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
    # Every setting a step reads is written, whatever config.yaml says: no number
    # from a file or a code default decides a run.
    config["concurrency"] = {k: v["value"] for k, v in sized.items()}
    # The older key some expansion steps still read (concept grouping, the
    # classification audit, Stage 1/2 when called without the setting above).
    config.setdefault("expansion", {})["max_concurrent_llm_calls"] = sized["class_proposal"]["value"]
    (config.get("summarization") or {}).pop("concurrency", None)
    atomic_write_text(path, yaml.safe_dump(config, sort_keys=False, allow_unicode=True))


def lines(sized: dict[str, dict[str, Any]], specs: dict[str, dict]) -> list[str]:
    """The plan's lines: the settings this preset uses."""
    out = []
    for knob, s in sized.items():
        if knob in RATE and not any(t in specs for t in sizing.STAGE_TASKS[RATE[knob]]):
            continue
        if s.get("start", s["value"]) < s["value"]:
            out.append(f"  {knob}: {s['start']} at first, limited by {s['limited_by']}; up to {s['value']} while "
                       f"the provider says there is room ({s['ceiling_by']})")
        else:
            out.append(f"  {knob}: {s['value']}, limited by {s['ceiling_by']}")
    return out
