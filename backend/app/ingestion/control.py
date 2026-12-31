"""The control database: what each run plans, has done and waits for.

It is separate from the graph database, which a run replaces as a whole, and is
never copied to a server. Secrets are never stored here.
"""
from __future__ import annotations

import json
import os
import socket
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine

from backend.app.core.config import get_settings
from backend.app.db.engine import make_small_engine
from backend.app.db.local_schema import CONTROL, CONTROL_SCHEMA, apply_steps, create_database
from backend.app.services.prices import is_rented

FINISHED = ("completed", "completed with warnings", "cancelled")


class IngestError(Exception):
    """Something the user has to decide or correct. Shown without a traceback."""


class LeaseLost(Exception):
    """Another program has taken this run over."""


def control_dsn() -> str:
    s = get_settings()
    if s.control_database_url:
        return s.control_database_url
    url = make_url(s.database_url)
    return url.set(database=f"{url.database}_control").render_as_string(hide_password=False)


def new_run_id() -> str:
    """Also part of database names, so short and lower case."""
    return f"{datetime.now(UTC):%y%m%d%H%M%S}{uuid.uuid4().hex[:4]}"


class Control:
    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine
        self.me = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"

    @classmethod
    async def open(cls, *, create: bool = True) -> Control:
        dsn = control_dsn()
        if not create:
            return cls(make_small_engine(dsn))
        try:
            await create_database(dsn)
        except Exception as exc:
            if get_settings().control_database_url is None:
                raise IngestError(
                    f"The control database could not be created on this server ({type(exc).__name__}). "
                    "Create an empty database yourself and set CONTROL_DATABASE_URL in .env.") from exc
            # A given one may exist on a server that does not let us look.
        engine = make_small_engine(dsn)
        await apply_steps(engine, CONTROL_SCHEMA, CONTROL)
        return cls(engine)

    async def close(self) -> None:
        await self.engine.dispose()

    async def all(self, sql: str, **args: Any) -> list[dict[str, Any]]:
        async with self.engine.begin() as con:
            await con.execute(text(f"SET LOCAL search_path TO {CONTROL_SCHEMA}"))
            res = await con.execute(text(sql), args)
            return [dict(r) for r in res.mappings()] if res.returns_rows else []

    async def one(self, sql: str, **args: Any) -> dict[str, Any] | None:
        rows = await self.all(sql, **args)
        return rows[0] if rows else None

    # --- runs ---

    async def create(self, run_id: str, *, graph: str, folder: Path, plan: dict[str, Any], config: dict[str, Any],
                     state: dict[str, Any], stages: list[str], items: list[dict[str, Any]]) -> None:
        open_run = await self.one(
            "SELECT id, status FROM runs WHERE graph_database = :g AND status <> ALL(:f)", g=graph, f=list(FINISHED))
        if open_run:
            raise IngestError(f"Run {open_run['id']} of this database is not finished ({open_run['status']}). "
                              f"Continue it with `ingest resume`, or end it with `ingest cancel`.")
        async with self.engine.begin() as con:
            await con.execute(text(f"SET LOCAL search_path TO {CONTROL_SCHEMA}"))
            await con.execute(text(
                "INSERT INTO runs (id, status, mode, graph_database, plan, config, folder, state) "
                "VALUES (:id, 'pending', :m, :g, CAST(:p AS jsonb), CAST(:c AS jsonb), :f, CAST(:s AS jsonb))"),
                {"s": json.dumps(state), "id": run_id, "m": plan["mode"], "g": graph, "p": json.dumps(plan), "c": json.dumps(config),
                 "f": str(folder)})
            await con.execute(text("INSERT INTO budgets (run_id, cap) VALUES (:r, :c)"), {"r": run_id, "c": plan["max_cost_usd"]})
            # The plan's rate-limit probes: one tiny request per model, paid before the run existed.
            probes = (plan.get("concurrency") or {}).get("probes") or []
            if probes:
                await con.execute(text(
                    "INSERT INTO charges (run_id, stage, task, provider, model, state, reserved_usd, usd, input_tokens, "
                    "output_tokens, holder, closed_at) VALUES (:r, 'plan', 'rate-limit probe', :p, :m, 'settled', :u, :u, "
                    ":a, :b, 'plan', now())"),
                    [{"r": run_id, "p": x["provider"], "m": x["model"], "u": x.get("usd"), "a": x.get("tokens_in", 0),
                      "b": x.get("tokens_out", 0)} for x in probes])
                spent = sum(x.get("usd") or 0 for x in probes)
                await con.execute(text("UPDATE budgets SET spent = spent + :u, stages = stages || jsonb_build_object("
                                       "'plan', CAST(:u AS float8)) WHERE run_id = :r"), {"r": run_id, "u": spent})
            if stages:
                await con.execute(text("INSERT INTO stages (run_id, name, position) VALUES (:r, :n, :p)"),
                                  [{"r": run_id, "n": n, "p": i} for i, n in enumerate(stages)])
            if items:
                await con.execute(text(
                    "INSERT INTO items (run_id, path, kind, sha256, size, modified_ns, tokens_low, tokens_high, status, "
                    "reason) VALUES (:run_id, :path, :kind, :sha256, :size, :modified_ns, :tokens_low, :tokens_high, "
                    ":status, :reason)"), [{"run_id": run_id, **i} for i in items])

    async def run(self, run_id: str) -> dict[str, Any]:
        row = await self.one("SELECT *, lease_until > now() AS leased FROM runs WHERE id = :r", r=run_id)
        if row is None:
            raise IngestError(f"There is no run {run_id}. `ingest status` lists them.")
        return row

    async def update(self, run_id: str, *, state: dict[str, Any] | None = None, **columns: Any) -> None:
        """Set columns; `state` is added to what is there."""
        sets = [f"{c} = {'CAST(:' + c + ' AS jsonb)' if c in ('plan', 'problem') else ':' + c}" for c in columns]
        if state is not None:
            sets.append("state = state || CAST(:state AS jsonb)")
            columns["state"] = json.dumps(state)
        for c in ("plan", "problem"):
            if columns.get(c) is not None:
                columns[c] = json.dumps(columns[c])
        if columns.get("status") in FINISHED:
            sets.append("finished_at = now()")
        await self.all(f"UPDATE runs SET {', '.join(sets)} WHERE id = :r", r=run_id, **columns)

    # --- the lease: one supervisor per run ---

    async def take(self, run_id: str, seconds: int) -> None:
        if not await self.all(
                "UPDATE runs SET lease_owner = :me, lease_until = now() + make_interval(secs => :s), request = NULL "
                "WHERE id = :r AND (lease_until IS NULL OR lease_until < now()) RETURNING id",
                me=self.me, s=seconds, r=run_id):
            raise IngestError(f"Run {run_id} is being worked on by another program. If that program was killed, "
                              f"it is released after {seconds} seconds.")

    async def beat(self, run_id: str, seconds: int) -> str | None:
        """Keep the lease. Returns a waiting request: 'pause' or 'cancel'."""
        row = await self.one("UPDATE runs SET lease_until = now() + make_interval(secs => :s) "
                             "WHERE id = :r AND lease_owner = :me RETURNING request", r=run_id, me=self.me, s=seconds)
        if row is None:
            raise LeaseLost(run_id)
        return row["request"]

    async def release(self, run_id: str) -> None:
        await self.all("UPDATE runs SET lease_owner = NULL, lease_until = NULL, request = NULL "
                       "WHERE id = :r AND lease_owner = :me", r=run_id, me=self.me)

    # --- stages ---

    async def stages(self, run_id: str) -> list[dict[str, Any]]:
        return await self.all("SELECT * FROM stages WHERE run_id = :r ORDER BY position", r=run_id)

    async def start_stage(self, run_id: str, name: str, log: str | None) -> int:
        row = await self.one(
            "UPDATE stages SET status = 'running', attempts = attempts + 1, started_at = now(), finished_at = NULL, "
            "exit_code = NULL, problem = NULL, log = :l WHERE run_id = :r AND name = :n RETURNING attempts",
            r=run_id, n=name, l=log)
        assert row is not None
        return row["attempts"]

    async def end_stage(self, run_id: str, name: str, status: str, *, exit_code: int | None = None,
                        result: dict[str, Any] | None = None, problem: dict[str, Any] | None = None) -> None:
        await self.all(
            "UPDATE stages SET status = :s, exit_code = :e, result = coalesce(CAST(:res AS jsonb), result), "
            "problem = CAST(:p AS jsonb), finished_at = now() WHERE run_id = :r AND name = :n",
            r=run_id, n=name, s=status, e=exit_code, res=json.dumps(result, default=str) if result is not None else None,
            p=json.dumps(problem) if problem else None)

    # --- decisions, events, documents, costs ---

    async def approve(self, run_id: str, kind: str, subject: str, *, by: str, decision: str = "approved",
                      details: dict[str, Any] | None = None) -> None:
        await self.all(
            "INSERT INTO approvals (run_id, kind, subject, decision, decided_by, details) "
            "VALUES (:r, :k, :s, :d, :b, CAST(:x AS jsonb)) ON CONFLICT (run_id, kind, subject) DO UPDATE "
            "SET decision = EXCLUDED.decision, decided_by = EXCLUDED.decided_by, details = EXCLUDED.details, "
            "decided_at = now()", r=run_id, k=kind, s=subject, d=decision, b=by, x=json.dumps(details or {}))

    async def approved(self, run_id: str, kind: str, subject: str) -> bool:
        return bool(await self.all("SELECT 1 FROM approvals WHERE run_id = :r AND kind = :k AND subject = :s "
                                   "AND decision = 'approved'", r=run_id, k=kind, s=subject))

    async def event(self, run_id: str, kind: str, message: str, *, stage: str | None = None,
                    details: dict[str, Any] | None = None) -> None:
        print(f"[ingest] {f'{stage}: ' if stage else ''}{message}", flush=True)
        await self.all("INSERT INTO events (run_id, stage, kind, message, details) "
                       "VALUES (:r, :s, :k, :m, CAST(:d AS jsonb))", r=run_id, s=stage, k=kind, m=message,
                       d=json.dumps(details, default=str) if details else None)

    async def items(self, run_id: str) -> list[dict[str, Any]]:
        return await self.all("SELECT * FROM items WHERE run_id = :r ORDER BY path", r=run_id)

    async def set_items(self, run_id: str, rows: list[dict[str, Any]]) -> None:
        """`rows`: path, status, reason."""
        async with self.engine.begin() as con:
            await con.execute(text(f"UPDATE {CONTROL_SCHEMA}.items SET status = :status, reason = :reason "
                                   "WHERE run_id = :run_id AND path = :path"), [{"run_id": run_id, **r} for r in rows])

    # --- money: see services/budget.py, which the stages use ---

    async def budget(self, run_id: str) -> dict[str, Any]:
        row = await self.one(
            "SELECT b.*, c.* FROM budgets b, LATERAL (SELECT "
            "coalesce(sum(reserved_usd) FILTER (WHERE state = 'uncertain'), 0) AS uncertain, "
            "coalesce(sum(calls) FILTER (WHERE state = 'uncertain'), 0)::int AS uncertain_calls, "
            "coalesce(sum(calls) FILTER (WHERE state = 'settled' AND usd IS NULL), 0)::int AS unknown_calls, "
            "coalesce(sum(calls) FILTER (WHERE state = 'settled' AND usd IS NOT NULL), 0)::int AS known_calls, "
            "coalesce(array_agg(DISTINCT model) FILTER (WHERE state = 'settled' AND usd IS NULL), '{}') AS unknown_models, "
            "coalesce(array_agg(DISTINCT model) FILTER (WHERE state = 'settled'), '{}') AS models, "
            "coalesce(bool_or(task = 'gpu rental'), false) AS gpu_rented "
            "FROM charges WHERE run_id = b.run_id) c WHERE b.run_id = :r", r=run_id)
        assert row is not None
        return row

    async def set_limits(self, run_id: str, cap: float | None, stage_caps: dict[str, float]) -> None:
        await self.all("UPDATE budgets SET cap = :c, stage_caps = CAST(:s AS jsonb) WHERE run_id = :r",
                       r=run_id, c=cap, s=json.dumps(stage_caps))

    async def close_open_charges(self, run_id: str) -> None:
        """Nothing of this run is working: what was sent and not answered is uncertain."""
        # A GPU's reservation is settled when the provider confirms it is gone (backend/app/gpu).
        from backend.app.services.budget import OPEN_TO_UNCERTAIN

        await self.all("UPDATE charges SET " + OPEN_TO_UNCERTAIN + " WHERE run_id = :r AND state = 'reserved' "
                       "AND holder NOT LIKE 'gpu:%'", r=run_id)

    async def resolve(self, run_id: str, *, charged: bool) -> tuple[int, float | None]:
        """The user says whether the provider billed the uncertain requests.
        Returns how many there were and their cost, None when a price is not known."""
        async with self.engine.begin() as con:
            await con.execute(text(f"SET LOCAL search_path TO {CONTROL_SCHEMA}"))
            await con.execute(text("SELECT 1 FROM budgets WHERE run_id = :r FOR UPDATE"), {"r": run_id})
            rows = (await con.execute(text(
                "UPDATE charges SET state = CASE WHEN :b THEN 'settled' ELSE 'released' END, closed_at = now(), "
                "usd = CASE WHEN :b THEN reserved_usd ELSE 0 END WHERE run_id = :r AND state = 'uncertain' "
                "RETURNING reserved_usd"), {"r": run_id, "b": charged})).scalars().all()
            await con.execute(text(
                "UPDATE budgets b SET spent = t.spent, held = t.held, stages = t.stages FROM ("
                "SELECT coalesce(sum(spent), 0) AS spent, coalesce(sum(held), 0) AS held, "
                "coalesce(jsonb_object_agg(stage, spent + held) FILTER (WHERE stage IS NOT NULL), '{}') AS stages FROM ("
                "SELECT stage, coalesce(sum(usd) FILTER (WHERE state = 'settled'), 0) AS spent, "
                "coalesce(sum(reserved_usd) FILTER (WHERE state IN ('reserved', 'uncertain')), 0) AS held "
                "FROM charges WHERE run_id = :r GROUP BY stage) s) t WHERE b.run_id = :r"), {"r": run_id})
        return len(rows), None if None in rows else sum(rows)

    async def past_costs(self, calibration: int) -> list[dict[str, Any]]:
        """What each step of finished runs cost, and what had been expected, newest
        first; only of runs estimated with the same token counts (estimates.CALIBRATION)."""
        return await self.all(
            "SELECT r.id, c.stage, sum(c.usd) AS usd, "
            "(r.plan->'estimate'->'stages'->c.stage->>'expected')::float8 AS expected "
            "FROM runs r JOIN charges c ON c.run_id = r.id AND c.state = 'settled' "
            "WHERE r.status IN ('completed', 'completed with warnings') AND r.plan ? 'estimate' "
            "AND (r.plan->'estimate'->>'calibration')::int = :c "
            "GROUP BY r.id, c.stage HAVING bool_and(c.usd IS NOT NULL) ORDER BY r.created_at DESC", c=calibration)


def cost_figures(b: dict[str, Any], estimate: dict[str, Any] | None) -> dict[str, Any]:
    """The cost of a run for its statistics. `b`: see `Control.budget`."""
    return {"spent_usd": round(b["spent"], 6) if b["known_calls"] or not b["unknown_calls"] else None,
            "unknown_cost_requests": b["unknown_calls"], "unknown_cost_models": sorted(b["unknown_models"]),
            "uncertain_usd": round(b["uncertain"], 6), "uncertain_requests": b["uncertain_calls"],
            # A GPU rented by the run is counted; one rented by hand for it is not.
            "gpu_time_not_counted": any(is_rented(m) for m in b["models"]) and not b.get("gpu_rented"),
            "estimated_usd": estimate["expected"] if estimate else None}


def cost_text(c: dict[str, Any]) -> str:
    """One line. A cost that is not known is said to be unknown, never $0."""
    parts = [] if c["spent_usd"] is None else [f"${c['spent_usd']:.2f}"]
    if c["unknown_cost_requests"]:
        n = c["unknown_cost_requests"]
        parts.append(f"unknown cost for {n} request{'s' if n > 1 else ''} ({', '.join(c['unknown_cost_models'])})")
    if c["gpu_time_not_counted"]:
        parts.append("GPU time, which is not counted yet")
    return " + ".join(parts)
