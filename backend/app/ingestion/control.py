"""The control database: what each run plans, has done and waits for.

It is separate from the graph database, which a run replaces as a whole, and is
never copied to a server. Costs come from the run's journal; secrets are never
stored here.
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
from backend.app.services.supervised import JOURNAL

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
    async def open(cls) -> Control:
        dsn = control_dsn()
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

    async def save_spending(self, run_id: str, spending: Spending) -> None:
        rows = [{"r": run_id, "s": s, "p": p, "m": m, "c": c, "i": i, "o": o, "u": u}
                for (s, p, m), (c, i, o, u) in spending.totals.items()]
        async with self.engine.begin() as con:
            await con.execute(text(f"SET LOCAL search_path TO {CONTROL_SCHEMA}"))
            await con.execute(text("DELETE FROM spending WHERE run_id = :r"), {"r": run_id})
            if rows:
                await con.execute(text("INSERT INTO spending VALUES (:r, :s, :p, :m, :c, :i, :o, :u)"), rows)


class Spending:
    """Adds up the journal as it grows. It has every model and embedding reply
    of the pipeline except those of PDF table vision, which keeps its own cache."""

    def __init__(self, folder: Path) -> None:
        self.path = folder / JOURNAL
        self.read_to = 0
        self.totals: dict[tuple[str, str, str], list[float]] = {}

    @property
    def usd(self) -> float:
        return sum(t[3] for t in self.totals.values())

    def refresh(self) -> float:
        if self.path.exists():
            with self.path.open("rb") as fh:
                fh.seek(self.read_to)
                for line in fh:
                    if not line.endswith(b"\n"):  # still being written
                        break
                    self.read_to += len(line)
                    row = json.loads(line)
                    if not (u := row.get("usage")):
                        continue
                    t = self.totals.setdefault(
                        (row.get("stage") or "", u.get("provider") or "", u.get("model") or ""), [0, 0, 0, 0.0])
                    for n, v in enumerate((1, u.get("in") or 0, u.get("out") or 0, u.get("cost_usd") or 0.0)):
                        t[n] += v
        return self.usd
