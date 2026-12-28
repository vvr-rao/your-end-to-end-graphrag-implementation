"""Publish to a server, Roll back and restoring a server backup, for the CLI and
the ingestion API alike: which graph is sent, the record in the control
database, the run's events and its log. The work itself is in server_publish.py.

A write needs the user's own yes: typed in a terminal (`ingest publish-to-server`
has no --yes), or the button in the browser. A program cannot add it with a flag.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.app.core.config import get_settings
from backend.app.ingestion import databases
from backend.app.ingestion import server_publish as sp
from backend.app.ingestion.control import Control, IngestError

DONE = ("completed", "completed with warnings")


async def graph_run(control: Control, run_id: str | None) -> dict[str, Any] | None:
    """The finished run whose graph CHAT uses here. With no runs at all, the
    graph is sent without one."""
    live = databases.name_of(get_settings().database_url)
    newest = await control.one(
        "SELECT id FROM runs WHERE graph_database = :g AND status = ANY(:d) ORDER BY finished_at DESC LIMIT 1",
        g=live, d=list(DONE))
    if run_id is None:
        return await control.run(newest["id"]) if newest else None
    run = await control.run(run_id)
    if run["status"] not in DONE:
        raise IngestError(f"Run {run_id} is {run['status']}: only a finished run's graph can be published.")
    if run["graph_database"] != live:
        raise IngestError(f"Run {run_id} built {run['graph_database']}, not the graph this computer uses now ({live}).")
    if newest and newest["id"] != run_id:
        raise IngestError(f"Run {run_id}'s graph has been replaced by run {newest['id']}'s; publish that one.")
    return run


class Log:
    """Each line to the screen (or the UI's events) and the run's log, scrubbed."""

    def __init__(self, control: Control, run: dict[str, Any] | None, action: str,
                 echo: Callable[[str], None] | None) -> None:
        self.control, self.run, self.echo, self.lines = control, run, echo, []
        self.path: Path | None = None
        if run:
            logs = Path(run["folder"]) / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            self.path = logs / f"{action}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.log"

    def __call__(self, line: str) -> None:
        line = sp.scrub(line)
        self.lines.append(line)
        if self.echo:
            self.echo(line)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    async def event(self, kind: str, message: str) -> None:
        if self.run:
            await self.control.event(self.run["id"], kind, sp.scrub(message), stage="publish-to-server")


async def _record(control: Control, run: dict[str, Any] | None, action: str, status: str, *, dry_run: bool = False,
                  report: str = "", backup: Path | None = None, seconds: dict[str, float] | None = None) -> None:
    await control.all(
        "INSERT INTO publishes (run_id, action, status, dry_run, report, backup, seconds, finished_at) "
        "VALUES (:r, :a, :s, :d, :t, :b, CAST(:x AS jsonb), now())",
        r=run["id"] if run else None, a=action, s=status, d=dry_run, t=sp.scrub(report),
        b=str(backup) if backup else None, x=json.dumps(seconds or {}))


async def dry_run(control: Control, run: dict[str, Any] | None, opts: sp.Options) -> sp.Report:
    report = await sp.inspect(sp.target(), opts)
    report.lines.insert(0, f"Run: {run['id']}" if run else "Run: none (the graph this computer uses now)")
    await _record(control, run, "publish", "dry run", dry_run=True, report=report.text())
    return report


async def publish(control: Control, run: dict[str, Any] | None, opts: sp.Options, *,
                  echo: Callable[[str], None] | None = None, source: Path | None = None) -> sp.Result:
    action = "restore-server-backup" if source else "publish"
    log = Log(control, run, action, echo)
    await log.event("publish", "Publishing to the server began." if not source else "Restoring a server backup began.")
    try:
        result = await sp.publish(opts, say=log, source=source)
    except BaseException as exc:
        why = sp.scrub(str(exc) or type(exc).__name__)
        await _record(control, run, action, "refused" if isinstance(exc, IngestError) else "failed",
                      report="\n".join([*log.lines, why]))
        await log.event("refused" if isinstance(exc, IngestError) else "failed", f"Publish to the server: {why}")
        raise
    await _record(control, run, action, "done", report="\n".join(result.lines), backup=result.backup,
                  seconds=result.seconds)
    timing = ", ".join(f"{k} {v} s" for k, v in result.seconds.items())
    await log.event("publish", f"Published to the server ({timing}). Backup: {result.backup}")
    return result


async def roll_back(control: Control, run: dict[str, Any] | None, *, echo: Callable[[str], None] | None = None) -> None:
    log = Log(control, run, "server-rollback", echo)
    try:
        await sp.roll_back(say=log)
    except BaseException as exc:
        why = sp.scrub(str(exc) or type(exc).__name__)
        await _record(control, run, "rollback", "refused" if isinstance(exc, IngestError) else "failed", report=why)
        await log.event("refused", f"Roll back on the server: {why}")
        raise
    await _record(control, run, "rollback", "done", report="\n".join(log.lines))
    await log.event("publish", "Rolled back on the server: CHAT there uses the earlier graph.")
