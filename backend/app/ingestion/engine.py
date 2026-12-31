"""Runs the stages of one run: start, check, recover, wait, continue.

Each stage is a command of this app, started as its own program, so its memory
is released and it can be killed at any moment. What is finished is recorded in
the control database, and saved replies are in the run's folder, so `resume`
continues where a kill, a restart or an error stopped it.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from backend.app.core.config import REPO_ROOT, cache_root, get_settings
from backend.app.core.files import atomic_write_json, atomic_write_text
from backend.app.gpu import registry
from backend.app.ingestion import databases, inputs, machine
from backend.app.ingestion.control import (
    Control,
    IngestError,
    LeaseLost,
    control_dsn,
    cost_figures,
    cost_text,
)
from backend.app.ingestion.gpu_steps import GpuSteps
from backend.app.ingestion.rules import CHOOSE_FOR_ME
from backend.app.ingestion.stages import (
    COMMANDS,
    TABLE_METADATA,
    TEST,
    Check,
    Context,
    Stage,
    new_documents,
    table_metadata_files,
)
from backend.app.services import rate_gate, supervised

_DATABASE_LOST = re.compile(
    r"ConnectionRefusedError|ConnectionDoesNotExistError|CannotConnectNow|TooManyConnections|EMAXCONN|"
    r"connection was closed in the middle|Connect call failed|the database system is|DeadlockDetected|"
    r"SerializationError", re.I)
# A stage that still met the rate limit after an hour of retries (rate_gate.py slows it down first).
_RATE_LIMITED = re.compile(r"RateLimitedTooLongError")
_DISK_FULL = re.compile(r"No space left on device|DiskFullError|could not extend file|not enough space on the disk", re.I)
DATABASE_TRIES = 5


# The reviews --accept-ontologies lets CHOOSE FOR ME pass; every other review waits for a person.
ONTOLOGY_REVIEWS = ("review-merged-ontology", "review-expanded-ontology", "review-table-classes")


class Stop(Exception):
    """End this session; the run can be continued. `status`: paused, failed or awaiting user."""

    def __init__(self, status: str, kind: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.status = status
        self.problem = {"kind": kind, "message": message, **details}


def settings_for_runs() -> dict[str, Any]:
    return get_settings().app_config.get("ingestion") or {}


class Engine:
    def __init__(self, control: Control, run: dict[str, Any], *, spawned: Callable[[str, Any], None] | None = None):
        self.control = control
        self.id: str = run["id"]
        self.plan: dict[str, Any] = run["plan"]
        self.state: dict[str, Any] = run["state"]
        self.folder = Path(run["folder"])
        self.live = get_settings().database_url
        if databases.name_of(self.live) != run["graph_database"]:
            raise IngestError(f"Run {self.id} belongs to the database {run['graph_database']}, but DATABASE_URL names "
                              f"{databases.name_of(self.live)}.")
        self.names = databases.names(run["graph_database"], self.id)
        self.settings = settings_for_runs()
        self.lease = int(self.settings.get("lease_seconds", 60))
        self.request: str | None = None
        self.lost = False
        self.spawned = spawned or (lambda name, process: None)  # tests interrupt here
        self.gpu: GpuSteps | None = None  # set for each session
        self.group = machine.container()
        pressure = self.settings.get("memory_pressure") or {}
        self.slow_at = float(pressure.get("slow_at", 0.8))  # later steps start with half the requests
        self.pause_at = float(pressure.get("pause_at", 0.9))  # the step is asked to stop, and the run pauses
        # cgroup v2: % of the last ten seconds in which work waited for memory ("some avg10" of
        # memory.pressure). Above it, the same as slow_at, whatever the share in use.
        self.stall_at = float(pressure.get("stall_avg10", 10))
        self.memory_seen = {"share": 0.0, "stall": 0.0}  # the highest the engine read in this session
        self.memory_full: float | None = None  # the share in use when the step was stopped for memory
        self.slowed = False
        self.kills_before: int | None = None

    @property
    def copies(self) -> bool:
        return self.plan["copy_database"]

    @property
    def work_dsn(self) -> str:
        return databases.with_name(self.live, self.names["work"]) if self.copies else self.live

    @property
    def test_in_work(self) -> bool:
        """The test runs in the working copy (it covers most of the documents), so
        the full run continues from it instead of doing the test's work again."""
        return bool(self.plan.get("test_in_working_copy"))

    @property
    def test_dsn(self) -> str:
        if not self.copies:
            return self.live
        return self.work_dsn if self.test_in_work else databases.with_name(self.live, self.names["smoke"])

    async def remember(self, **state: Any) -> None:
        self.state |= state
        await self.control.update(self.id, state=state)

    # --- the session ---

    async def work(self) -> str:
        """Run until the end or until something has to wait. Returns the run's status."""
        await self.control.take(self.id, self.lease)
        beat = asyncio.create_task(self._heartbeat())
        try:
            await self.control.update(self.id, status="running", problem=None)
            await self._verify_resumable()
            await self._retest_if_stale()
            await self.control.close_open_charges(self.id)
            config = yaml.safe_load((self.folder / "config.yaml").read_text(encoding="utf-8")) or {}
            limits = (config.get("ingestion") or {}).get("stage_limits_usd") or {}
            await self.control.set_limits(self.id, self.plan["max_cost_usd"], {k: float(v) for k, v in limits.items()})
            self.gpu = GpuSteps(self, config, registry.providers())
            await self.gpu.begin()
            rows = await self.control.stages(self.id)
            pending = [r["name"] for r in rows if r["status"] not in ("completed", "completed with warnings", "skipped")]
            for i, name in enumerate(pending):
                self._obey_request()
                if next(r for r in rows if r["name"] == name)["status"] == "failed" and (
                        n := supervised.forget_unusable_replies(self.folder)):
                    await self.control.event(self.id, "retry", f"{n} unusable replies will be asked for again")
                self.gpu.pending = pending[i:]
                await self.gpu.before(name, pending[i + 1:])
                await self._stage(name)
            return await self._finish()
        except Stop as stop:
            await self._release_gpu(f"the run is {stop.status}")
            await self.control.update(self.id, status=stop.status, problem=stop.problem)
            await self.control.event(self.id, stop.status, str(stop), details=stop.problem)
            return stop.status
        except LeaseLost:
            self.lost = True
            raise
        finally:
            await self._release_gpu("the session ended")
            beat.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await beat
            if not self.lost:
                await self.control.release(self.id)

    async def _heartbeat(self) -> None:
        good = time.monotonic()
        while True:
            try:
                self.request = await self.control.beat(self.id, self.lease) or self.request
                good = time.monotonic()
                if self.gpu is not None:
                    with contextlib.suppress(Exception):  # the watchdog's deadline still holds
                        await self.gpu.beat()
            except LeaseLost:
                self.lost = True
                return
            except Exception as exc:  # the database restarts: keep trying while the lease is ours
                if time.monotonic() - good > self.lease * 0.8:
                    print(f"[ingest] the control database does not answer: {exc}", file=sys.stderr, flush=True)
                    self.lost = True
                    return
            await asyncio.sleep(min(5.0, self.lease / 4))

    def _obey_request(self) -> None:
        if self.lost:
            raise LeaseLost(self.id)
        if self.request:
            raise Stop("paused", "request", "Paused as requested. Finished work is saved; continue with `ingest resume`.")

    async def _verify_resumable(self) -> None:
        if self.copies and self.state.get("copied") and not self.state.get("published"):
            async with databases.admin(self.live) as con:
                if not await databases.exists(con, self.names["work"]) and not await databases.exists(
                        con, self.names["previous"]):
                    raise Stop("failed", "error", f"The working copy {self.names['work']} is gone. "
                                                  "End this run with `ingest cancel` and start again.")

    async def _retest_if_stale(self) -> None:
        """Never continue from a test made with other settings: when the run's plan
        or settings changed after its test, or the test was rejected, the test's
        results are discarded (with the working copy when the test ran in it, or
        when later steps already used them) and the test runs again."""
        if self.state.get("published") or not (made := self.state.get("test_fingerprint")):
            return
        why = self.state.get("retest")
        if why is None and made != results_fingerprint(self.plan, self.folder):
            why = "the run's plan or settings changed after its test"
        if why is None:
            return
        if not self.copies:
            raise Stop("failed", "error", f"The test must run again ({why}), but it was written into the graph itself "
                                          "(this server cannot hold a copy), so it cannot be taken back. End this run "
                                          f"with `ingest cancel {self.id}`; restore the graph from a backup if needed.")
        rows = await self.control.stages(self.id)
        names = [r["name"] for r in rows]
        done = {r["name"] for r in rows if r["status"] in ("completed", "completed with warnings", "skipped")}
        after_test = names[names.index("review-test") + 1:] if "review-test" in names else []
        whole = self.test_in_work or bool(done & set(after_test))
        start = names.index("copy-database" if whole else "copy-for-test")
        async with databases.admin(self.live) as con:
            await databases.drop(con, self.names["smoke"])
            if whole:
                await databases.drop(con, self.names["work"])
        for name in names[start:]:
            await self.control.end_stage(self.id, name, "pending")
        await self.control.all("DELETE FROM approvals WHERE run_id = :r AND kind = 'review-test'", r=self.id)
        self.state = {k: v for k, v in self.state.items()
                      if k not in ("retest", "test_fingerprint", "test_documents", *(("copied",) if whole else ()))}
        await self.control.all("UPDATE runs SET state = state - 'retest' - 'test_fingerprint' - 'test_documents'"
                               + (" - 'copied'" if whole else "") + " WHERE id = :r", r=self.id)
        await self.control.event(self.id, "retest", f"The test runs again: {why}. Its results were discarded"
                                 + (", with the working copy." if whole else "."))

    async def _release_gpu(self, why: str) -> None:
        """Never raises: a GPU that cannot be confirmed stopped is told about loudly instead."""
        if self.gpu is None or self.gpu.rental is None:
            return
        try:
            await self.gpu.end(why)
        except Exception as exc:
            message = f"THE GPU MAY STILL BE BILLING. {exc}"
            print(f"[ingest] {message}", file=sys.stderr, flush=True)
            with contextlib.suppress(Exception):
                await self.control.event(self.id, "gpu", message)
                await self.control.update(self.id, problem={"kind": "gpu", "message": message})

    async def _finish(self) -> str:
        await self._release_gpu("the run is finished")  # before the cost is added up
        stages = await self.control.stages(self.id)
        status = "completed with warnings" if any(s["status"] == "completed with warnings" for s in stages) else "completed"
        (self.folder / supervised.JOURNAL).unlink(missing_ok=True)  # recovery state, not a cache
        await self.control.update(self.id, status=status, problem=None)
        done = ("The prebuilt ontology is saved." if (self.plan.get("ontology") or {}).get("build")
                else "The new graph is live.")
        await self.control.event(self.id, status, f"{done} " + await self._spent())
        await self._upload_statistics()
        return status

    async def _upload_statistics(self) -> None:
        """Once per run, when nothing more is paid for, so the cost is in it. Never fails the run."""
        from backend.app.evals import langsmith_sync

        if not (stats := self.state.get("statistics")):
            return
        try:
            said = await asyncio.wait_for(asyncio.to_thread(
                langsmith_sync.maybe_upload_corpus, stats, label=self.folder.name, log=lambda _: None), 120)
        except Exception as exc:  # a timeout; the upload itself never raises
            said = f"upload skipped: {type(exc).__name__}"
        await self.control.event(self.id, "langsmith", "Statistics and cost saved locally (LangSmith is not set up)."
                                 if said == langsmith_sync.NOT_SENT else f"Statistics and cost: LangSmith {said}")

    async def _spent(self) -> str:
        """Also adds the cost to the statistics, now that nothing more is paid for."""
        b, e = await self.control.budget(self.id), self.plan.get("estimate")
        cost = cost_figures(b, e)
        if stats := self.state.get("statistics"):
            await self.remember(statistics=stats | {"cost": cost})
            atomic_write_json(self.folder / "statistics.json", self.state["statistics"])
        said = f"Spent {cost_text(cost)}" + (f"; estimated ${e['expected']:.2f}." if e else ".")
        if n := b["uncertain_calls"]:
            said += f" {n} request{'s' if n > 1 else ''} without a complete reply may have been billed: see `ingest resolve {self.id}`."
        return said

    async def _warn_about_money(self) -> None:
        """Once for each level of ingestion.warn_at that is reached."""
        if (cap := self.plan["max_cost_usd"]) is None:
            return
        spent = (await self.control.budget(self.id))["spent"]
        reached = [x for x in self.settings.get("warn_at") or [] if spent >= float(x) * cap]
        if reached and max(reached) > self.state.get("warned_at", 0):
            await self.remember(warned_at=max(reached))
            await self.control.event(self.id, "budget", f"${spent:.2f} of the limit of ${cap:.2f} is spent")

    # --- one stage ---

    async def _stage(self, name: str) -> None:
        internal = {"copy-database": self._copy, "copy-for-test": self._copy_for_test, "check-graph": self._check_graph,
                    "publish": self._publish}
        test = name.startswith(TEST)
        if name.startswith("review-"):
            return await self._review(name)
        if name in internal:
            await self.control.start_stage(self.id, name, None)
            try:
                check = await internal[name]()
            except IngestError as exc:
                await self.control.end_stage(self.id, name, "failed", problem={"message": str(exc)})
                raise Stop("failed", "error", str(exc)) from exc
            except Stop as stop:
                await self.control.end_stage(self.id, name, "pending" if stop.status != "failed" else "failed",
                                             problem=stop.problem)
                raise
            return await self._done(name, check)
        stage = COMMANDS[name.removeprefix(TEST)]
        c = Context(self.plan, self.state, output=Path(self.plan["output"]), folder=self.folder, test=test,
                    dsn=self.test_dsn if test else self.work_dsn)
        if reason := stage.skip(c):
            await self.control.end_stage(self.id, name, "skipped", result={"message": reason})
            return None
        await self._run_command(name, stage, c)

    async def _done(self, name: str, check: Check, exit_code: int | None = None) -> None:
        status = "completed with warnings" if check.warning else "completed"
        if check.state:  # before the stage is marked: a kill in between only repeats it
            await self.remember(**check.state)
        await self.control.end_stage(self.id, name, status, exit_code=exit_code, result={"message": check.message})
        await self.control.event(self.id, status, check.message, stage=name)

    async def _run_command(self, name: str, stage: Stage, c: Context) -> None:
        tries: dict[str, int] = {}
        while True:
            self._obey_request()
            await self._ready_for(stage)
            if not self.copies and c.dsn == self.live and not self.state.get("chat_stopped"):
                await self._stop_chat()
            attempt = await self.control.start_stage(self.id, name, None)
            log = self.folder / "logs" / f"{name.replace(': ', '-')}-{attempt}.log"
            await self.control.all("UPDATE stages SET log = :l WHERE run_id = :r AND name = :n",
                                   l=str(log), r=self.id, n=name)
            await self.control.event(self.id, "started", f"started; log: {log}", stage=name)
            code = await self._execute(name, stage.command(c), c, log)
            problem = self._problem(code, log)
            if problem is None:
                check = await self._check(stage, c)
                if check.ok:
                    return await self._done(name, check, code)
                problem = {"kind": "check", "message": f"The result is not complete: {check.message}"}
            kind = problem["kind"]
            problem |= {"stage": name, "log": str(log)}
            tries[kind] = tries.get(kind, 0) + 1
            if await self._recover(name, kind, tries[kind]):
                continue
            status = "paused" if kind in _PAUSE else "failed"
            await self.control.end_stage(self.id, name, "paused" if status == "paused" else "failed", exit_code=code,
                                         problem=problem)
            if stage.optional and status == "failed":
                await self.control.end_stage(self.id, name, "completed with warnings", exit_code=code,
                                             problem=problem, result={"message": problem["message"]})
                await self.control.event(self.id, "warning", problem["message"], stage=name)
                return None
            raise Stop(status, **problem)

    async def _recover(self, name: str, kind: str, tried: int) -> bool:
        """Whether to run the stage again now. No rule changes a model or a quality setting."""
        if kind == "database" and tried <= DATABASE_TRIES:
            wait = min(30, 2 ** (tried - 1))
            await self.control.event(self.id, "retry", f"the database did not answer; again in {wait} s", stage=name)
            await asyncio.sleep(wait)
            return True
        if kind in ("memory", "killed") and tried == 1 and self.memory_full is None:
            self._halve_concurrency()
            await self.control.event(self.id, "retry", "stopped by the system, probably out of memory; "
                                                       "again with half as many requests at a time", stage=name)
            return True
        if kind == "check" and tried == 1:
            n = supervised.forget_unusable_replies(self.folder)
            await self.control.event(self.id, "retry", f"not complete; trying what is missing once more "
                                                       f"({n} unusable replies dropped)", stage=name)
            return True
        return False

    async def _check(self, stage: Stage, c: Context) -> Check:
        path = self.folder / supervised.REPORT
        report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return await stage.check(c, report)

    def _problem(self, code: int, log: Path) -> dict[str, Any] | None:
        if code == 0:
            return None
        path = self.folder / supervised.PROBLEM
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if self.lost:
            raise LeaseLost(self.id)
        if self.gpu is not None and self.gpu.out_of_time:
            return {"kind": "gpu", "message": "The approved GPU time is used up, so the GPU was released. Finished work "
                                              "is saved; `ingest resume` asks you to approve a new rental."}
        if self.request:
            return {"kind": "request", "message": "Paused as requested. Finished work is saved; continue with "
                                                  "`ingest resume`."}
        if self.memory_full is not None:
            return {"kind": "memory", "message": f"Memory was {self.memory_full:.0%} full, so the step was stopped "
                                                 "before the system would kill it. Finished work is saved; close "
                                                 "other programs, then resume (with half as many requests at a time)."}
        if code in (-9, 137):
            return self._killed()
        tail = _tail(log)
        if _DISK_FULL.search(tail):
            return {"kind": "disk", "message": "The disk is full. Free some space, then resume."}
        if _RATE_LIMITED.search(tail):
            return {"kind": "rate_limit", "message": "The provider kept refusing requests over its rate limit for an "
                                                     "hour, although fewer were sent each time. Finished work is saved; "
                                                     "resume later, when other programs use less of the same key."}
        if _DATABASE_LOST.search(tail):
            return {"kind": "database", "message": "The database does not answer. Check that it runs, then resume."}
        last = next((line for line in reversed(tail.splitlines()) if line.strip()), "no output")
        return {"kind": "error", "message": f"The command ended with an error: {last.strip()[:500]}"}

    async def _execute(self, name: str, command: list[str], c: Context, log: Path) -> int:
        for leftover in (supervised.PROBLEM, supervised.REPORT, rate_gate.STATUS_FILE):
            (self.folder / leftover).unlink(missing_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        documents = self.state["test_documents"] if c.test and "test_documents" in self.state else self.plan["files"]
        atomic_write_json(self.folder / "documents.json", documents)
        env = os.environ | {
            "DATABASE_URL": c.dsn, "CONTROL_DATABASE_URL": control_dsn(), "YEGI_BUDGET_RUN": self.id,
            "YEGI_RUN_DIR": str(self.folder), "YEGI_STAGE": name, "YEGI_SUPERVISED": "1",
            "YEGI_DOCUMENT_LIST": str(self.folder / "documents.json"),
            "YEGI_SOURCE_ROOTS": json.dumps(self.plan.get("source_roots") or []),
            "APP_CONFIG_PATH": str(self.folder / "config.yaml"), "MODELS_CONFIG_PATH": str(self.folder / "models.yaml"),
            "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1",
            "PYTHONHASHSEED": "0"}  # a prompt built from a set must be the same after a restart
        # Never a table: the run's own documents and test set (structured/discovery.py).
        env["YEGI_TABLES_EXCLUDE"] = json.dumps(self.plan.get("not_tables") or (
            [self.plan["testset"]] if self.plan.get("testset") else []))
        env["YEGI_TABLES_TXT"] = "1" if self.plan.get("tables_txt") else ""
        if self.settings.get("log_level"):  # Settings > Logs; unset: the programs log as they always did
            env["YEGI_LOG_LEVEL"] = str(self.settings["log_level"])
        if self.copies:
            env["YEGI_WORKING_COPY"] = "1"
        if not c.test:
            env["YEGI_GRAPH_DATABASE"] = databases.name_of(self.live)  # the name in reports, not the copy's
        if self.gpu is not None:  # every step while it is rented: one that calls it unplanned still works
            env |= self.gpu.env
        with log.open("w", encoding="utf-8") as out:
            process = subprocess.Popen(
                [sys.executable, "-m", "backend.app.cli", *command], cwd=REPO_ROOT, env=env, stdin=subprocess.PIPE,
                stdout=out, stderr=subprocess.STDOUT,
                # Ctrl-C is for us: we ask the stage to stop after the replies being written.
                **({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
                   else {"start_new_session": True}))
        self.spawned(name, process)
        assert process.stdin is not None
        asked, looked, measured = False, time.monotonic(), 0.0
        self.memory_full, self.kills_before = None, machine.oom_kills(self.group) if self.group else None
        try:
            while process.poll() is None:
                await asyncio.sleep(0.5)
                if time.monotonic() - looked > 10:
                    with contextlib.suppress(Exception):  # the heartbeat decides when that database is gone
                        await self._warn_about_money()
                    looked = time.monotonic()
                if time.monotonic() - measured > 2:
                    measured = time.monotonic()
                    await self._watch_memory(name)
                if self.lost:
                    process.kill()
                elif not asked and (self.request or self.memory_full or (self.gpu is not None and self.gpu.due())):
                    if not self.request and not self.memory_full:
                        self.gpu.out_of_time = True
                    asked = True
                    with contextlib.suppress(OSError):
                        process.stdin.write(b"s")
                        process.stdin.flush()
        finally:  # also when we are interrupted: never leave a stage running
            with contextlib.suppress(OSError):
                process.stdin.close()
            process.wait()
            self._keep_requests(name)
        if not self.lost:
            await self.control.close_open_charges(self.id)
            await self._warn_about_money()
            seen = self.state.get("memory_seen") or {}
            if any(v > seen.get(k, 0) for k, v in self.memory_seen.items()):
                await self.remember(memory_seen={k: max(v, seen.get(k, 0)) for k, v in self.memory_seen.items()})
        return process.returncode

    def _keep_requests(self, name: str) -> None:
        """The step's measured requests: folded into the user cache for the next plan
        (rate_gate.save_shapes), and kept in the run's folder as `requests-<step>.json`
        (what it sent at once, raises, cuts, 429s), since the next step starts afresh."""
        status_file = self.folder / rate_gate.STATUS_FILE
        if not status_file.exists():
            return
        with contextlib.suppress(Exception):
            rate_gate.save_shapes(status_file, cache_root() / rate_gate.SHAPES_FILE)
        with contextlib.suppress(OSError):
            shutil.copyfile(status_file, self.folder / f"requests-{re.sub(r'[^a-z0-9-]+', '-', name.lower())}.json")

    async def _watch_memory(self, name: str) -> None:
        """Under memory pressure: first make later steps lighter, then stop this one
        before the system kills it (`ingestion.memory_pressure`)."""
        now = machine.memory_in_use(self.group)
        if now is None or self.memory_full is not None:
            return
        share, limit = now
        stall = machine.stall(self.group)
        self.memory_seen["share"] = max(self.memory_seen["share"], round(share, 3))
        if stall is not None:
            self.memory_seen["stall"] = max(self.memory_seen["stall"], stall)
        if share >= self.pause_at:
            self.memory_full = share
            if not self.slowed:
                self.slowed = True
                self._halve_concurrency()
            await self.control.event(self.id, "warning", f"memory is {share:.0%} full; the step is asked to stop "
                                                         "after the replies it is waiting for", stage=name)
        elif (share >= self.slow_at or (stall is not None and stall > self.stall_at)) and not self.slowed:
            self.slowed = True
            self._halve_concurrency()
            why = (f"memory is {share:.0%} full (of {limit / 2**20:,.0f} MB)" if share >= self.slow_at else
                   f"work waited for memory {stall:.0f}% of the last ten seconds (memory is {share:.0%} full)")
            await self.control.event(self.id, "warning", f"{why}; the next steps make half as many requests at a time",
                                     stage=name)

    def _killed(self) -> dict[str, Any]:
        """A step the system killed: out of memory only when the container says so."""
        after = machine.oom_kills(self.group) if self.group else None
        if after is not None and self.kills_before is not None and after > self.kills_before:
            limit = f" (the limit is {self.group.memory_limit / 2**20:,.0f} MB)" if self.group.memory_limit else ""
            return {"kind": "memory", "message": f"The step ran out of memory and the system stopped it{limit}. "
                                                 "Close other programs or lower `concurrency` in config.yaml."}
        return {"kind": "killed", "message": "The system stopped the step; the cause is unknown (out of memory is one "
                                             "possibility, another program is another). Finished work is saved."}

    async def _ready_for(self, stage: Stage) -> None:
        free, need = shutil.disk_usage(self.folder).free, int(self.settings.get("min_free_disk_mb", 500)) * 10**6
        if free < need:
            raise Stop("paused", "disk", f"Only {free / 1e6:.0f} MB of disk space is left; {need / 1e6:.0f} MB are kept "
                                         "free. Free some space, then resume.")
        if stage.reads is None:
            return
        folder = Path(self.plan[stage.reads])
        mark = (self.plan.get("sources") or {}).get(stage.reads)
        for _ in range(3):
            if inputs.connected(folder, mark):
                break
            await asyncio.sleep(float(self.settings.get("source_wait_seconds", 10)))
        else:
            if mark and inputs.moved(folder, mark):
                raise Stop("paused", "source", f"The folder {folder} has the same files but is on another device than "
                                               "when the run started, as after a network share or a Docker Desktop "
                                               "folder is mounted again. If it is the same folder, continue with "
                                               f"`ingest resume {self.id} --accept-folder`.")
            raise Stop("paused", "source", f"The folder {folder} is not connected, or is not the drive it was when the "
                                           "run started. Connect it, then resume.")
        roots = [Path(r) for r in self.plan.get("source_roots") or []] or None
        if stage.reads == "documents" and (gone := inputs.changed(folder, await self.control.items(self.id), roots)):
            raise Stop("paused", "source", f"{len(gone)} documents changed or are missing since the run started: "
                                           f"{', '.join(gone[:5])}. Put them back, or cancel and start again.")

    def _halve_concurrency(self) -> None:
        path = self.folder / "config.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        config["concurrency"] = {k: max(1, v // 2) if isinstance(v, int) else v
                                 for k, v in (config.get("concurrency") or {}).items()}
        atomic_write_text(path, yaml.safe_dump(config, sort_keys=False, allow_unicode=True))

    # --- reviews ---

    async def _review(self, name: str) -> None:
        subject, what = self.subject_of(name)
        if name == "review-table-classes" and not self.state.get("table_classes"):
            await self.control.end_stage(self.id, name, "skipped", result={"message": "the tables need no new classes"})
            return
        if not await self.control.approved(self.id, name, subject):
            if await self._wait_with_the_gpu(name, subject, what):
                return await self._approved_by(name, subject)
            if not (why := self._passes_alone(name)):
                await self.control.end_stage(self.id, name, "awaiting user")
                raise Stop("awaiting user", "review", what + f" Then continue with `ingest approve {self.id}`.", stage=name)
            await self.control.approve(self.id, name, subject, by=f"nobody: {why}")
            await self.control.event(self.id, "review", f"passed without a person: {why}", stage=name)
            return await self._done(name, Check(True, f"passed without a person: {why}"))
        await self._approved_by(name, subject)

    async def _approved_by(self, name: str, subject: str) -> None:
        """Ends the review, saying who approved it."""
        row = await self.control.one("SELECT decided_by FROM approvals WHERE run_id = :r AND kind = :k AND subject = :s "
                                     "AND decision = 'approved' ORDER BY decided_at DESC LIMIT 1",
                                     r=self.id, k=name, s=subject)
        who = (row or {}).get("decided_by") or "the user"
        await self.control.event(self.id, "review", f"approved by {who}", stage=name)
        await self._done(name, Check(True, f"approved by {who}"))

    async def _wait_with_the_gpu(self, name: str, subject: str, what: str) -> bool:
        """A review while the GPU is rented and still needed: wait for the approval at most
        `idle_seconds`, then release it. Approval and expiry claim the same row; one wins."""
        gpu = self.gpu
        if gpu is None or gpu.rental is None or not gpu.needed_after(gpu.pending[1:]) or (
                self._passes_alone(name)):
            return False
        idle = gpu.g["idle_seconds"]
        if idle > 0:
            until = gpu.clock() + idle
            await self.control.end_stage(self.id, name, "awaiting user")
            await self.control.update(self.id, status="awaiting user", problem={
                "kind": "review", "stage": name, "gpu_wait_until": until,
                "message": what + f" The rented GPU waits {idle} s for `ingest approve {self.id}`, then it is released."})
            await self.control.event(self.id, "gpu", f"waiting {idle} s for the review with the GPU kept", stage=name)
            while gpu.clock() < until:
                if await self.control.approved(self.id, name, subject):
                    break
                self._obey_request()
                await asyncio.sleep(min(1.0, max(0.05, until - gpu.clock())))
            expired = await self.control.one("UPDATE runs SET problem = problem - 'gpu_wait_until' WHERE id = :r "
                                             "AND problem ? 'gpu_wait_until' RETURNING id", r=self.id)
            if not expired:  # the approval claimed it first; it is being written
                for _ in range(100):
                    if await self.control.approved(self.id, name, subject):
                        await self.control.update(self.id, status="running", problem=None)
                        return True
                    await asyncio.sleep(0.1)
        await gpu.end("nobody approved the review in time" if idle > 0 else "a review started")
        return False

    def subject_of(self, name: str) -> tuple[str, str]:
        """What exactly is approved, as a hash, and what to look at."""
        from backend.app.services.versioning import sha256_of_file

        if name == "review-subset":
            return self.state["selection_sha256"], f"Look at the chosen documents in {self.state['selection']}."
        if name == "review-test":
            return "test", (f"The test run is finished: {len(self.state['test_documents'])} documents. "
                            f"Its results are in `ingest status {self.id}`.")
        if name == "review-prebuilt":
            from backend.app.ingestion.stages import prebuilt_folder

            where = prebuilt_folder(Context(self.plan, self.state, output=Path(self.plan["output"])))
            return sha256_of_file(where / "additions.owl"), (
                "Check the classes kept and dropped on the run's page in the browser: parents, other names, descriptions "
                f"and reasons (also in {where / 'classes.md'}). Protégé is not needed. When you approve, additions.owl is "
                f"saved into prebuilt_ontologies/{self.plan['ontology']['domain']}/ with its hash; nothing in the graph changes.")
        if name == "review-table-metadata":
            files = table_metadata_files(self.folder)
            subject = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
            return subject, (
                f"Check the metadata of the {len(files)} data tables in {self.folder / TABLE_METADATA}: one Markdown "
                "file per table, with its columns and the queries answers may use. To change a query, edit its "
                "```json spec (the ```sql is made from it). Changes are checked, then used with --apply-edits; "
                "without it they are only listed.")
        folder = Path(self.state["ontology"])
        return sha256_of_file(folder / "merged.json"), (
            f"Open {folder / 'merged.owl'} in Protégé and check the classes. To use changes you saved there, add "
            "--apply-edits; without it they are only listed.")

    def _passes_alone(self, name: str) -> str | None:
        """Why this review may pass without a person, or None: it waits. Every
        review waits, also with CHOOSE FOR ME, except the two ontology reviews
        when the user gave --accept-ontologies at the start."""
        if (self.plan["mode"] == CHOOSE_FOR_ME and self.plan.get("accept_ontologies")
                and name in ONTOLOGY_REVIEWS):
            return "--accept-ontologies was given when the run was started (CHOOSE FOR ME)"
        return None

    # --- databases ---

    async def _copy(self) -> Check:
        if not self.copies:
            return Check(True, "this server cannot hold a copy; CHAT waits while the graph is written")
        size = await databases.size_of(self.live)
        last = await self.control.one("SELECT state->'copy_rate' AS rate FROM runs WHERE state ? 'copy_rate' "
                                      "ORDER BY created_at DESC LIMIT 1")
        rate = float(last["rate"]) if last else 45.0  # seconds per GB; the slowest of the copies measured so far
        seconds, limit = size / 1e9 * rate, int(self.settings.get("max_pause_seconds", 60))
        if seconds > limit and not await self.control.approved(self.id, "copy-database", "pause"):
            raise Stop("awaiting user", "pause", f"Copying the graph ({size / 1e9:.1f} GB) would pause CHAT for about "
                                                 f"{seconds:.0f} seconds; the limit is {limit}. Continue with "
                                                 f"`ingest approve {self.id}` when that suits you.", stage="copy-database")
        host = databases.make_url(self.live).host
        if host in ("localhost", "127.0.0.1", "::1") and shutil.disk_usage(self.folder).free < size * (
                2 if self.plan["test_run"] else 1) + int(self.settings.get("min_free_disk_mb", 500)) * 10**6:
            raise Stop("paused", "disk", f"There is not enough disk space to copy the graph ({size / 1e9:.1f} GB).")
        async with self._chat_paused("The knowledge graph is being copied for an update.", limit=int(2 * seconds) + limit):
            before = await databases.fingerprint(self.live)
            started = time.monotonic()
            await databases.copy(self.live, self.names["work"])
            took = time.monotonic() - started
        return Check(True, f"{size / 1e6:.0f} MB copied; CHAT was paused for {took:.1f} s", state={
            "copied": True, "live_before": before, **({"copy_rate": took / (size / 1e9)} if size > 10**8 else {})})

    async def _copy_for_test(self) -> Check:
        if self.copies and not self.test_in_work:
            async with databases.admin(self.live) as con:
                await databases.drop(con, self.names["smoke"])
                await con.execute(databases.text(f"CREATE DATABASE {databases.quoted(self.names['smoke'])} TEMPLATE "
                                                 f"{databases.quoted(self.names['work'])}"))
        async with databases.connect(self.work_dsn) as con:
            fresh = await new_documents(con, self.plan["files"], Path(self.plan["documents"])) if self.plan[
                "documents"] else []
        chosen = fresh[:self.plan["test_documents"]]
        where = ("in the working copy: the full run continues from it, so its work is not paid for again"
                 if self.copies and self.test_in_work else "in a separate copy")
        return Check(True, f"the test uses {len(chosen)} documents, {where}", state={
            "test_documents": chosen, "test_fingerprint": results_fingerprint(self.plan, self.folder)})

    async def _check_graph(self) -> Check:
        if problems := await databases.broken(self.work_dsn):
            raise IngestError("The new graph is not complete and is not published: " + "; ".join(problems) + ".")
        now, before = await databases.fingerprint(self.work_dsn), self.state.get("live_before") or {}
        # Only additions are planned here, so fewer documents means something went wrong.
        if now["documents"] < before.get("documents", 0):
            raise IngestError(f"The new graph has {now['documents']} documents; the live one had {before['documents']}.")
        return Check(True, f"complete: {now['documents']:,} documents, {now['entities']:,} entities, "
                           f"{now['relationships']:,} relationships")

    async def _publish(self) -> Check:
        from backend.app.db.engine import dispose_engine
        from backend.app.services.saved_sources import finish_deletions

        if self.copies:
            async with self._chat_paused("The knowledge graph is being replaced by its new version.", limit=60):
                async with databases.admin(self.live) as con:
                    waiting = await databases.exists(con, self.names["work"])
                if waiting:
                    if await databases.fingerprint(self.live) != self.state["live_before"]:
                        raise IngestError(
                            "The live graph was changed by another command after it was copied, and publishing would undo "
                            "that. Nothing was replaced. End this run with `ingest cancel` and start it again.")
                    await databases.switch(self.live, self.names["work"], self.names["previous"])
        await self.remember(published=True)
        await finish_deletions()
        await dispose_engine()
        await self._drop_leftovers()
        if self.state.get("chat_stopped"):
            from backend.app.services.chat_pause import set_status

            await set_status(False)
        return Check(True, "CHAT uses the new graph" + (
            f"; the one before is kept as {self.names['previous']} for `ingest rollback`" if self.copies else ""))

    async def _drop_leftovers(self) -> None:
        """The test database, and the replaced graphs of earlier runs."""
        if not self.copies:
            return
        old = await self.control.all("SELECT id FROM runs WHERE graph_database = :g AND id <> :r",
                                     g=databases.name_of(self.live), r=self.id)
        async with databases.admin(self.live) as con:
            await databases.drop(con, self.names["smoke"])
            for run in old:
                live = databases.name_of(self.live)
                await databases.drop(con, databases.names(live, run["id"])["previous"])
                await databases.drop(con, databases.undone_name(live, run["id"]))

    @contextlib.asynccontextmanager
    async def _chat_paused(self, reason: str, *, limit: int):
        from backend.app.services.chat_pause import pause_chat

        try:
            async with pause_chat(reason, wait_seconds=int(self.settings.get("answer_wait_seconds", 180)),
                                  expires_after=limit):
                yield
        except TimeoutError as exc:
            raise Stop("paused", "chat", f"{exc}. Nothing was changed; resume when CHAT is idle.") from exc

    async def _stop_chat(self) -> None:
        """Without a copy, CHAT would read a half-written graph."""
        from backend.app.services.chat_pause import set_status

        await set_status(True, "The knowledge graph is being updated.")
        await self.remember(chat_stopped=True)
        await self.control.event(self.id, "chat", "CHAT is stopped until the graph is complete")


# Plan entries that do not change what a stage writes: the limit, where the files
# are mounted, what was shown about the run. Anything else that changes after the
# test makes its results stale.
_NOT_RESULTS = frozenset({"max_cost_usd", "sources", "estimate", "gpu", "readiness", "sample", "decisions",
                          "figures", "limits", "quota_bytes", "batch_size", "accept_ontologies", "output",
                          "concurrency"})


def results_fingerprint(plan: dict[str, Any], folder: Path) -> str:
    """What a test's results depend on: the plan, and the run's settings except
    `concurrency` (the engine lowers it under memory pressure; it changes the speed,
    not the results)."""
    import hashlib

    config = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8")) or {}
    config.pop("concurrency", None)
    models = yaml.safe_load((folder / "models.yaml").read_text(encoding="utf-8")) or {}
    used = {k: v for k, v in plan.items() if k not in _NOT_RESULTS}
    return hashlib.sha256(json.dumps([used, config, models], sort_keys=True, default=str).encode()).hexdigest()


_PAUSE = {"gpu", "credit", "key", "model", "outage", "request", "budget", "price", "memory", "killed", "disk", "rate_limit",
          "database", "source"}


def _tail(path: Path, size: int = 20_000) -> str:
    with path.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        fh.seek(max(0, fh.tell() - size))
        return fh.read().decode("utf-8", errors="replace")


async def cancel(control: Control, run: dict[str, Any]) -> None:
    """End a run for good and remove its databases. The live graph stays as it is."""
    from backend.app.services.chat_pause import set_status

    engine = Engine(control, run)
    if run["leased"]:
        await control.update(run["id"], request="cancel")
        raise IngestError("The run is stopping. Cancel it again when it has.")
    from backend.app.gpu.rentals import Rentals

    try:
        for done in await Rentals(control, registry.providers()).recover(run["id"]):
            await control.event(run["id"], "gpu", f"The GPU was released: the run was cancelled (${done['usd'] or 0:.2f}).")
    except Exception as exc:
        raise IngestError(f"The run's GPU could not be confirmed stopped, so the run is not cancelled yet: {exc}") from exc
    if engine.copies:
        async with databases.admin(engine.live) as con:
            for name in ("work", "smoke"):
                await databases.drop(con, engine.names[name])
    (engine.folder / supervised.JOURNAL).unlink(missing_ok=True)
    await control.update(run["id"], status="cancelled")
    if run["state"].get("chat_stopped"):
        await set_status(False)
        await control.event(run["id"], "warning", "The graph was written in place and may be incomplete.")
    await control.event(run["id"], "cancelled", "cancelled")


async def roll_back(control: Control, run: dict[str, Any]) -> str:
    """Give CHAT the graph from before a finished run. Returns the name the
    replaced one keeps."""
    from backend.app.services.chat_pause import pause_chat

    engine = Engine(control, run)
    undone = databases.undone_name(run["graph_database"], run["id"])
    async with databases.admin(engine.live) as con:
        if not await databases.exists(con, engine.names["previous"]):
            raise IngestError(f"The graph from before run {run['id']} is no longer there. Only the newest run can be undone.")
    async with pause_chat("The knowledge graph is being replaced by its earlier version.", wait_seconds=180,
                          expires_after=60):
        await databases.switch(engine.live, engine.names["previous"], undone)
    await control.event(run["id"], "rollback", f"undone; its graph is kept as {undone}")
    return undone
