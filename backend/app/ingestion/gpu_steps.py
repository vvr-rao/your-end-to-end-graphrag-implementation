"""The rented GPU of a run: when it is rented, what the steps are told, when it goes.

* Before the first step that needs the dedicated model, the run stops for the
  user's approval of the terms, unless an approval of the last few minutes is
  waiting. Then the GPU is rented (backend/app/gpu/rentals.py).
* The steps that need it get the run's models.yaml with the rented model filled in,
  and for Modal its address and key in their environment. The key is made for the
  rental and is never stored.
* It is released after the last step that needs it, when the run stops for any
  reason, and before its deadline. A review waits for the user with the GPU kept
  for at most `idle_seconds`; then it is released.
* A session never reuses a GPU a session before it rented: it stops it first.
"""
from __future__ import annotations

import contextlib
import secrets
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.app.core.files import atomic_write_text
from backend.app.gpu import rentals as r
from backend.app.gpu.providers import Endpoint, GpuError, GpuProvider, NoCapacityError, RefusedError
from backend.app.ingestion import estimates as e
from backend.app.ingestion.stages import TEST
from backend.app.services.dedicated_model import PLACEHOLDER

# The tasks each step can call. A step needs the GPU when one of them is on the rented
# model, however few tokens the estimate gives it: the estimate assumes cached
# summaries, and a cache miss still calls the model (live test, 2026-12-21).
# test_gpu_steps.py fails when a task of a shipped preset is in no step here.
STEP_TASKS: dict[str, set[str]] = {
    "preview-subset": {*e.SUMMARIES, "document_summarize", "embed_compress", "class_summarization",
                       "document_type_label"},
    "expand-ontology": {*e.SUMMARIES, *e.CLASSES, *e.TABLE_PROFILE, *e.PDF_TABLES, "document_summarize",
                        "embed_compress", "class_summarization", "document_type_label", "class_pair_judge",
                        "class_validity_judge", "table_concept_grouping"},
    "register-documents": {*e.SUMMARIES, *e.PDF_TABLES, "document_summarize", "embed_compress"},
    "extract-entities": {*e.EXTRACTION, "entity_validate"},
    "load-tables": {*e.TABLE_PROFILE, *e.TABLE_LOAD, "table_concept_grouping"},
    "add-table-classes": {*e.TABLE_CLASSES, "table_concept_grouping", "class_pair_judge", "class_validity_judge"},
    "enrich-geo": {*e.PLACES},
    "generate-artifacts": {*e.ARTIFACTS, "artifact_chunk_extract", "artifact_document_summary", "artifact_merge",
                           "artifact_merge_evaluate", "artifact_merge_revise", "insight_gen", "recommendation_gen"},
    "mine-aliases": {*e.ALIASES},
    "eval-questions": {*e.QUESTION, *e.QUESTION_TABLES},
}
MIN_STEP_SECONDS = 60


def step_uses_gpu(stage: str, tasks: set[str] | list[str]) -> bool:
    return bool(STEP_TASKS.get(stage.removeprefix(TEST), set()) & set(tasks))


def dedicated_tasks(models: dict[str, Any]) -> list[str]:
    return sorted(t for t, spec in (models.get("tasks") or {}).items()
                  if str(spec.get("model")) == PLACEHOLDER and spec.get("enabled") is not False)


def gpu_plan(estimate: dict[str, Any], models: dict[str, Any], config: dict[str, Any],
             names: list[str]) -> dict[str, Any] | None:
    """Which of the run's steps need the rented model, and how long each keeps it busy."""
    tasks = set(dedicated_tasks(models))
    if not tasks:
        return None
    g = settings_of(config)
    used = estimate.get("gpu_tokens") or {}
    stages = {}
    for stage in names:
        if step_uses_gpu(stage, tasks):
            read, written = used.get(stage, (0, 0))
            stages[stage] = max(MIN_STEP_SECONDS, round(read / g["input_tokens_per_second"]
                                                        + written / g["output_tokens_per_second"]))
    return {"tasks": sorted(tasks), "stages": stages}


def settings_of(config: dict[str, Any]) -> dict[str, Any]:
    g = ((config.get("ingestion") or {}).get("gpu")) or {}
    return {"providers": list(g.get("providers") or ["deepinfra", "modal"]),
            "idle_seconds": int(g.get("review_idle_seconds", 300)),
            "approval_valid_seconds": int(g.get("approval_valid_seconds", 900)),
            "check_seconds": int(g.get("watchdog_interval_seconds", 300)),
            "stop_seconds": int(g.get("stop_seconds", 300)),
            "hard_cap": bool(g.get("hard_cap", False)),
            "output_tokens_per_second": float(g.get("output_tokens_per_second", 2000)),
            "input_tokens_per_second": float(g.get("input_tokens_per_second", 20000))}


class GpuSteps:
    def __init__(self, engine: Any, config: dict[str, Any], providers: dict[str, GpuProvider], *, clock: Callable[[], float] = time.time,
                 sleep: Any = None) -> None:
        import asyncio

        self.engine = engine
        self.plan: dict[str, Any] | None = engine.plan.get("gpu")
        self.g = settings_of(config)
        self.clock = clock
        self.rentals = r.Rentals(engine.control, providers, clock=clock, sleep=sleep or asyncio.sleep)
        self.providers = providers
        self.rental: int | None = None  # rented by this session
        self.deadline = 0.0
        self.env: dict[str, str] = {}
        self.models_path: Path | None = None
        self.out_of_time = False
        self.pending: list[str] = []  # the steps not done yet, set by the engine
        self.watchdog: Any = None
        self.tag = ""
        self.unprotected = False
        self._beaten = 0.0

    @property
    def run_id(self) -> str:
        return self.engine.id

    def needs(self, stage: str) -> bool:
        """From the tasks, not from the plan's list, so a run planned before a step was
        known to need the GPU gets it when resumed."""
        return bool(self.plan) and step_uses_gpu(stage, self.plan["tasks"])

    def needed_after(self, names: list[str]) -> bool:
        return any(self.needs(n) for n in names)

    # --- the session ---

    async def begin(self) -> None:
        """Stop what sessions that ended left running: of this run, and of runs nobody works on."""
        idle = await self.engine.control.all(
            "SELECT DISTINCT r.run_id FROM rentals r JOIN runs u ON u.id = r.run_id WHERE r.state = ANY(:s) "
            "AND (r.run_id = :me OR u.lease_until IS NULL OR u.lease_until < now())", s=list(r.OPEN), me=self.run_id)
        for row in idle:
            for done in await self.rentals.recover(row["run_id"]):
                await self.engine.control.event(
                    done["run_id"], "gpu", f"A GPU left by a session that ended was stopped (${done['usd'] or 0:.2f}).")

    async def end(self, why: str) -> None:
        if self.rental is not None:
            rental, self.rental = self.rental, None
            self.env = {}
            row = await self.rentals.release(rental, why)
            if self.watchdog is not None:
                with contextlib.suppress(Exception):
                    await self.watchdog.forget(self.tag)
            await self.engine.control.event(self.run_id, "gpu", f"The GPU was released: {why}. It cost "
                                                                f"${row['usd'] or 0:.2f}.")

    # --- before each step ---

    async def before(self, stage: str, later: list[str]) -> None:
        if self.rental is not None and not self.needs(stage) and not self.needed_after(later):
            await self.end("no step left needs it")
        if not self.needs(stage):
            return
        if self.rental is not None and self.clock() >= self.deadline - self.g["stop_seconds"]:
            await self.end("its approved time is used up")
            self.out_of_time = True
        if self.rental is None:
            await self._rent(stage)

    async def _rent(self, stage: str) -> None:
        from backend.app.ingestion.engine import Stop

        approval = await self.rentals.approval(self.run_id, valid_seconds=self.g["approval_valid_seconds"])
        if approval is None:
            raise Stop("awaiting user", "gpu", await self.ask_text(stage), stage=stage)
        key = secrets.token_urlsafe(32) if approval["provider"] == "modal" else None
        self.watchdog = await self._protection(approval, stage)
        await self.engine.control.event(self.run_id, "gpu", f"renting {approval['offer']['label']} from "
                                                            f"{approval['provider']}", stage=stage)
        try:
            endpoint = await self.rentals.start(approval["id"], api_key=key, watchdog=self.watchdog)
        except (NoCapacityError, RefusedError) as exc:
            raise Stop("awaiting user", "gpu", f"{approval['provider']} could not rent it: {exc}. "
                       + await self.ask_text(stage, skip=approval["provider"]), stage=stage,
                       skip=approval["provider"]) from exc
        except GpuError as exc:
            raise Stop("paused", "gpu", str(exc), stage=stage) from exc
        row = await self.rentals.get(approval["id"])
        self.rental, self.deadline, self.tag = approval["id"], row["ends"], row["tag"]
        self.unprotected = bool(approval["terms"].get("unprotected"))
        self._use(endpoint, key)
        await self.engine.control.event(self.run_id, "gpu", f"the GPU answers; it is released by "
                                                            f"{time.strftime('%H:%M', time.localtime(self.deadline))}",
                                        stage=stage)

    async def _protection(self, approval: dict[str, Any], stage: str) -> Any:
        """A GPU that does not stop itself is rented only while the watchdog runs, or
        with the user's acknowledgement for this one rental, which a hard cap forbids."""
        from backend.app.gpu import registry
        from backend.app.ingestion.engine import Stop

        if approval["offer"]["stops_itself"]:
            return None
        dog = registry.watchdog(await self.rentals.installation(), self.g["check_seconds"])
        try:
            healthy = dog is not None and await dog.healthy()
        except Exception:
            healthy = False
        if healthy:
            return dog
        if approval["terms"].get("unprotected") and not self.g["hard_cap"]:
            await self.engine.control.event(self.run_id, "warning", "renting without the watchdog, as acknowledged: a "
                                                                    "power or network failure can leave it billing")
            return None
        await self.engine.control.all("UPDATE rentals SET state = 'expired', note = 'no watchdog' WHERE id = :i",
                                      i=approval["id"])
        raise Stop("awaiting user", "gpu", (
            f"A {approval['provider']} GPU does not stop by itself, and the watchdog that stops it when this computer "
            "cannot has not checked in recently. Deploy it with `uv run --with \"modal>=1.0\" python "
            "scripts/modal_watchdog.py deploy` (it copies your DeepInfra key "
            "from .env to Modal without showing it), then approve again."
            + ("" if self.g["hard_cap"] else " Or approve with --unprotected to rent without it: a power or network "
               "failure can then leave the GPU billing past its limit.")), stage=stage)

    async def beat(self) -> None:
        """Tell the watchdog this run still answers, at most once a minute."""
        if self.rental is None or self.watchdog is None or self.clock() - self._beaten < 60:
            return
        self._beaten = self.clock()
        await self.watchdog.beat(self.tag)

    def _use(self, endpoint: Endpoint, key: str | None) -> None:
        from backend.app.services.dedicated_model import render

        folder = self.engine.folder
        text = (folder / "models.yaml").read_text(encoding="utf-8")
        self.models_path = folder / "models.rented.yaml"
        atomic_write_text(self.models_path, render(text, backend=endpoint.backend, flash=endpoint.model))
        self.env = {"MODELS_CONFIG_PATH": str(self.models_path)}
        if endpoint.max_requests:  # the server's own most at once: the gate's ceiling (rate_gate.py)
            from backend.app.services.rate_gate import GPU_MAX_ENV

            self.env[GPU_MAX_ENV] = str(endpoint.max_requests)
        if endpoint.backend == "modal":
            self.env |= {"MODAL_LLM_BASE_URL": endpoint.base_url or "", "MODAL_LLM_API_KEY": key or ""}

    def due(self) -> bool:
        """Its deadline is near: the step must stop so it can be released in time."""
        return self.rental is not None and self.clock() >= self.deadline - self.g["stop_seconds"]

    # --- what the user approves ---

    async def offer_terms(self, *, hours: float | None = None, skip: str | None = None,
                          unprotected: bool = False) -> dict[str, Any]:
        """The terms of the first provider that has a GPU now, at its rate now."""
        remaining = self._remaining_seconds()
        tried = []
        for name in self.g["providers"]:
            if name == skip or name not in self.providers:
                continue
            offers = await self.providers[name].offers()
            if offers:
                unguarded = unprotected and not offers[0].stops_itself
                if unguarded and self.g["hard_cap"]:
                    raise GpuError("ingestion.gpu.hard_cap is set, so a GPU is not rented without the watchdog.")
                t = r.terms(offers[0], needed_seconds=remaining, approved_seconds=hours * 3600 if hours else None,
                            check_seconds=self.g["check_seconds"], stop_seconds=self.g["stop_seconds"],
                            idle_seconds=0 if unguarded else self.g["idle_seconds"])
                return t | ({"unprotected": True} if unguarded else {})
            tried.append(name)
        raise GpuError("No GPU can be rented now" + (f" ({', '.join(tried)}: none free)" if tried else "")
                       + ". Resume later.")

    def _remaining_seconds(self) -> float:
        stages = (self.plan or {}).get("stages", {})
        return sum(stages.get(name, MIN_STEP_SECONDS) for name in self.pending if self.needs(name)) or 600

    async def ask_text(self, stage: str, *, skip: str | None = None) -> str:
        try:
            t = await self.offer_terms(skip=skip)
        except GpuError as exc:
            return str(exc)
        return ("The next step needs a rented GPU:\n" + "\n".join(r.terms_lines(t)) +
                f"\nRent it with `ingest approve {self.run_id}` (--gpu-hours to change the longest time).")
