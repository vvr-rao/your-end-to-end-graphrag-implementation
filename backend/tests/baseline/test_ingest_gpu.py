"""Runs of `cli ingest` with a preset that needs a rented GPU, rented from a fake
provider. `entity_extract` is the dedicated task: it runs in the test run and in
the main run, with the test's review between them.

Needs ONTOLOGY_BUILD_TEST_DSN. CI runs these on Linux."""
from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from backend.app.services.dedicated_model import MODAL_SERVED_MODEL, PLACEHOLDER
from backend.tests.baseline.fake_gpu import FakeGpu
from backend.tests.baseline.test_ingest_run import Short, World, pytestmark  # noqa: F401  (the same databases)

NEEDS_USER = 3


class GpuWorld(World):
    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch, **gpu: object) -> None:
        super().__init__(tmp, monkeypatch)
        path = tmp / "models.yaml"
        models = yaml.safe_load(path.read_text(encoding="utf-8"))
        spec = models["tasks"]["entity_extract"]
        models["tasks"]["entity_extract"] = {"provider": "deepinfra", "model": PLACEHOLDER} | {
            k: v for k, v in spec.items() if k not in ("provider", "model")}
        path.write_text(yaml.safe_dump(models, sort_keys=False), encoding="utf-8")
        self.fake.rented[MODAL_SERVED_MODEL] = ["entity_extract"]
        self.gpu = FakeGpu(name="modal", startup=0, rate=0.72, stops_itself=True, base_url=self.fake.url, **gpu)
        monkeypatch.setattr("backend.app.gpu.registry.providers", lambda: {"modal": self.gpu})
        # The fake GPU stands in for DeepInfra: there is no DeepInfra key to check
        # (the check would ask api.deepinfra.com, which tests may not reach).
        monkeypatch.delitem(__import__("backend.app.services.key_check", fromlist=["PROVIDERS"]).PROVIDERS, "deepinfra")

    def configure(self, **ingestion: object) -> None:
        super().configure(**ingestion)
        path = self.tmp / "config.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        config["ingestion"]["gpu"] = {"providers": ["modal"], "review_idle_seconds": 1, "stop_seconds": 1,
                                      **getattr(self, "gpu_settings", {})}
        path.write_text(yaml.safe_dump(config), encoding="utf-8")

    def guided(self, *args: object) -> int:
        return self.start("--ontology-folder", self.merged, "--ontology-mode", "keep", "--no-cost-limit", *args,
                          ontology=False)

    def rentals(self) -> list[dict]:
        return self.control("SELECT state, note, usd FROM rentals ORDER BY id")

    merged = Short.merged

    def waiting_for(self) -> str:
        run = self.run()
        return f"{run['status']}: {(run['problem'] or {}).get('kind')}"


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[GpuWorld]:
    w = GpuWorld(tmp_path, monkeypatch)
    yield w
    w.close()


def test_a_gpu_is_rented_only_after_approval_and_released_after_the_last_step(world: GpuWorld) -> None:
    """CHOOSE FOR ME is not an approval of a GPU."""
    assert world.alone() == NEEDS_USER and world.waiting_for() == "awaiting user: gpu"
    assert "$0.72 per hour" in world.run()["problem"]["message"]
    assert not any(c.startswith("create") for c in world.gpu.calls)
    # CHOOSE FOR ME waits at the test review too: the GPU, the review, the GPU again.
    waited = []
    for _ in range(4):
        if (code := world.ingest("approve")) != NEEDS_USER:
            break
        waited.append(world.waiting_for())
    assert code == 0, world.run()["problem"]
    assert waited == ["awaiting user: review", "awaiting user: gpu"]
    assert world.run()["status"].startswith("completed")
    rented = world.rentals()
    assert {r["state"] for r in rented} == {"stopped"} and world.gpu.running() == []
    assert rented[-1]["note"] == "no step left needs it" and all(r["usd"] > 0 for r in rented)
    assert any(t == "entity_extract" for t, _ in world.fake.requests) and not world.fake.unexpected
    assert (Path(world.run()["folder"]) / "models.rented.yaml").exists()
    assert world.gpu.keys and world.gpu.keys[0] and world.gpu.keys[0] not in (
        Path(world.run()["folder"]) / "models.rented.yaml").read_text(encoding="utf-8")  # the key is never written


def test_a_review_waits_a_short_time_with_the_gpu_then_releases_it(world: GpuWorld) -> None:
    assert world.guided() == NEEDS_USER and world.waiting_for() == "awaiting user: gpu"
    assert world.ingest("approve") == NEEDS_USER
    assert world.waiting_for() == "awaiting user: review" and world.run()["problem"]["stage"] == "review-test"
    assert [r["note"] for r in world.rentals()] == ["nobody approved the review in time"] and world.gpu.running() == []
    assert world.ingest("approve") == NEEDS_USER and world.waiting_for() == "awaiting user: gpu"  # a new approval
    assert world.ingest("approve") == 0 and world.run()["status"].startswith("completed")
    assert [r["state"] for r in world.rentals()] == ["stopped", "stopped"] and world.gpu.running() == []


def test_an_approval_during_the_wait_keeps_the_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = GpuWorld.__new__(GpuWorld)
    w.gpu_settings = {"review_idle_seconds": 120}
    GpuWorld.__init__(w, tmp_path, monkeypatch)
    try:
        assert w.guided() == NEEDS_USER
        approved = []

        def approve_when_waiting() -> None:
            for _ in range(600):
                problem = w.control("SELECT problem FROM runs")[0]["problem"] or {}
                if "gpu_wait_until" in problem:
                    approved.append(w.ingest("approve"))
                    return
                time.sleep(0.2)

        helper = threading.Thread(target=approve_when_waiting)
        helper.start()
        assert w.ingest("approve") == 0, w.run()["problem"]
        helper.join()
        assert approved == [0] and [r["state"] for r in w.rentals()] == ["stopped"] and w.gpu.running() == []
    finally:
        w.close()


def test_the_deadline_releases_the_gpu_and_a_new_one_needs_approval(world: GpuWorld) -> None:
    world.configure()
    config = yaml.safe_load((world.tmp / "config.yaml").read_text(encoding="utf-8"))
    config["ingestion"]["gpu"]["stop_seconds"] = 900  # 15 min before a 15 min rental ends: at once
    (world.tmp / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    assert world.alone() == NEEDS_USER
    assert world.ingest("approve", "--gpu-hours", 0.25) == NEEDS_USER
    assert world.waiting_for() == "paused: gpu" and world.gpu.running() == []
    assert [r["state"] for r in world.rentals()] == ["stopped"]
    assert world.ingest("resume") == NEEDS_USER and world.waiting_for() == "awaiting user: gpu"


def test_a_gpu_left_running_is_stopped_by_the_next_session_or_by_cancel(world: GpuWorld) -> None:
    import asyncio

    from backend.app.gpu.rentals import Rentals, terms
    from backend.app.ingestion.control import Control

    assert world.alone() == NEEDS_USER
    run = world.run()["id"]

    async def left_running() -> None:  # a session that died with its GPU running
        c = await Control.open()
        try:
            rent = Rentals(c, {"modal": world.gpu})
            t = terms(world.gpu.offer(), needed_seconds=60, check_seconds=300, stop_seconds=60, idle_seconds=0)
            await rent.start(await rent.approve(run, t, by="the user"))
        finally:
            await c.close()

    world.fresh()
    asyncio.run(left_running())
    assert world.gpu.running() and world.ingest("resume") == NEEDS_USER  # stopped first, then a new approval
    assert world.gpu.running() == [] and [r["note"] for r in world.rentals()] == ["left by a session that ended"]
    world.fresh()
    asyncio.run(left_running())
    assert world.ingest("cancel") == 0 and world.gpu.running() == []
    assert world.run()["status"] == "cancelled"
