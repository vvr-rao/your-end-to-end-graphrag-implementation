"""GPU rentals with a fake provider and a clock that only moves when told to.

Needs ONTOLOGY_BUILD_TEST_DSN; makes a database of its own."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import pytest

from backend.app.gpu import rentals as r
from backend.app.gpu.providers import GpuError, NoCapacityError
from backend.tests.baseline.conftest import DSN
from backend.tests.baseline.fake_gpu import Clock, FakeGpu

pytestmark = pytest.mark.skipif(not urlparse(DSN).path.endswith("_test"),
                                reason="set ONTOLOGY_BUILD_TEST_DSN to a database named *_test")
RUN = "0123456789abcdef"


@pytest.fixture
async def control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from backend.app.core.config import _normalize_postgres_dsn, get_settings
    from backend.app.db.local_schema import quoted
    from backend.app.ingestion import databases
    from backend.app.ingestion.control import Control

    dsn = databases.with_name(_normalize_postgres_dsn(DSN), "yegi_gpu_test")
    async with databases.admin(dsn) as con:
        await con.execute(databases.text(f"DROP DATABASE IF EXISTS {quoted('yegi_gpu_test')} WITH (FORCE)"))
    monkeypatch.setenv("CONTROL_DATABASE_URL", dsn)
    get_settings.cache_clear()
    c = await Control.open()
    await c.create(RUN, graph="g", folder=tmp_path, config={}, state={}, stages=[], items=[],
                   plan={"mode": "guided", "max_cost_usd": 50.0})
    await c.set_limits(RUN, 50.0, {})
    yield c
    await c.close()


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def gpu(clock: Clock) -> FakeGpu:
    return FakeGpu(clock=clock)


def rentals(control, gpu: FakeGpu, clock: Clock) -> r.Rentals:
    return r.Rentals(control, {gpu.name: gpu}, clock=clock, sleep=clock.sleep, poll_seconds=30)


def an_hour(gpu: FakeGpu) -> dict:
    return r.terms(gpu.offer(), needed_seconds=3000, check_seconds=300, stop_seconds=120, idle_seconds=300)


async def money(control) -> tuple[float, float]:
    b = await control.one("SELECT spent, held FROM budgets WHERE run_id = :r", r=RUN)
    return round(b["spent"], 4), round(b["held"], 4)


def test_the_terms_say_what_it_can_cost() -> None:
    gpu = FakeGpu()
    t = an_hour(gpu)
    # 600 s to start + 3000 s of work, twice that, rounded up to 5 minutes; plus one check and the deletion
    assert (t["expected_seconds"], t["approved_seconds"], t["overrun_seconds"]) == (3600, 7200, 420)
    assert (t["expected_usd"], t["max_usd"]) == (7.2, 15.24)
    said = "\n".join(r.terms_lines(t))
    assert "$7.20 per hour" in said and "most it can cost: $15.24" in said and "the watchdog stops it" in said
    assert r.billed_usd(61, t["offer"]) == r.billed_usd(120, t["offer"]) == 0.24  # rounded up to the minute
    own = r.terms(FakeGpu(stops_itself=True).offer(), needed_seconds=60, check_seconds=300, stop_seconds=120,
                  idle_seconds=0)
    assert own["overrun_seconds"] == 120 and "stops itself" in "\n".join(r.terms_lines(own))


async def test_a_rental_from_approval_to_a_confirmed_stop(control, gpu, clock) -> None:
    rent = rentals(control, gpu, clock)
    t = r.terms(gpu.offer(), needed_seconds=600, check_seconds=300, stop_seconds=120, idle_seconds=300)
    rid = await rent.approve(RUN, t, by="the user")
    endpoint = await rent.start((await rent.approval(RUN, valid_seconds=600))["id"], api_key="k")
    assert endpoint.model == "deploy_id:d1" and gpu.keys == ["k"]
    row = await rent.get(rid)
    assert row["state"] == "running" and row["tag"] == f"yegi-{await rent.installation()}-{RUN}-{rid}"
    assert row["ends"] - row["created"] == t["approved_seconds"]
    assert await money(control) == (0, t["max_usd"])  # the most it can cost is held
    clock.now += 1000
    row = await rent.release(rid, "done")
    assert row["state"] == "stopped" and gpu.running() == []
    assert row["usd"] == r.billed_usd(600 + 1000, row["offer"])  # from creation to the confirmed stop
    assert await money(control) == (row["usd"], 0)
    assert await rent.approval(RUN, valid_seconds=600) is None  # used once


async def test_an_approval_is_used_once_and_expires(control, gpu, clock) -> None:
    rent = rentals(control, gpu, clock)
    rid = await rent.approve(RUN, an_hour(gpu), by="the user")
    clock.now += 601
    assert await rent.approval(RUN, valid_seconds=600) is None
    with pytest.raises(GpuError, match="already used or has expired"):
        await rent.start(rid)
    assert gpu.calls == [] and await money(control) == (0, 0)


async def test_no_capacity_creates_nothing(control, gpu, clock) -> None:
    gpu.no_capacity = True
    rent = rentals(control, gpu, clock)
    rid = await rent.approve(RUN, an_hour(gpu), by="the user")
    with pytest.raises(NoCapacityError):
        await rent.start(rid)
    assert (await rent.get(rid))["state"] == "failed" and await money(control) == (0, 0)


async def test_a_rental_that_does_not_fit_the_limit_is_not_created(control, gpu, clock) -> None:
    gpu.rate = 100.0
    rent = rentals(control, gpu, clock)
    rid = await rent.approve(RUN, an_hour(gpu), by="the user")
    with pytest.raises(GpuError, match="does not fit in the run's spending limit"):
        await rent.start(rid)
    assert gpu.calls == [] and (await rent.get(rid))["state"] == "failed"


async def test_an_unclear_create_is_found_by_its_tag(control, gpu, clock) -> None:
    gpu.unclear_after_create = True
    rent = rentals(control, gpu, clock)
    rid = await rent.approve(RUN, an_hour(gpu), by="the user")
    assert (await rent.start(rid)).model == "deploy_id:d1"
    assert (await rent.get(rid))["provider_id"] == "d1"
    gpu.lost_create, gpu.unclear_after_create = True, False
    await rent.release(rid, "done")
    rid = await rent.approve(RUN, an_hour(gpu), by="the user")
    with pytest.raises(GpuError, match="Nothing with its tag"):
        await rent.start(rid)
    assert (await rent.get(rid))["state"] == "failed" and gpu.running() == []


async def test_a_gpu_that_never_starts_is_released_and_paid(control, gpu, clock) -> None:
    gpu.never_ready = True
    rent = rentals(control, gpu, clock)
    rid = await rent.approve(RUN, an_hour(gpu), by="the user")
    with pytest.raises(GpuError, match="did not start in time"):
        await rent.start(rid)
    row = await rent.get(rid)
    assert row["state"] == "stopped" and gpu.running() == [] and row["usd"] > 0
    assert await money(control) == (row["usd"], 0)


async def test_a_failed_stop_leaves_it_marked_as_running(control, gpu, clock) -> None:
    rent = rentals(control, gpu, clock)
    rid = await rent.approve(RUN, an_hour(gpu), by="the user")
    await rent.start(rid)
    gpu.refuse_delete = 1
    with pytest.raises(GpuError, match=r"may still be running and billing.*deepinfra\.com/dash/deployments"):
        await rent.release(rid, "done")
    assert (await rent.get(rid))["state"] == "stopping" and gpu.running() == ["d1"]
    assert (await money(control))[1] > 0  # still held
    gpu.never_gone = True
    with pytest.raises(GpuError, match="does not confirm it is gone"):
        await rent.release(rid, "done", wait_seconds=300)
    assert (await rent.get(rid))["state"] == "stopping"
    gpu.never_gone = False
    assert (await rent.release(rid, "done"))["state"] == "stopped"


@pytest.mark.parametrize("crash", ["after the intent", "after the reservation", "after the create",
                                   "while starting", "while running", "while stopping"])
async def test_a_crash_at_each_step_ends_with_nothing_running(control, gpu, clock, crash) -> None:
    """The session dies at each step; the next one finds what was left and stops it.
    Nothing is reused, and the money held is settled or released."""
    rent = rentals(control, gpu, clock)
    rid = await rent.approve(RUN, an_hour(gpu), by="the user")
    real_reserve, real_create = r._RESERVE, gpu.create

    class Died(BaseException):
        pass

    async def die(*a, **k):
        raise Died

    if crash == "after the intent":
        orig = control.all

        async def all_(sql, **kw):
            if sql is r._RESERVE:
                raise Died
            return await orig(sql, **kw)
        control.all = all_
    elif crash == "after the reservation":
        gpu.create = die
    elif crash == "after the create":
        async def create(*a, **k):
            await real_create(*a, **k)
            raise Died
        gpu.create = create
    elif crash == "while starting":
        gpu.never_ready = True
        rent.sleep = die
    try:
        with pytest.raises(Died):
            if crash in ("while running", "while stopping"):
                await rent.start(rid)
                if crash == "while stopping":
                    gpu.never_gone = True
                    rent.sleep = die
                    await rent.release(rid, "done")
                raise Died
            await rent.start(rid)
    finally:
        control.__dict__.pop("all", None)
        gpu.create, gpu.never_ready, gpu.never_gone = real_create, False, False
    assert r._RESERVE is real_reserve
    clock.now += 120
    again = rentals(control, gpu, clock)
    left = await again.recover(RUN)
    assert [row["state"] for row in left] == ["stopped"] and gpu.running() == []
    row = await again.get(rid)
    created = crash not in ("after the intent", "after the reservation")
    assert (row["usd"] > 0) == created
    assert await money(control) == (row["usd"], 0)
    assert await again.recover(RUN) == []


# --- the watchdog rule ------------------------------------------------------------

class Dog:
    def __init__(self, healthy: bool) -> None:
        self.is_healthy, self.records, self.forgotten = healthy, {}, []

    async def healthy(self) -> bool:
        return self.is_healthy

    async def register(self, tag: str, deadline: float) -> None:
        self.records[tag] = deadline

    async def beat(self, tag: str) -> None:
        pass

    async def forget(self, tag: str) -> None:
        self.forgotten.append(tag)


def steps_for(control, gpu, clock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dog: Dog | None, **gpu_config):
    from types import SimpleNamespace

    from backend.app.ingestion.gpu_steps import GpuSteps
    from backend.app.services.dedicated_model import PLACEHOLDER

    (tmp_path / "models.yaml").write_text(f"tasks:\n  entity_extract: {{provider: deepinfra, model: '{PLACEHOLDER}'}}\n",
                                          encoding="utf-8")
    monkeypatch.setattr("backend.app.gpu.registry.watchdog", lambda installation, interval: dog)
    engine = SimpleNamespace(id=RUN, control=control, folder=tmp_path,
                             plan={"gpu": {"tasks": ["entity_extract"], "stages": {"extract-entities": 600}}})
    s = GpuSteps(engine, {"ingestion": {"gpu": {"providers": [gpu.name], **gpu_config}}}, {gpu.name: gpu},
                 clock=clock, sleep=clock.sleep)
    s.pending = ["extract-entities"]
    return s


async def test_deepinfra_is_rented_only_while_the_watchdog_runs(control, gpu, clock, tmp_path, monkeypatch) -> None:
    from backend.app.ingestion.engine import Stop

    dog = Dog(healthy=False)
    s = steps_for(control, gpu, clock, tmp_path, monkeypatch, dog)
    await s.rentals.approve(RUN, await s.offer_terms(), by="the user")
    with pytest.raises(Stop) as stop:
        await s.before("extract-entities", [])
    assert "watchdog" in stop.value.problem["message"] and "--unprotected" in stop.value.problem["message"]
    assert gpu.deployments == {} and (await control.one("SELECT state FROM rentals"))["state"] == "expired"

    dog.is_healthy = True  # recorded with the watchdog before it is created, forgotten after its release
    await s.rentals.approve(RUN, await s.offer_terms(), by="the user")
    await s.before("extract-entities", [])
    assert list(dog.records) == [s.tag] and gpu.running()
    await s.end("done")
    assert dog.forgotten == [s.tag] and gpu.running() == []


async def test_an_acknowledged_rental_runs_without_the_watchdog_unless_a_hard_cap_is_set(
        control, gpu, clock, tmp_path, monkeypatch) -> None:
    from backend.app.gpu.providers import GpuError
    from backend.app.gpu.rentals import terms_lines

    s = steps_for(control, gpu, clock, tmp_path, monkeypatch, None)
    t = await s.offer_terms(unprotected=True)
    assert t["unprotected"] and t["idle_seconds"] == 0  # released as soon as a review starts
    assert "WITHOUT the watchdog" in "\n".join(terms_lines(t))
    await s.rentals.approve(RUN, t, by="the user")
    await s.before("extract-entities", [])
    assert gpu.running()
    assert "without the watchdog" in (await control.one(
        "SELECT message FROM events WHERE kind = 'warning' ORDER BY id DESC LIMIT 1"))["message"]
    await s.end("done")

    capped = steps_for(control, gpu, clock, tmp_path, monkeypatch, None, hard_cap=True)
    with pytest.raises(GpuError, match="hard_cap"):
        await capped.offer_terms(unprotected=True)


async def test_a_gpu_that_stops_itself_needs_no_watchdog(control, clock, tmp_path, monkeypatch) -> None:
    modal = FakeGpu(name="modal", stops_itself=True, startup=0, clock=clock, base_url="http://127.0.0.1:9/v1")
    s = steps_for(control, modal, clock, tmp_path, monkeypatch, None)
    await s.rentals.approve(RUN, await s.offer_terms(), by="the user")
    await s.before("extract-entities", [])
    assert modal.running() and s.env["MODAL_LLM_BASE_URL"] == "http://127.0.0.1:9/v1"
    assert s.env["MODAL_LLM_API_KEY"] == modal.keys[0] and s.env["MODAL_LLM_API_KEY"] not in (
        tmp_path / "models.rented.yaml").read_text(encoding="utf-8")
    await s.end("done")


async def test_a_gpu_that_stops_itself_is_billed_at_most_to_its_deadline(control, clock) -> None:
    """Live test 2026-12-21: the run was killed; it was settled 20 min after the GPU had stopped itself."""
    modal = FakeGpu(name="modal", stops_itself=True, startup=0, increment=1, clock=clock, base_url="http://x/v1")
    rent = r.Rentals(control, {"modal": modal}, clock=clock, sleep=clock.sleep, poll_seconds=30)
    t = r.terms(modal.offer(), needed_seconds=60, approved_seconds=900, check_seconds=300, stop_seconds=300,
                idle_seconds=0)
    await rent.start(await rent.approve(RUN, t, by="the user"))
    clock.now += 3600  # it stopped itself long ago; the next session settles it
    for d in modal.deployments.values():
        d["state"] = "gone"
    assert rent.cost_so_far(await rent.get(1)) == pytest.approx(r.billed_usd(1200, modal.offer().as_dict()), abs=0.01)
    [done] = await rent.recover(RUN)
    assert done["usd"] == pytest.approx(r.billed_usd(900 + 300, modal.offer().as_dict()), abs=0.01)
    assert done["usd"] <= t["max_usd"]
