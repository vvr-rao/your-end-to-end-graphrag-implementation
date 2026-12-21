"""The real GPU providers' adapters against invented provider replies, the
watchdog's decision, and the Modal server's own deadline. No network."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

from backend.app.gpu.deepinfra import DeepInfraGpu
from backend.app.gpu.providers import GpuError, NoCapacityError, RefusedError
from backend.app.gpu.watchdog import to_stop

ROOT = Path(__file__).resolve().parents[3]
MINE = "yegi-0123abcd-"


class FakeDeepInfra:
    def __init__(self) -> None:
        self.deployments: list[dict[str, Any]] = []
        self.created: list[dict[str, Any]] = []
        self.answer: tuple[int, str] | None = None

    def __call__(self, req: httpx.Request) -> httpx.Response:
        assert req.headers["Authorization"] == "Bearer k"
        if self.answer:
            return httpx.Response(self.answer[0], text=self.answer[1])
        path = req.url.path
        if path == "/deploy/llm/gpu_availability":
            assert req.url.params["base_model"] == "Qwen/Qwen3.8-27B"
            return httpx.Response(200, json={"gpus": [
                {"gpu_config": "2xB200-180GB", "available": False, "usd_per_hour": 9.0},
                {"gpu_config": "2xH200-141GB", "available": True, "usd_per_hour": 6.98},
                {"gpu_config": "2xH100-80GB", "available": True, "usd_per_hour": 4.0}]})
        if path == "/deploy/llm" and req.method == "POST":
            body = json.loads(req.content)
            self.created.append(body)
            self.deployments.append({"deploy_id": "d1", "model_name": "user/" + body["model_name"], "status": "deploying"})
            return httpx.Response(200, json={"deploy_id": "d1"})
        if path == "/deploy/list":
            return httpx.Response(200, json=self.deployments)
        if req.method == "DELETE":
            did = path.rsplit("/", 1)[1]
            if not any(d["deploy_id"] == did for d in self.deployments):
                return httpx.Response(404, text="not found")
            for d in self.deployments:
                if d["deploy_id"] == did:
                    d["status"] = "deleted"
            return httpx.Response(200, json={})
        return httpx.Response(500, text="unexpected " + path)


def _provider(fake: FakeDeepInfra) -> DeepInfraGpu:
    return DeepInfraGpu("k", transport=httpx.MockTransport(fake))


def test_deepinfra_offers_only_what_is_free_in_preference_order() -> None:
    offers = asyncio.run(_provider(FakeDeepInfra()).offers())
    assert [(o.gpu, o.count, o.usd_per_hour) for o in offers] == [("H200-141GB", 2, 6.98), ("H100-80GB", 2, 4.0)]
    assert offers[0].label == "2x H200" and not offers[0].stops_itself and offers[0].increment_seconds == 60


def test_deepinfra_names_the_deployment_by_its_tag_and_finds_it_by_it() -> None:
    fake = FakeDeepInfra()
    gpu = _provider(fake)

    async def go() -> None:
        offer = (await gpu.offers())[0]
        tag = MINE + "run1-1"
        assert await gpu.create(tag, offer, deadline=0, api_key=None) == "d1"
        assert fake.created[0]["model_name"] == tag and fake.created[0]["base_model"] == "Qwen/Qwen3.8-27B"
        assert fake.created[0]["settings"] == {"min_instances": 1, "max_instances": 1}
        assert [f.id for f in await gpu.find(tag)] == ["d1"] and await gpu.find(MINE + "run1-2") == []
        assert await gpu.endpoint("d1") is None  # still loading
        fake.deployments[0]["status"] = "running"
        assert (await gpu.endpoint("d1")).model == "deploy_id:d1"
        await gpu.delete("d1")
        assert (await gpu.status("d1")).state == "gone" and await gpu.ours(MINE) == []
        await gpu.delete("d9")  # gone already: not an error
    asyncio.run(go())


@pytest.mark.parametrize(("status", "text", "error"), [
    (409, "GPU currently unavailable", NoCapacityError), (503, "New custom LLM deployments are temporarily disabled", RefusedError),
    (422, "deploying custom weights is temporarily disabled", RefusedError), (409, "missing display name", RefusedError),
    (500, "oops", GpuError)])
def test_deepinfra_refusals_are_told_apart(status: int, text: str, error: type) -> None:
    fake = FakeDeepInfra()
    fake.answer = (status, text)
    with pytest.raises(error):
        asyncio.run(_provider(fake).offers())


def test_the_watchdog_stops_only_this_installations_deployments() -> None:
    now = 10_000.0
    rows = [
        {"deploy_id": "a", "model_name": "u/" + MINE + "r-1", "status": "running"},   # past its deadline
        {"deploy_id": "b", "model_name": "u/" + MINE + "r-2", "status": "running"},   # fine
        {"deploy_id": "c", "model_name": "u/" + MINE + "r-3", "status": "deploying"},  # heartbeat stale: host lost
        {"deploy_id": "d", "model_name": "u/" + MINE + "r-4", "status": "running"},   # never recorded
        {"deploy_id": "e", "model_name": "u/yegi-99999999-r-1", "status": "running"},  # another installation
        {"deploy_id": "f", "model_name": "u/my-own-model", "status": "running"},     # not ours at all
        {"deploy_id": "g", "model_name": "u/" + MINE + "r-5", "status": "deleted"},   # gone already
    ]
    rentals = {MINE + "r-1": {"deadline": now - 1, "beat": now},
               MINE + "r-2": {"deadline": now + 3600, "beat": now - 60},
               MINE + "r-3": {"deadline": now + 3600, "beat": now - 1801}}
    assert to_stop(rows, rentals, prefix=MINE, now=now) == [
        ("a", "past its deadline"), ("c", "its run stopped answering"), ("d", "not recorded by any run")]


# --- the Modal server ----------------------------------------------------------

class _Clock:
    def __init__(self, start: float) -> None:
        self.now = start

    def time(self) -> float:
        self.now += 30  # every look at the clock moves it on
        return self.now

    def sleep(self, _: float) -> None:
        pass

    def strftime(self, fmt: str) -> str:
        return "00:00:00"


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Any:
    """scripts/modal_vllm_app.py with a stand-in for the modal package."""
    store: dict[str, Any] = {}
    fake = types.ModuleType("modal")

    class App:
        def __init__(self, *_: Any, **__: Any) -> None:
            pass

        def function(self, **_: Any) -> Any:
            return lambda f: f

    class Tunnel:
        url = "https://t"

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *_: Any) -> None:
            pass

    class Image:
        def __getattr__(self, _: str) -> Any:
            return lambda *a, **k: self

    image = Image()
    fake.App = App
    fake.Image = types.SimpleNamespace(from_registry=lambda *a, **k: image, debian_slim=lambda *a, **k: image)
    fake.Volume = types.SimpleNamespace(from_name=lambda *a, **k: types.SimpleNamespace(commit=lambda: None))
    fake.Dict = types.SimpleNamespace(from_name=lambda *a, **k: store)
    fake.current_function_call_id = lambda: "fc-1"
    fake.forward = lambda port: Tunnel()
    monkeypatch.setitem(sys.modules, "modal", fake)
    spec = importlib.util.spec_from_file_location("yegi_modal_vllm_app", ROOT / "scripts" / "modal_vllm_app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.store = store
    return module


ARGS = {"api_key": "k", "repo": "r", "served_model": "m", "tensor_parallel": 2, "max_model_len": 1, "max_num_seqs": 1}


def test_the_server_exits_when_started_again_after_its_deadline(server: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    started = []
    monkeypatch.setattr(server.subprocess, "Popen", lambda *a, **k: started.append(a))
    monkeypatch.setattr(server, "time", _Clock(1000.0))
    assert server.serve(run_id="t", deadline=1050.0, **ARGS) == 0  # within a minute of it counts as after
    assert started == [] and server.store["t"]["state"] == "exited"


def test_the_server_stops_itself_at_its_deadline(server: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    class Proc:
        def __init__(self, *_: Any, **__: Any) -> None:
            self.done = threading.Event()

        def poll(self) -> int | None:
            return 0 if self.done.is_set() else None

        def terminate(self) -> None:
            self.done.set()

        def wait(self) -> int:
            assert self.done.wait(10), "the server was not stopped"
            return -15

    monkeypatch.setattr(server.subprocess, "Popen", Proc)
    monkeypatch.setattr(server, "time", _Clock(1000.0))
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("not up")))
    assert server.serve(run_id="t", deadline=2000.0, **ARGS) == -15
    assert server.store["t"]["state"] == "exited" and server.store["t"]["call"] == "fc-1"


# --- deploying the watchdog: the key goes from .env to Modal unseen -------------

KEY = "di-test-key-0123456789"


@pytest.fixture
def watchdog_script(monkeypatch: pytest.MonkeyPatch) -> Any:
    calls: dict[str, Any] = {"secrets": [], "runs": []}
    for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):  # the script sets them; put them back after
        monkeypatch.setenv(name, "before")
        monkeypatch.delenv(name)
    fake = types.ModuleType("modal")

    class Objects:
        fail = False

        def delete(self, name: str, *, allow_missing: bool = False) -> None:
            calls["secrets"].append(("delete", name))

        def create(self, name: str, env: dict[str, str], **_: Any) -> None:
            if Objects.fail:
                raise RuntimeError(f"bad request: {env}")  # a message that quotes what was sent
            calls["secrets"].append(("create", name, env))

    class Image:
        def __getattr__(self, _: str) -> Any:
            return lambda *a, **k: self

    fake.Image = types.SimpleNamespace(debian_slim=lambda *a, **k: Image())
    fake.App = lambda *a, **k: types.SimpleNamespace(function=lambda **_: (lambda f: f))
    fake.Secret = types.SimpleNamespace(objects=Objects(), from_name=lambda n: n)
    fake.Period = lambda **k: k
    store: dict[str, Any] = {}
    fake.Dict = types.SimpleNamespace(from_name=lambda *a, **k: store)
    monkeypatch.setitem(sys.modules, "modal", fake)
    spec = importlib.util.spec_from_file_location("yegi_modal_watchdog", ROOT / "scripts" / "modal_watchdog.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    settings = types.SimpleNamespace(modal_token_id="t", modal_token_secret="s", deepinfra_api_key=KEY,
                                     deepinfra_watchdog_api_key=None)
    monkeypatch.setattr("backend.app.core.config.get_settings", lambda: settings)
    monkeypatch.setattr("subprocess.run", lambda cmd, **kw: calls["runs"].append((cmd, kw)) or
                        types.SimpleNamespace(returncode=0))
    module.calls, module.settings, module.Objects, module.store = calls, settings, Objects, store
    return module


def _nowhere(module: Any, out: str) -> None:
    assert KEY not in out
    for cmd, kw in module.calls["runs"]:
        assert KEY not in " ".join(cmd) and KEY not in (kw.get("env") or {}).values()


def test_deploy_copies_the_key_to_modal_without_showing_it(watchdog_script: Any, capsys: pytest.CaptureFixture) -> None:
    assert watchdog_script.main(["deploy"]) == 0
    out = capsys.readouterr()
    _nowhere(watchdog_script, out.out + out.err)
    assert watchdog_script.calls["secrets"] == [("delete", "yegi-deepinfra"),
                                                ("create", "yegi-deepinfra", {"DEEPINFRA_API_KEY": KEY})]
    assert "not shown" in out.out and len(watchdog_script.calls["runs"]) == 1


def test_a_watchdog_key_of_its_own_is_copied_instead(watchdog_script: Any, capsys: pytest.CaptureFixture) -> None:
    watchdog_script.settings.deepinfra_watchdog_api_key = "di-watchdog-only"
    assert watchdog_script.main(["deploy"]) == 0
    assert watchdog_script.calls["secrets"][-1][2] == {"DEEPINFRA_API_KEY": "di-watchdog-only"}
    assert "di-watchdog-only" not in capsys.readouterr().out


def test_a_failed_copy_blanks_the_key_and_deploys_nothing(watchdog_script: Any, capsys: pytest.CaptureFixture) -> None:
    watchdog_script.Objects.fail = True
    assert watchdog_script.main(["deploy"]) == 1
    out = capsys.readouterr()
    _nowhere(watchdog_script, out.out + out.err)
    assert "[key]" in out.out and watchdog_script.calls["runs"] == []


def test_keep_secret_and_a_missing_key(watchdog_script: Any, capsys: pytest.CaptureFixture) -> None:
    assert watchdog_script.main(["deploy", "--keep-secret"]) == 0 and watchdog_script.calls["secrets"] == []
    watchdog_script.settings.deepinfra_api_key = None
    assert watchdog_script.main(["deploy"]) == 2 and len(watchdog_script.calls["runs"]) == 1


def test_the_scheduled_check_reports_itself_and_deletes_only_what_it_should(
        watchdog_script: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Modal function as deployed, with the store and DeepInfra stood in."""
    import time

    from backend.app.gpu import watchdog as w

    monkeypatch.setitem(sys.modules, "yegi_watchdog", w)  # what the Modal image holds
    deployments = [
        {"deploy_id": "old", "model_name": "u/" + MINE + "r-1", "status": "running"},
        {"deploy_id": "fine", "model_name": "u/" + MINE + "r-2", "status": "running"},
        {"deploy_id": "theirs", "model_name": "u/yegi-99999999-r-1", "status": "running"},
        {"deploy_id": "own", "model_name": "u/my-model", "status": "running"}]
    deleted = []

    def deepinfra(method: str, path: str) -> Any:
        if method == "DELETE":
            deleted.append(path.rsplit("/", 1)[1])
            next(d for d in deployments if d["deploy_id"] == deleted[-1])["status"] = "deleted"
            return {}
        return {"deployments": [dict(d) for d in deployments]}  # the other shape of the reply

    monkeypatch.setattr(watchdog_script, "_deepinfra", deepinfra)
    watchdog_script.check()  # a new account: nothing recorded yet, and the check still says it ran
    assert deleted == [] and time.time() - watchdog_script.store[w.SEEN] < 5

    store = watchdog_script.store
    store[w.installation_key("0123abcd")] = {"at": time.time()}
    store[w.rental_key("0123abcd", MINE + "r-1")] = {"deadline": time.time() - 1, "beat": time.time()}
    store[w.rental_key("0123abcd", MINE + "r-2")] = {"deadline": time.time() + 3600, "beat": time.time()}
    watchdog_script.check()
    assert deleted == ["old"] and store[w.log_key("0123abcd")][-1]["why"] == "past its deadline"

    dog = w.Watchdog("0123abcd", "t", "s")
    monkeypatch.setattr(dog, "_store", lambda: store)
    assert asyncio.run(dog.healthy())
    store[w.SEEN] = time.time() - 3600
    assert not asyncio.run(dog.healthy())


class Account:
    """DeepInfra's deployments, and a run that records a rental and then creates it."""

    def __init__(self, store: dict[str, Any]) -> None:
        from backend.app.gpu import watchdog as w

        self.dog = w.Watchdog("0123abcd", "t", "s")
        self.dog._store = lambda: store  # type: ignore[method-assign]
        self.deployments: list[dict[str, Any]] = []
        self.deleted: list[str] = []
        self.during_list: Any = None
        self.during_delete: Any = None

    def rent(self, n: int, *, deadline_in: float = 3600) -> None:
        import time

        tag = MINE + f"r-{n}"
        asyncio.run(self.dog.register(tag, time.time() + deadline_in))
        self.deployments.append({"deploy_id": f"d{n}", "model_name": "u/" + tag, "status": "deploying"})

    def list(self) -> list[dict[str, Any]]:
        rows = [dict(d) for d in self.deployments]  # what DeepInfra answered at this moment
        if self.during_list:
            self.during_list(), setattr(self, "during_list", None)
        return rows

    def delete(self, deploy_id: str) -> None:
        self.deleted.append(deploy_id)
        self.deployments = [d for d in self.deployments if d["deploy_id"] != deploy_id]
        if self.during_delete:
            self.during_delete(), setattr(self, "during_delete", None)


def test_a_rental_recorded_during_a_check_survives_it_and_the_next() -> None:
    from backend.app.gpu import watchdog as w

    class Store(dict):
        during_read: Any = None

        def items(self) -> Any:
            snapshot = list(super().items())
            if self.during_read:
                self.during_read(), setattr(self, "during_read", None)
            return snapshot

    store = Store()
    account = Account(store)
    account.rent(1, deadline_in=-1)  # one to delete, so the check writes its log
    account.during_list = lambda: account.rent(2)    # recorded and created while the check lists
    store.during_read = lambda: account.rent(3)      # while it reads the records
    account.during_delete = lambda: account.rent(4)  # and while it deletes
    assert w.check(store, account.list, account.delete, sleep=lambda _: None) == {"0123abcd": ["d1"]}
    assert all(w.rental_key("0123abcd", MINE + f"r-{n}") in store for n in (2, 3, 4))
    assert w.check(store, account.list, account.delete, sleep=lambda _: None) == {"0123abcd": []}
    assert account.deleted == ["d1"] and {d["deploy_id"] for d in account.deployments} == {"d2", "d3", "d4"}


def test_a_check_never_writes_a_runs_keys_and_a_run_never_writes_the_checks() -> None:
    from backend.app.gpu import watchdog as w

    class Watched(dict):
        def __init__(self) -> None:
            super().__init__()
            self.writer = ""
            self.writes: list[tuple[str, str]] = []

        def __setitem__(self, key: str, value: Any) -> None:
            self.writes.append((self.writer, key))
            super().__setitem__(key, value)

    store = Watched()
    account = Account(store)
    store.writer = "run"
    account.rent(1, deadline_in=-1)
    account.rent(2)
    asyncio.run(account.dog.beat(MINE + "r-2"))
    store.writer = "check"
    w.check(store, account.list, account.delete, sleep=lambda _: None)
    store.writer = "run"
    asyncio.run(account.dog.forget(MINE + "r-1"))
    check_keys = {w.SEEN, w.log_key("0123abcd")}
    assert all((k in check_keys) == (who == "check") for who, k in store.writes)


def test_a_deletion_not_confirmed_is_logged() -> None:
    from backend.app.gpu import watchdog as w

    store: dict[str, Any] = {}
    account = Account(store)
    account.rent(1, deadline_in=-1)
    stuck = dict(account.deployments[0])
    w.check(store, lambda: [stuck], account.delete, sleep=lambda _: None, confirm_tries=2)
    assert store[w.log_key("0123abcd")][-1]["error"] == "not confirmed gone: d1"


def test_the_server_kills_vllm_that_ignores_the_stop(server: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Live test 2026-12-21: vLLM still loading did not exit on SIGTERM."""
    import threading

    class Stubborn:
        def __init__(self, *_: Any, **__: Any) -> None:
            self.done, self.signals = threading.Event(), []

        def poll(self) -> int | None:
            return -9 if self.done.is_set() else None

        def terminate(self) -> None:
            self.signals.append("TERM")  # ignored

        def kill(self) -> None:
            self.signals.append("KILL")
            self.done.set()

        def wait(self) -> int:
            assert self.done.wait(10), "vLLM was not killed"
            return -9

    made = []
    monkeypatch.setattr(server.subprocess, "Popen", lambda *a, **k: made.append(Stubborn()) or made[-1])
    monkeypatch.setattr(server, "time", _Clock(1000.0))
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("not up")))
    assert server.serve(run_id="t", deadline=2000.0, **ARGS) == -9
    assert made[0].signals == ["TERM", "KILL"]


def test_a_modal_call_that_ended_in_any_way_holds_no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.gpu.modal import ModalGpu

    class FunctionTimeoutError(Exception):
        pass

    outcomes = {"running": TimeoutError(), "timed-out": FunctionTimeoutError("hit its timeout of 1008s"),
                "failed": RuntimeError("oops"), "returned": None}
    cancelled = []

    class Call:
        def __init__(self, cid: str) -> None:
            self.cid = cid

        def get(self, timeout: float) -> Any:
            if outcomes[self.cid] is not None:
                raise outcomes[self.cid]
            return 0

        def cancel(self, **_: Any) -> None:
            cancelled.append(self.cid)

    fake = types.SimpleNamespace(FunctionCall=types.SimpleNamespace(from_id=Call))
    gpu = ModalGpu("t", "s")
    monkeypatch.setattr(gpu, "_modal", lambda: fake)
    states = {cid: asyncio.run(gpu.status(cid)).state for cid in outcomes}
    assert states == {"running": "running", "timed-out": "gone", "failed": "gone", "returned": "gone"}
    for cid in outcomes:
        asyncio.run(gpu.delete(cid))
    assert cancelled == ["running"]  # nothing to cancel on a call that ended
