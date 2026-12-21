"""The watchdog: stops DeepInfra deployments that a run can no longer stop itself.

It runs every few minutes as a CPU-only Modal function (scripts/modal_watchdog.py),
so it works when this computer is off. A run records each rental with it before
the deployment is created: its tag, its deadline, and a heartbeat while it runs.
The watchdog deletes a deployment of this installation when

* its deadline has passed,
* its heartbeat is older than `stale_seconds` (the run's computer stopped), or
* it carries this installation's mark but was never recorded,

and checks it is gone. It never touches a deployment without this installation's
mark. This file uses only the standard library: Modal runs it as it is.
"""
from __future__ import annotations

import time
from typing import Any

# The Modal Dict. Every key has ONE writer, so nobody overwrites another's change:
#   "<installation>/installation"  the run   (written once: this installation exists)
#   "<installation>/rental/<tag>"  the run   ({"deadline", "at", "beat"}; removed after the release)
#   "<installation>/log"           the watchdog (what it deleted, last 50)
#   SEEN                           the watchdog (time of its last finished check)
STORE = "yegi-watchdog"
SEEN = "__seen__"
STALE_SECONDS = 1800


def to_stop(deployments: list[dict[str, Any]], rentals: dict[str, dict[str, Any]], *, prefix: str, now: float,
            stale_seconds: float = STALE_SECONDS) -> list[tuple[str, str]]:
    """(deploy id, why) for each deployment to delete. `deployments`: rows of
    DeepInfra's /deploy/list; their model name is the tag."""
    out = []
    for d in deployments:
        tag = str(d.get("model_name") or "").rsplit("/", 1)[-1]
        if not tag.startswith(prefix) or str(d.get("status")) in ("deleted", "deleting"):
            continue
        record = rentals.get(tag)
        if record is None:
            why = "not recorded by any run"
        elif now >= float(record["deadline"]):
            why = "past its deadline"
        elif now - float(record.get("beat") or record.get("at") or 0) > stale_seconds:
            why = "its run stopped answering"
        else:
            continue
        out.append((str(d["deploy_id"]), why))
    return out


def installation_key(installation: str) -> str:
    return f"{installation}/installation"


def rental_key(installation: str, tag: str) -> str:
    return f"{installation}/rental/{tag}"


def log_key(installation: str) -> str:
    return f"{installation}/log"


def deployments_of(reply: Any) -> list[dict[str, Any]]:
    """/deploy/list answers a list, or {"deployments": [...]}."""
    rows = reply if isinstance(reply, list) else (reply or {}).get("deployments", [])
    return [r for r in rows if isinstance(r, dict)]


def recorded(items: Any) -> dict[str, dict[str, dict[str, Any]]]:
    """{installation: {tag: record}} from the store's (key, value) pairs."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for key, value in items:
        installation, _, rest = str(key).partition("/")
        if rest == "installation":
            out.setdefault(installation, {})
        elif rest.startswith("rental/"):
            out.setdefault(installation, {})[rest.removeprefix("rental/")] = value
    return out


def check(store: Any, list_deployments: Any, delete: Any, *, now: Any = time.time, sleep: Any = time.sleep,
          confirm_tries: int = 20) -> dict[str, list[str]]:
    """One check: what the scheduled Modal function runs. Returns {installation: deleted ids}.

    The deployments are listed BEFORE the records are read. A run records a rental
    before it creates the deployment, so every deployment in the list already has its
    record when the records are read; one recorded during the check is never mistaken
    for an unknown deployment. The check writes only its own keys."""
    rows = deployments_of(list_deployments())
    out: dict[str, list[str]] = {}
    for installation, rentals in recorded(list(store.items())).items():
        log = list(store.get(log_key(installation)) or [])
        stopped = []
        for deploy_id, why in to_stop(rows, rentals, prefix=f"yegi-{installation}-", now=now()):
            try:
                delete(deploy_id)
                stopped.append(deploy_id)
                log.append({"at": now(), "deploy_id": deploy_id, "why": why})
            except Exception as exc:
                log.append({"at": now(), "deploy_id": deploy_id, "error": str(exc)[:200]})
        for _ in range(confirm_tries if stopped else 0):  # confirm they are gone
            left = [r for r in deployments_of(list_deployments())
                    if str(r.get("deploy_id")) in stopped and r.get("status") != "deleted"]
            if not left:
                break
            sleep(15)
        else:
            if stopped:
                log.append({"at": now(), "error": "not confirmed gone: " + ", ".join(stopped)})
        if log:
            store[log_key(installation)] = log[-50:]
        out[installation] = stopped
    store[SEEN] = now()  # last: only a check that got this far counts
    return out


class Watchdog:
    """What a run tells the watchdog, through the Modal Dict. Needs the `modal` package
    and the Modal token; every call is short and runs in a thread."""

    def __init__(self, installation: str, token_id: str, token_secret: str, *, interval_seconds: int = 300) -> None:
        self.installation = installation
        self._env = {"MODAL_TOKEN_ID": token_id, "MODAL_TOKEN_SECRET": token_secret}
        self.interval = interval_seconds

    def _store(self) -> Any:
        import os

        os.environ.update(self._env)
        import modal

        return modal.Dict.from_name(STORE, create_if_missing=True)

    async def _do(self, change: Any) -> Any:
        import asyncio

        return await asyncio.to_thread(lambda: change(self._store()))

    async def healthy(self) -> bool:
        """It has checked within two intervals."""
        import asyncio

        seen = await asyncio.to_thread(lambda: self._store().get(SEEN))
        return bool(seen) and time.time() - float(seen) < 2 * self.interval

    async def register(self, tag: str, deadline: float) -> None:
        def change(store: Any) -> None:
            store[installation_key(self.installation)] = {"at": time.time()}
            store[rental_key(self.installation, tag)] = {"deadline": deadline, "at": time.time(), "beat": time.time()}
        await self._do(change)

    async def beat(self, tag: str) -> None:
        def change(store: Any) -> None:  # this run is the key's only writer
            record = store.get(rental_key(self.installation, tag))
            if record is not None:
                store[rental_key(self.installation, tag)] = {**record, "beat": time.time()}
        await self._do(change)

    async def forget(self, tag: str) -> None:
        await self._do(lambda store: store.pop(rental_key(self.installation, tag), None))
