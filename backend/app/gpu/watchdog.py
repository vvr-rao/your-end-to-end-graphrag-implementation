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

# The Modal Dict: {installation: {"rentals": {tag: record}, "log": [...]}, SEEN: time of the last check}.
STORE = "yegi-watchdog"
SEEN = "__seen__"  # set by every check, so a new installation can see the watchdog runs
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

    async def _change(self, change: Any) -> Any:
        import asyncio

        def run() -> Any:
            store = self._store()
            mine = store.get(self.installation) or {"rentals": {}, "log": []}
            out = change(mine)
            store[self.installation] = mine
            return out

        return await asyncio.to_thread(run)

    async def healthy(self) -> bool:
        """It has checked within two intervals."""
        import asyncio

        seen = await asyncio.to_thread(lambda: self._store().get(SEEN))
        return bool(seen) and time.time() - float(seen) < 2 * self.interval

    async def register(self, tag: str, deadline: float) -> None:
        await self._change(lambda mine: mine["rentals"].__setitem__(tag, {"deadline": deadline, "at": time.time(),
                                                                          "beat": time.time()}))

    async def beat(self, tag: str) -> None:
        def change(mine: dict[str, Any]) -> None:
            if tag in mine["rentals"]:
                mine["rentals"][tag]["beat"] = time.time()
        await self._change(change)

    async def forget(self, tag: str) -> None:
        await self._change(lambda mine: mine["rentals"].pop(tag, None))
