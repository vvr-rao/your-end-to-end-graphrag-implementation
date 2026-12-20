"""A GPU provider without GPUs, and a clock that only moves when told to.

`FakeGpu` keeps its "deployments" in memory, bills nothing and can be told to
fail at each step: no capacity, an unclear answer after creating, a slow start,
a stop that is refused or never confirmed."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from backend.app.gpu.providers import Endpoint, Found, GpuError, NoCapacityError, Offer


class Clock:
    def __init__(self, start: float = 1_800_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class FakeGpu:
    name: str = "deepinfra"
    rate: float = 7.2  # $0.002 a second
    increment: int = 60
    startup: int = 600
    stops_itself: bool = False
    clock: Clock | None = None
    base_url: str | None = None
    # What goes wrong
    no_capacity: bool = False
    unclear_after_create: bool = False  # created, but the answer is lost
    lost_create: bool = False  # the answer is lost and nothing was created
    never_ready: bool = False
    refuse_delete: int = 0  # how many deletions fail
    never_gone: bool = False
    # What it holds: id -> {tag, state, ready_at}
    deployments: dict[str, dict] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)
    keys: list[str | None] = field(default_factory=list)

    def offer(self) -> Offer:
        return Offer(self.name, "H200", 2, self.rate, self.increment, self.startup, self.stops_itself, "2x H200")

    async def offers(self) -> list[Offer]:
        self.calls.append("offers")
        return [] if self.no_capacity else [self.offer()]

    async def create(self, tag: str, offer: Offer, *, deadline: float, api_key: str | None) -> str:
        self.calls.append(f"create {tag}")
        self.keys.append(api_key)
        if self.no_capacity:
            raise NoCapacityError("no 2x H200 free")
        if self.lost_create:
            raise TimeoutError("no answer")
        pid = f"d{len(self.deployments) + 1}"
        now = self.clock() if self.clock else time.time()
        self.deployments[pid] = {"tag": tag, "state": "starting", "ready_at": now + self.startup, "deadline": deadline}
        if self.unclear_after_create:
            raise TimeoutError("the answer was lost")
        return pid

    def _found(self, pid: str) -> Found:
        d = self.deployments[pid]
        now = self.clock() if self.clock else time.time()
        if d["state"] == "starting" and not self.never_ready and now >= d["ready_at"]:
            d["state"] = "running"
        return Found(pid, d["tag"], d["state"])

    async def find(self, tag: str) -> list[Found]:
        self.calls.append(f"find {tag}")
        return [self._found(p) for p, d in self.deployments.items() if d["tag"] == tag and d["state"] != "gone"]

    async def ours(self, prefix: str) -> list[Found]:
        return [self._found(p) for p, d in self.deployments.items() if d["tag"].startswith(prefix) and d["state"] != "gone"]

    async def status(self, provider_id: str) -> Found:
        if provider_id not in self.deployments:
            return Found(provider_id, "", "gone")
        return self._found(provider_id)

    async def endpoint(self, provider_id: str) -> Endpoint | None:
        if self._found(provider_id).state != "running":
            return None
        if self.name == "modal":
            return Endpoint("modal", base_url=self.base_url or "http://127.0.0.1:1/v1")
        return Endpoint("deepinfra", model=f"deploy_id:{provider_id}")

    async def delete(self, provider_id: str) -> None:
        self.calls.append(f"delete {provider_id}")
        if self.refuse_delete:
            self.refuse_delete -= 1
            raise GpuError("HTTP 500")
        if not self.never_gone:
            self.deployments[provider_id]["state"] = "gone"

    def running(self) -> list[str]:
        return [p for p, d in self.deployments.items() if d["state"] != "gone"]
