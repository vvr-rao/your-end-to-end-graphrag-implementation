"""DeepInfra dedicated deployments for `cli ingest` (https://deepinfra.com/docs).

A deployment bills for its whole lifetime, idle time included, and has no expiry
of its own: it runs until it is deleted. So the run deletes it, and the watchdog
(backend/app/gpu/watchdog.py) deletes it if the run cannot. The deployment's
name is its tag, so both can find it without its id.

Deployments are private copies of a public model (`base_model`); DeepInfra
refuses custom weights since 2026-12. The rate is read from the free
availability endpoint each time terms are shown.
"""
from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx

from backend.app.gpu.providers import Endpoint, Found, GpuError, NoCapacityError, Offer, RefusedError

API = "https://api.deepinfra.com"
BASE_MODEL = "Qwen/Qwen3.8-27B"  # served FP8; the preset's dedicated model
# Preferred first. Loading took 7.5 min on 2x H200 (2026-10-13); 15 min is allowed.
CONFIGS = ("2xH200-141GB", "2xB200-180GB", "2xH100-80GB")
STARTUP_SECONDS = 900
# DeepInfra bills deployments by the minute (its pricing page, 2026-12).
INCREMENT_SECONDS = 60
_STATES = {"running": "running", "deploying": "starting", "initializing": "starting", "pending": "starting",
           "starting": "starting", "deleting": "stopping", "failed": "failed", "wont-start": "failed",
           "deleted": "gone"}


class DeepInfraGpu:
    name = "deepinfra"

    def __init__(self, api_key: str, *, base_model: str = BASE_MODEL, configs: tuple[str, ...] = CONFIGS,
                 max_requests: int = 64, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._key = api_key
        self.base_model = base_model
        self.configs = configs
        self.max_requests = max_requests
        self._transport = transport  # tests

    async def _call(self, method: str, path: str, body: dict[str, Any] | None = None, *, gone_ok: bool = False) -> Any:
        async with httpx.AsyncClient(base_url=API, timeout=60, transport=self._transport,
                                     headers={"Authorization": f"Bearer {self._key}"}) as client:
            res = await client.request(method, path, json=body)
        if res.status_code == 404 and gone_ok:
            return {}
        if res.status_code >= 400:
            text = res.text[:300]
            if res.status_code == 409 and "display name" in text.lower():
                raise RefusedError("DeepInfra refused: the account has no display name. Set one in your DeepInfra "
                                   "profile; nothing was created.")
            if res.status_code == 409 and "unavailable" in text.lower():
                raise NoCapacityError(f"DeepInfra has no free GPU of this kind ({text})")
            if res.status_code in (400, 403, 422, 503) or "disabled" in text.lower():
                raise RefusedError(f"DeepInfra refused: HTTP {res.status_code} {text}")
            raise GpuError(f"DeepInfra answered HTTP {res.status_code}: {text}")
        return res.json() if res.content else {}

    async def offers(self) -> list[Offer]:
        rows = await self._call("GET", f"/deploy/llm/gpu_availability?base_model={quote(self.base_model, safe='')}")
        free = {r.get("gpu_config"): r for r in (rows.get("gpus") or []) if r.get("available")}
        out = []
        for config in self.configs:
            if row := free.get(config):
                count, gpu = config.split("x", 1)
                out.append(Offer("deepinfra", gpu, int(count), float(row["usd_per_hour"]), INCREMENT_SECONDS,
                                 STARTUP_SECONDS, False, f"{count}x {gpu.split('-')[0]}"))
        return out

    async def create(self, tag: str, offer: Offer, *, deadline: float, api_key: str | None) -> str:
        res = await self._call("POST", "/deploy/llm", {
            "model_name": tag, "gpu": offer.gpu, "num_gpus": offer.count, "base_model": self.base_model,
            "standard_args": {"max_concurrent_requests": self.max_requests},
            "settings": {"min_instances": 1, "max_instances": 1}})
        return str(res.get("deploy_id") or res.get("id"))

    async def _list(self) -> list[dict[str, Any]]:
        rows = await self._call("GET", "/deploy/list")
        return rows if isinstance(rows, list) else rows.get("deployments", [])

    @staticmethod
    def _found(row: dict[str, Any]) -> Found:
        name = str(row.get("model_name") or "").rsplit("/", 1)[-1]
        return Found(str(row.get("deploy_id")), name, _STATES.get(str(row.get("status")), "starting"),
                     str(row.get("fail_reason") or ""))

    async def find(self, tag: str) -> list[Found]:
        return [f for f in map(self._found, await self._list()) if f.tag == tag and f.state != "gone"]

    async def ours(self, prefix: str) -> list[Found]:
        return [f for f in map(self._found, await self._list()) if f.tag.startswith(prefix) and f.state != "gone"]

    async def status(self, provider_id: str) -> Found:
        row = next((r for r in await self._list() if str(r.get("deploy_id")) == provider_id), None)
        return self._found(row) if row else Found(provider_id, "", "gone")

    async def endpoint(self, provider_id: str) -> Endpoint | None:
        row = next((r for r in await self._list() if str(r.get("deploy_id")) == provider_id), None)
        if row is None or self._found(row).state != "running":
            return None
        # Its own most at once: what the deployment reports, else what it was created with.
        stated = ((row.get("standard_args") or {}).get("max_concurrent_requests")
                  or row.get("max_concurrent_requests"))
        most = int(stated) if isinstance(stated, int | float) and stated > 0 else self.max_requests
        return Endpoint("deepinfra", model=f"deploy_id:{provider_id}", max_requests=most)

    async def delete(self, provider_id: str) -> None:
        await self._call("DELETE", f"/deploy/{provider_id}", gone_ok=True)
