"""The dedicated model on a Modal GPU, for `cli ingest` (scripts/modal_vllm_app.py).

Modal bills a GPU container from its start until it ends, idle time included. The
server is given the rental's deadline: it exits at it, and exits at once if Modal
restarts it after the deadline, so it stops itself even when this computer is off.
It records its address and its call id under the rental's tag in a Modal Dict,
so the tag finds it when the id was never saved.

Needs the `modal` package (`uv run --with "modal>=1.0" ...`) and MODAL_TOKEN_ID /
MODAL_TOKEN_SECRET in .env. The server's key is made for each rental, passed to it
when it starts, and kept only in this program's memory.
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from typing import Any

from backend.app.core.config import REPO_ROOT
from backend.app.gpu.providers import Endpoint, Found, GpuError, Offer, RefusedError

APP_NAME = "yegi-qwen27b"
ENDPOINT_DICT = "yegi-qwen27b-endpoint"
APP_FILE = REPO_ROOT / "scripts" / "modal_vllm_app.py"
REPO = "Qwen/Qwen3.8-27B-FP8"
SERVED = "modal/qwen27b"
MAX_MODEL_LEN = 262_144
# Modal list prices, per second x 3600 (modal.com/pricing, 2026-12-06).
USD_PER_GPU_HOUR = {"H100": 4.29, "H200": 4.99, "B200": 7.49}
# Container start to answering: 17 min on 2x H200 the first time (2026-12-06).
STARTUP_SECONDS = 1500


class ModalGpu:
    name = "modal"

    def __init__(self, token_id: str, token_secret: str, *, gpu: str = "H200", count: int = 2,
                 max_requests: int = 64) -> None:
        self._env = {"MODAL_TOKEN_ID": token_id, "MODAL_TOKEN_SECRET": token_secret}
        self.gpu, self.count, self.max_requests = gpu, count, max_requests
        self._keys: dict[str, str] = {}  # call id -> the server's key, this session only

    def _modal(self) -> Any:
        os.environ.update(self._env)
        try:
            import modal
        except ImportError as exc:
            raise RefusedError('The modal package is not installed. Run the command with `uv run --with "modal>=1.0"`.') from exc
        return modal

    async def offers(self) -> list[Offer]:
        rate = round(USD_PER_GPU_HOUR[self.gpu] * self.count, 2)
        return [Offer("modal", self.gpu, self.count, rate, 1, STARTUP_SECONDS, True, f"{self.count}x {self.gpu}")]

    async def create(self, tag: str, offer: Offer, *, deadline: float, api_key: str | None) -> str:
        if not api_key:
            raise RefusedError("A Modal server needs a key of its own.")

        def run() -> str:
            modal = self._modal()
            env = {**os.environ, **self._env, "MODAL_VLLM_GPU": f"{offer.gpu}:{offer.count}"}
            done = subprocess.run([sys.executable, "-m", "modal", "deploy", str(APP_FILE)], env=env,
                                  capture_output=True, text=True)
            if done.returncode:
                raise RefusedError(f"modal deploy failed: {(done.stderr or done.stdout).strip()[-300:]}")
            weights = modal.Function.from_name(APP_NAME, "download").remote(REPO)
            serve = modal.Function.from_name(APP_NAME, "serve")
            try:  # Modal ends it at the deadline too, whatever the server does
                serve = serve.with_options(timeout=max(60, int(deadline - time.time()) + 120))
            except Exception:  # an older client: the server's own deadline still holds
                pass
            call = serve.spawn(
                run_id=tag, api_key=api_key, repo=weights or REPO, served_model=SERVED, tensor_parallel=offer.count,
                max_model_len=MAX_MODEL_LEN, max_num_seqs=self.max_requests, deadline=deadline)
            return str(call.object_id)

        call_id = await asyncio.to_thread(run)
        self._keys[call_id] = api_key
        return call_id

    async def _entries(self) -> dict[str, Any]:
        def run() -> dict[str, Any]:
            store = self._modal().Dict.from_name(ENDPOINT_DICT, create_if_missing=True)
            return {k: v for k, v in store.items() if str(k).startswith("yegi-")}
        return await asyncio.to_thread(run)

    async def find(self, tag: str) -> list[Found]:
        info = (await self._entries()).get(tag)
        if not info or not info.get("call"):
            return []
        found = await self.status(info["call"])
        return [found] if found.state != "gone" else []

    async def ours(self, prefix: str) -> list[Found]:
        out = []
        for tag, info in (await self._entries()).items():
            if tag.startswith(prefix) and info.get("call") and (f := await self.status(info["call"])).state != "gone":
                out.append(f)
        return out

    async def status(self, provider_id: str) -> Found:
        """A call that has ended, however (returned, cancelled, hit its time limit, failed),
        holds no GPU: gone. Only a call still waiting for its result runs."""
        def run() -> tuple[str, str]:
            modal = self._modal()
            try:
                modal.FunctionCall.from_id(provider_id).get(timeout=0)
                return "gone", "returned"
            except Exception as exc:  # still running: a TimeoutError (not FunctionTimeoutError, which is an end)
                if isinstance(exc, TimeoutError) or type(exc).__name__ == "TimeoutError":
                    return "running", ""
                return "gone", f"{type(exc).__name__}: {str(exc)[:200]}"
        state, detail = await asyncio.to_thread(run)
        return Found(provider_id, "", state, detail)

    async def endpoint(self, provider_id: str) -> Endpoint | None:
        info = next((v for v in (await self._entries()).values() if v.get("call") == provider_id), None)
        if not info or info.get("state") != "ready":
            return None
        most = info.get("max_num_seqs")
        return Endpoint("modal", base_url=str(info["url"]).rstrip("/") + "/v1",
                        max_requests=int(most) if isinstance(most, int | float) and most > 0 else self.max_requests)

    async def delete(self, provider_id: str) -> None:
        if (await self.status(provider_id)).state == "gone":  # ended already: nothing to cancel
            return

        def run() -> None:
            try:
                self._modal().FunctionCall.from_id(provider_id).cancel(terminate_containers=True)
            except TypeError:  # an older client without that argument
                self._modal().FunctionCall.from_id(provider_id).cancel()
        try:
            await asyncio.to_thread(run)
        except RefusedError:
            raise
        except Exception as exc:
            raise GpuError(f"Modal did not stop it: {type(exc).__name__}: {exc}") from exc
