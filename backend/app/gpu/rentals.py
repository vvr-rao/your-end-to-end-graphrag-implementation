"""GPU rentals of a run of `cli ingest`, kept in the control database.

A rental goes through these steps, each committed before the next starts:

1. approved   the user saw the terms (provider, GPU, rate, longest time, most it can
              cost) and said yes. Choosing a preset or CHOOSE FOR ME is not approval.
              An approval is used once, and only within `approval_valid_seconds`.
2. intended   a tag and an absolute deadline are written, and the most the rental
              can cost is reserved from the run's spending limit.
3. starting   the provider was asked to create it, and its id is saved. If the
              answer is unclear, the tag finds what was created.
4. running    it answers requests.
5. stopping   it was asked to stop. It stays here until the provider says it is
              gone: a failed stop never looks like a stopped GPU.
6. stopped    gone; its cost is settled from the time it was billed for.

A session that ends leaves nothing for the next one to reuse: whatever it left
is stopped first, and a new rental needs a new approval.
"""
from __future__ import annotations

import asyncio
import math
import secrets
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from backend.app.gpu.providers import Endpoint, GpuError, GpuProvider, NoCapacityError, Offer, RefusedError
from backend.app.services.budget import _RESERVE, _SETTLE

OPEN = ("intended", "starting", "running", "stopping")
GPU_STAGE = "gpu"  # the step its cost is counted under


def billed_usd(seconds: float, offer: Mapping[str, Any]) -> float:
    step = max(1, int(offer["increment_seconds"]))
    return round(math.ceil(max(0.0, seconds) / step) * step * float(offer["usd_per_hour"]) / 3600, 4)


def terms(offer: Offer, *, needed_seconds: float, approved_seconds: float | None = None,
          check_seconds: int, stop_seconds: int, idle_seconds: int) -> dict[str, Any]:
    """What the user approves. `approved_seconds` is the longest it may run, startup
    included; by default twice the expected time. A GPU that does not stop itself can
    overrun its deadline by one watchdog check and the time a deletion takes."""
    expected = offer.startup_seconds + needed_seconds
    longest = approved_seconds or max(2 * expected, expected + 1800)
    longest = math.ceil(longest / 300) * 300
    overrun = stop_seconds + (0 if offer.stops_itself else check_seconds)
    o = offer.as_dict()
    return {"offer": o, "expected_seconds": round(expected), "approved_seconds": int(longest),
            "overrun_seconds": overrun, "expected_usd": billed_usd(expected, o),
            "max_usd": billed_usd(longest + overrun, o), "idle_seconds": idle_seconds}


def terms_lines(t: dict[str, Any]) -> list[str]:
    o = t["offer"]
    hours = lambda s: f"{s / 3600:.2f} h"  # noqa: E731
    lines = [f"GPU: {o['label']} from {o['provider']}, ${o['usd_per_hour']:.2f} per hour, billed per "
             f"{o['increment_seconds']} s, idle time included",
             f"  start: about {o['startup_seconds'] // 60} min, billed",
             f"  expected: {hours(t['expected_seconds'])}, about ${t['expected_usd']:.2f}",
             f"  longest: {hours(t['approved_seconds'])}, then it is stopped even if work is left",
             f"  most it can cost: ${t['max_usd']:.2f}, reserved from the run's spending limit",
             f"  while you review, it waits at most {t['idle_seconds']} s, then it is released"]
    if o["stops_itself"]:
        lines.append("  shutdown: it stops itself at the deadline")
    elif t.get("unprotected"):
        lines.append("  shutdown: WITHOUT the watchdog: only this computer stops it. If it loses power or its network, "
                     "the GPU keeps billing past the limit until you delete it")
    else:
        lines.append(f"  shutdown: the watchdog stops it at the deadline, at most {t['overrun_seconds'] // 60} min late, "
                     "also if this computer is off")
    return lines


def manual_stop(provider: str, provider_id: str | None, tag: str | None) -> str:
    if provider == "deepinfra":
        return (f"Delete the deployment {provider_id or tag} at https://deepinfra.com/dash/deployments, then run "
                "`ingest status` again.")
    return (f"Stop it in the Modal dashboard (app yegi-qwen27b, call {provider_id or tag}) or with "
            "`modal app stop yegi-qwen27b`, then run `ingest status` again.")


class Rentals:
    def __init__(self, control: Any, providers: Mapping[str, GpuProvider], *, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep, poll_seconds: float = 15.0) -> None:
        self.control = control
        self.providers = providers
        self.clock = clock
        self.sleep = sleep
        self.poll = poll_seconds

    async def installation(self) -> str:
        """Eight hex digits that mark this computer's rentals; made once."""
        await self.control.all("INSERT INTO installation (id) SELECT :i WHERE NOT EXISTS (SELECT 1 FROM installation)",
                               i=secrets.token_hex(4))
        return (await self.control.one("SELECT id FROM installation ORDER BY created_at LIMIT 1"))["id"]

    async def rows(self, run_id: str | None = None, *, states: tuple[str, ...] = OPEN) -> list[dict[str, Any]]:
        return await self.control.all(
            "SELECT *, extract(epoch FROM created_at)::float8 AS created, extract(epoch FROM deadline)::float8 AS ends, "
            "extract(epoch FROM approved_at)::float8 AS approved FROM rentals WHERE state = ANY(:s) "
            "AND (CAST(:r AS text) IS NULL OR run_id = :r) ORDER BY id", s=list(states), r=run_id)

    async def get(self, rental_id: int) -> dict[str, Any]:
        rows = await self.control.all(
            "SELECT *, extract(epoch FROM created_at)::float8 AS created, extract(epoch FROM deadline)::float8 AS ends, "
            "extract(epoch FROM approved_at)::float8 AS approved FROM rentals WHERE id = :i", i=rental_id)
        return rows[0]

    # --- approval ---

    async def approve(self, run_id: str, t: dict[str, Any], *, by: str) -> int:
        """Earlier approvals of this run that were not used end here."""
        await self.control.all("UPDATE rentals SET state = 'expired', updated_at = now() WHERE run_id = :r "
                               "AND state = 'approved'", r=run_id)
        row = await self.control.one(
            "INSERT INTO rentals (run_id, provider, offer, terms, state, approved_by, approved_at) "
            "VALUES (:r, :p, CAST(:o AS jsonb), CAST(:t AS jsonb), 'approved', :b, to_timestamp(:now)) RETURNING id",
            r=run_id, p=t["offer"]["provider"], o=_json(t["offer"]), t=_json(t), b=by, now=self.clock())
        return int(row["id"])

    async def approval(self, run_id: str, *, valid_seconds: float) -> dict[str, Any] | None:
        """The approval to use now, or None. Older ones expire."""
        await self.control.all(
            "UPDATE rentals SET state = 'expired', updated_at = now() WHERE run_id = :r AND state = 'approved' "
            "AND approved_at < to_timestamp(:t)", r=run_id, t=self.clock() - valid_seconds)
        rows = await self.rows(run_id, states=("approved",))
        return rows[-1] if rows else None

    # --- the rental ---

    async def start(self, rental_id: int, *, api_key: str | None = None, watchdog: Any = None) -> Endpoint:
        """From an approval to a GPU that answers. On any failure nothing is left running,
        or the rental stays `stopping` and GpuError says how to stop it by hand."""
        row = await self.get(rental_id)
        t, o = row["terms"], row["offer"]
        tag = f"yegi-{await self.installation()}-{row['run_id']}-{rental_id}"
        now = self.clock()
        if not await self.control.all(
                "UPDATE rentals SET state = 'intended', tag = :g, deadline = to_timestamp(:d), updated_at = now() "
                "WHERE id = :i AND state = 'approved' RETURNING id", g=tag, d=now + t["approved_seconds"], i=rental_id):
            raise GpuError("This GPU approval was already used or has expired. Approve the GPU again.")
        if not await self.control.all(_RESERVE, r=row["run_id"], s=GPU_STAGE, t="gpu rental", p=row["provider"],
                                      m=o["label"], u=t["max_usd"], x=t["max_usd"], h="gpu:" + tag):
            await self._end(rental_id, "failed", 0.0, tag, note="over the spending limit")
            raise GpuError(f"The GPU can cost up to ${t['max_usd']:.2f}, which does not fit in the run's spending limit. "
                           "Raise it with `ingest resume --max-cost-usd`, or approve a shorter rental with --gpu-hours.")
        provider = self.providers[row["provider"]]
        if watchdog is not None:  # it must know the deadline before there is anything to stop
            try:
                await watchdog.register(tag, now + t["approved_seconds"])
            except Exception as exc:
                await self._end(rental_id, "failed", 0.0, tag, note="the watchdog could not record it")
                raise GpuError(f"The watchdog could not record the rental ({type(exc).__name__}: {exc}); nothing "
                               "was rented.") from exc
        await self.control.all("UPDATE rentals SET created_at = to_timestamp(:t), updated_at = now() WHERE id = :i",
                               t=self.clock(), i=rental_id)
        try:
            pid = await provider.create(tag, Offer(**o), deadline=now + t["approved_seconds"], api_key=api_key)
        except (NoCapacityError, RefusedError) as exc:
            await self._end(rental_id, "failed", 0.0, tag, note=str(exc))
            raise
        except Exception as exc:  # it may have been created
            found = await provider.find(tag)
            if not found:
                await self._end(rental_id, "failed", 0.0, tag, note=f"not created: {type(exc).__name__}: {exc}")
                raise GpuError(f"The GPU could not be created ({type(exc).__name__}: {exc}). Nothing with its tag "
                               "exists at the provider.") from exc
            pid = found[0].id
        await self.control.all("UPDATE rentals SET provider_id = :p, state = 'starting', updated_at = now() "
                               "WHERE id = :i", p=pid, i=rental_id)
        return await self._wait_until_ready(rental_id)

    async def _wait_until_ready(self, rental_id: int) -> Endpoint:
        row = await self.get(rental_id)
        provider = self.providers[row["provider"]]
        give_up = min(row["ends"], row["created"] + 2 * row["offer"]["startup_seconds"] + 600)
        while True:
            if (endpoint := await provider.endpoint(row["provider_id"])) is not None:
                await self.control.all("UPDATE rentals SET state = 'running', ready_at = to_timestamp(:t), "
                                       "updated_at = now() WHERE id = :i", t=self.clock(), i=rental_id)
                return endpoint
            state = (await provider.status(row["provider_id"])).state
            if state in ("gone", "failed") or self.clock() >= give_up:
                why = f"it {'failed to start' if state == 'failed' else 'stopped by itself' if state == 'gone' else 'did not start in time'}"
                await self.release(rental_id, why)
                raise GpuError(f"The GPU was released: {why}. Its cost so far is counted.")
            await self.sleep(self.poll)

    async def release(self, rental_id: int, why: str, *, wait_seconds: float = 900) -> dict[str, Any]:
        """Stop it and wait until the provider says it is gone. Raises GpuError, with the
        steps to stop it by hand, if that cannot be confirmed: it then stays `stopping`."""
        row = await self.get(rental_id)
        if row["state"] not in OPEN:
            return row
        provider = self.providers[row["provider"]]
        await self.control.all("UPDATE rentals SET state = 'stopping', stop_asked_at = coalesce(stop_asked_at, "
                               "to_timestamp(:t)), note = :n, updated_at = now() WHERE id = :i",
                               t=self.clock(), n=why, i=rental_id)
        ids = {f.id for f in await provider.find(row["tag"])} if row["tag"] else set()
        if row["provider_id"]:
            ids.add(row["provider_id"])
        created = bool(ids)  # nothing found and no id saved: the create never happened
        try:
            for pid in sorted(ids):
                await provider.delete(pid)
            give_up = self.clock() + wait_seconds
            while ids:
                ids = {pid for pid in ids if (await provider.status(pid)).state not in ("gone", "failed")}
                if not ids:
                    break
                if self.clock() >= give_up:
                    raise GpuError("the provider does not confirm it is gone")
                await self.sleep(self.poll)
        except Exception as exc:
            await self.control.all("UPDATE rentals SET note = :n, updated_at = now() WHERE id = :i",
                                   n=f"{why}; stop not confirmed: {exc}", i=rental_id)
            raise GpuError(f"The GPU may still be running and billing: {exc}. "
                           + manual_stop(row["provider"], row["provider_id"], row["tag"])) from exc
        usd = self.cost_so_far(row) if created else 0.0
        return await self._end(rental_id, "stopped", usd, row["tag"], note=why)

    async def _end(self, rental_id: int, state: str, usd: float, tag: str | None, *, note: str) -> dict[str, Any]:
        if tag and (charge := await self.control.one(
                "SELECT id FROM charges WHERE holder = :h AND state = 'reserved'", h="gpu:" + tag)):
            await self.control.all(_SETTLE, i=charge["id"], s="settled" if usd else "released", u=usd, a=0, b=0, c=0)
        await self.control.all("UPDATE rentals SET state = :s, usd = :u, stopped_at = to_timestamp(:t), note = :n, "
                               "updated_at = now() WHERE id = :i", s=state, u=usd, t=self.clock(), n=note, i=rental_id)
        return await self.get(rental_id)

    async def recover(self, run_id: str | None = None) -> list[dict[str, Any]]:
        """Stop what sessions that ended left behind. Never reused: a GPU is rented
        again only with a new approval."""
        out = []
        for row in await self.rows(run_id):
            out.append(await self.release(row["id"], "left by a session that ended"))
        return out

    def cost_so_far(self, row: Mapping[str, Any]) -> float:
        if not row.get("created"):
            return 0.0
        end = self.clock()
        if row["offer"]["stops_itself"] and row.get("ends"):  # it cannot run past its deadline and its stop
            end = min(end, row["ends"] + row["terms"]["overrun_seconds"])
        return billed_usd(end - row["created"], row["offer"])


def _json(value: Any) -> str:
    import json

    return json.dumps(value, default=str)
