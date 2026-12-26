"""Fewer requests at once while a provider is near its rate limit, and back up after.

One gate per provider and model in a program. A stage's own number (its
`concurrency:` setting, sized at plan time) is the most it ever sends; the gate
only lowers that:
* a 429 reply (or Anthropic's 529, overloaded) halves the requests allowed at
  once, and no new request starts before the provider's Retry-After;
* a reply whose rate-limit headers say less than LOW of the requests or tokens
  of the minute are left lowers it by a quarter;
* replies with HEALTHY or more left raise it again, one request per round, until
  it is back to what the stage asked for.

What the gates do now is written to `requests-now.json` in the run's folder
(YEGI_RUN_DIR), which the run page shows.
"""
from __future__ import annotations

import asyncio
import contextvars
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOW = 0.10
HEALTHY = 0.30
CUT_EVERY = 2.0  # seconds: replies already on their way when a limit is cut do not cut it again
WRITE_EVERY = 2.0
STATUS_FILE = "requests-now.json"

# (remaining, limit) header pairs per provider. Groq's request pair is per day.
_PAIRS = (
    ("x-ratelimit-remaining-requests", "x-ratelimit-limit-requests"),
    ("x-ratelimit-remaining-tokens", "x-ratelimit-limit-tokens"),
    ("anthropic-ratelimit-requests-remaining", "anthropic-ratelimit-requests-limit"),
    ("anthropic-ratelimit-tokens-remaining", "anthropic-ratelimit-tokens-limit"),
    ("anthropic-ratelimit-input-tokens-remaining", "anthropic-ratelimit-input-tokens-limit"),
    ("anthropic-ratelimit-output-tokens-remaining", "anthropic-ratelimit-output-tokens-limit"),
)


def _number(value: Any) -> float | None:
    from backend.app.services.concurrency_sizing import _num

    n = _num(value)
    return float(n) if n is not None else None


def share_left(headers: Any) -> float | None:
    """The smallest share of a rate limit left, from a reply's headers; None if they say nothing."""
    shares = []
    for remaining, limit in _PAIRS:
        r, li = _number(headers.get(remaining)), _number(headers.get(limit))
        if r is not None and li:
            shares.append(max(0.0, r / li))
    return min(shares) if shares else None


def is_rate_limited(exc: BaseException | None) -> bool:
    """A refusal for going over the rate limit (or an overloaded provider): waiting helps.
    An account without credit also answers 429, but waiting does not help it."""
    if exc is None or "insufficient_quota" in str(exc):
        return False
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status in (429, 529)


@dataclass
class Gate:
    key: str
    limit: float | None = None  # None: as many as the stage sends
    in_flight: int = 0
    asked: int = 0  # the most in flight before the first cut: where recovery ends
    wait_until: float = 0.0
    last_cut: float = 0.0
    reason: str = ""
    cuts: int = 0
    refusals: int = 0
    _clock: Any = field(default=time.monotonic, repr=False)

    async def __aenter__(self) -> Gate:
        while True:
            now = self._clock()
            if now < self.wait_until:
                await asyncio.sleep(min(1.0, self.wait_until - now))
                continue
            if self.limit is None or self.in_flight < max(1, int(self.limit)):
                break
            await asyncio.sleep(0.05)
        self.in_flight += 1
        if self.limit is None:
            self.asked = max(self.asked, self.in_flight)
        report()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.in_flight -= 1
        report()

    def allowed(self) -> int | None:
        return None if self.limit is None else max(1, int(self.limit))

    def _cut(self, factor: float, reason: str) -> None:
        now = self._clock()
        if now - self.last_cut < CUT_EVERY:
            return
        current = self.limit if self.limit is not None else max(1, self.in_flight, self.asked)
        self.limit = max(1.0, current * factor)
        self.last_cut, self.reason = now, reason
        self.cuts += 1
        report(force=True)

    def rate_limited(self, wait: float = 0.0) -> None:
        self.refusals += 1
        self.wait_until = max(self.wait_until, self._clock() + max(0.0, wait))
        self._cut(0.5, "the provider refused requests over its rate limit (429)")

    def observe(self, headers: Any) -> None:
        share = share_left(headers)
        if share is None:
            return
        if share < LOW:
            self._cut(0.75, f"only {share:.0%} of the provider's limit for this minute was left")
        elif share >= HEALTHY:
            self.recover()

    def recover(self) -> None:
        if self.limit is None or self._clock() - self.last_cut < CUT_EVERY:
            return
        self.limit += 1.0 / max(1.0, self.limit)  # about one more per round of replies
        if self.limit >= max(1, self.asked):
            self.limit, self.reason = None, ""
        report()


_GATES: dict[tuple[int, str], Gate] = {}
CURRENT: contextvars.ContextVar[Gate | None] = contextvars.ContextVar("yegi_rate_gate", default=None)


def gate(provider: str, model: str) -> Gate:
    """The gate of this provider and model on the running event loop (a program
    may run several loops one after another; a gate never outlives its loop)."""
    try:
        loop = id(asyncio.get_running_loop())
    except RuntimeError:
        loop = 0
    key = f"{provider}/{model}"
    g = _GATES.get((loop, key))
    if g is None:
        for old in [k for k in _GATES if k[0] != loop]:
            del _GATES[old]
        g = _GATES[(loop, key)] = Gate(key)
    return g


async def observe_response(response: Any) -> None:
    """httpx response hook of the providers' clients: every reply's headers reach
    the gate of the request that got it."""
    g = CURRENT.get()
    if g is not None:
        g.observe(response.headers)


def hooks() -> dict[str, list[Any]]:
    return {"response": [observe_response]}


_written = 0.0


def report(force: bool = False) -> None:
    """What the gates allow now, into the run's folder (only inside a run)."""
    global _written
    folder = os.environ.get("YEGI_RUN_DIR")
    if not folder:
        return
    now = time.monotonic()
    if not force and now - _written < WRITE_EVERY:
        return
    _written = now
    models = {g.key: {"in_flight": g.in_flight, "allowed": g.allowed(), "asked": g.asked, "reason": g.reason,
                      "refusals": g.refusals, "slowed": g.cuts,
                      "waiting_seconds": round(max(0.0, g.wait_until - g._clock()), 1)}
              for g in _GATES.values()}
    try:
        from backend.app.core.files import atomic_write_json

        atomic_write_json(Path(folder) / STATUS_FILE, {"stage": os.environ.get("YEGI_STAGE", ""),
                                                       "at": time.time(), "models": models})
    except OSError:
        pass
