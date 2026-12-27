"""How many requests a stage sends at once to one model, adjusted while it runs.

The aim: use about TARGET (70%) of the user's per-minute limits, so a run finishes
as fast as those limits allow.

One gate per provider and model in a program. In a run of `cli ingest` the plan
gives each step a START and a CEILING per model (`requests-start.json` in the
run's folder). The ceiling is what the machine and the database allow (the
step's workers are sized to it). The start is what the rate limits
read at plan time allow at TARGET, from the seconds and tokens per request
measured on earlier runs, or the probe's own round trip when nothing was
measured yet (low: the gate raises it from the first replies).

While the step runs the gate measures each task's seconds and tokens per
request, and reads the rate-limit headers of every reply:
* HEALTHY or more of the minute's requests and tokens left: more at once, half
  the remaining way per round of replies, towards what the stated limits allow
  at TARGET with the requests measured so far; never past the ceiling;
* less than LOW left: a quarter fewer;
* a 429 (or Anthropic's 529, overloaded): half as many, and no new request
  before the provider's Retry-After;
* no limit headers at all (DeepInfra serverless, limits not read): one more per
  round of replies, up to the ceiling, until a 429.
Groq's request headers count a DAY, not a minute: only its token pair is read.

A RENTED GPU (Modal, a DeepInfra deployment) never answers 429: it queues, and a
request that waits too long times out. Its gate measures throughput instead,
tokens per second across all replies, one round (as many replies as are allowed
at once) at a time:
* throughput rose by QUEUE_GAIN or more: half as many again at once;
* it did not: back to the best level, and after QUEUE_RETRY rounds there one
  more try higher;
* replies took QUEUE_SLOWER times as long as at the best level, or a request
  timed out: fewer (the best level, or a quarter fewer / half after a timeout).
Its ceiling is the server's own most at once (vLLM max_num_seqs, a DeepInfra
deployment's max_concurrent_requests), from YEGI_GPU_MAX_REQUESTS, when the run
rented it.

Outside a run (no start file) the gate never raises a stage's own number; it
only lowers it, and recovers to it.

The gates' state, with the measured shapes, is written to `requests-now.json`
in the run's folder (YEGI_RUN_DIR) for the run page, and folded into
`request-shapes.json` after each step (`save_shapes`) for the next plan.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOW = 0.10
HEALTHY = 0.30
TARGET = 0.70  # the share of a per-minute limit aimed at
CUT_EVERY = 2.0  # seconds: replies already on their way when a limit is cut do not cut it again
WRITE_EVERY = 2.0
STATUS_FILE = "requests-now.json"
START_FILE = "requests-start.json"
SHAPES_FILE = "request-shapes.json"  # in cache_root(): measured per provider/model/task
# A rented GPU (it queues instead of refusing):
QUEUE_GAIN = 1.05  # throughput must rise 5% for a step up to count
QUEUE_SLOWER = 2.0  # replies twice as slow as at the best level: too many waiting
QUEUE_RETRY = 10  # rounds at the best level before one more try higher
GPU_MAX_ENV = "YEGI_GPU_MAX_REQUESTS"

# (remaining, limit, what one request uses of it) per header pair.
_PAIRS = (
    ("x-ratelimit-remaining-requests", "x-ratelimit-limit-requests", "requests"),
    ("x-ratelimit-remaining-tokens", "x-ratelimit-limit-tokens", "tokens"),
    ("anthropic-ratelimit-requests-remaining", "anthropic-ratelimit-requests-limit", "requests"),
    ("anthropic-ratelimit-tokens-remaining", "anthropic-ratelimit-tokens-limit", "tokens"),
    ("anthropic-ratelimit-input-tokens-remaining", "anthropic-ratelimit-input-tokens-limit", "input"),
    ("anthropic-ratelimit-output-tokens-remaining", "anthropic-ratelimit-output-tokens-limit", "output"),
)
# Per day, not per minute: never read (it would cut late in the day and never recover).
DAILY = {"groq": {"x-ratelimit-remaining-requests"}}


def _number(value: Any) -> float | None:
    from backend.app.services.concurrency_sizing import _num

    n = _num(value)
    return float(n) if n is not None else None


def _pairs(provider: str) -> list[tuple[str, str, str]]:
    skip = DAILY.get(provider, set())
    return [p for p in _PAIRS if p[0] not in skip]


def share_left(headers: Any, provider: str = "") -> float | None:
    """The smallest share of a per-minute rate limit left, from a reply's headers;
    None if they say nothing."""
    shares = []
    for remaining, limit, _ in _pairs(provider):
        r, li = _number(headers.get(remaining)), _number(headers.get(limit))
        if r is not None and li:
            shares.append(max(0.0, r / li))
    return min(shares) if shares else None


def limits_of(headers: Any, provider: str = "") -> dict[str, float]:
    """The per-minute limits a reply's headers state: requests / tokens / input / output."""
    out: dict[str, float] = {}
    for _, limit, kind in _pairs(provider):
        li = _number(headers.get(limit))
        if li:
            out[kind] = min(li, out.get(kind, li))
    return out


def is_rate_limited(exc: BaseException | None) -> bool:
    """A refusal for going over the rate limit (or an overloaded provider): waiting helps.
    An account without credit also answers 429, but waiting does not help it."""
    if exc is None or "insufficient_quota" in str(exc):
        return False
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status in (429, 529)


def is_timeout(exc: BaseException | None) -> bool:
    """The request waited too long for a reply (openai/anthropic APITimeoutError,
    httpx's timeouts, asyncio's)."""
    return exc is not None and (isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__)


@dataclass
class Shape:
    """Requests measured: how long each took and how many tokens it used."""
    n: int = 0
    seconds: float = 0.0
    tokens_in: float = 0.0
    tokens_out: float = 0.0

    def add(self, seconds: float, tokens_in: int, tokens_out: int) -> None:
        self.n += 1
        self.seconds += seconds
        self.tokens_in += tokens_in
        self.tokens_out += tokens_out

    def mean(self) -> dict[str, float]:
        n = max(1, self.n)
        return {"n": self.n, "seconds": round(self.seconds / n, 2), "tokens_in": round(self.tokens_in / n),
                "tokens_out": round(self.tokens_out / n)}


@dataclass
class Gate:
    key: str
    provider: str = ""
    start: int | None = None  # from the plan; None outside a run
    ceiling: int | None = None  # the most at once, ever (machine, database, a rented server's own most)
    limit: float | None = None  # allowed at once now; None: as many as the stage sends
    in_flight: int = 0
    asked: int = 0  # the most in flight before the first cut: where recovery ends outside a run
    wait_until: float = 0.0
    last_cut: float = 0.0
    reason: str = ""
    cuts: int = 0
    raises: int = 0
    refusals: int = 0
    stated: dict[str, float] = field(default_factory=dict)  # per-minute limits from the headers
    shapes: dict[str, Shape] = field(default_factory=dict)  # per task
    queues: bool = False  # a rented GPU: sized by throughput, not by limits
    best: tuple[int, float, float] | None = None  # (at once, tokens/s, seconds a reply) of the best round
    throughput: float | None = None  # tokens/s of the last round
    _all: Shape = field(default_factory=Shape)
    _round: Shape = field(default_factory=Shape)
    _round_started: float | None = None
    _round_level: int = 1
    _settled: int = 0  # rounds at the best level since the last step up
    _clock: Any = field(default=time.monotonic, repr=False)

    def __post_init__(self) -> None:
        if self.start is not None:
            self.limit = float(min(self.start, self.ceiling or self.start))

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
        report(force=self.in_flight == 0)  # the last reply of a batch is always written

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

    def measured(self, task: str, seconds: float, tokens_in: int | None, tokens_out: int | None) -> None:
        """One reply: how long it took and the tokens it used."""
        self.shapes.setdefault(task, Shape()).add(seconds, tokens_in or 0, tokens_out or 0)
        self._all.add(seconds, tokens_in or 0, tokens_out or 0)
        if self.queues and self.start is not None and self.limit is not None:
            self._queue_round(seconds, tokens_in or 0, tokens_out or 0)
        elif self.start is not None and self.limit is not None:
            self._down_to_target()

    def _down_to_target(self) -> None:
        """More at once than the stated limits allow at TARGET, with the requests
        measured so far: drop to that figure now, before the headers run low or a 429."""
        top = self.target()
        if top is None or self.limit is None or self.limit <= top:
            return
        m = self._all.mean()
        self.limit = float(top)
        self.reason = (f"measured {m['seconds']:.2f} s and {m['tokens_in'] + m['tokens_out']:,.0f} tokens a "
                       f"request: {TARGET:.0%} of the limits allows {top} at once")
        self.cuts += 1
        report(force=True)

    def timed_out(self) -> None:
        """A request to a rented GPU waited too long: it is queueing. Half as many."""
        if self.queues and self.start is not None:
            self._cut(0.5, "a request timed out waiting for the GPU")
            self._new_round(settle=True)

    # --- a rented GPU: throughput, not limits ---

    def _new_round(self, settle: bool = False) -> None:
        self._round, self._round_started, self._round_level = Shape(), self._clock(), self.allowed() or 1
        if settle:
            self._settled = 1

    def _queue_round(self, seconds: float, tokens_in: int, tokens_out: int) -> None:
        now = self._clock()
        if self._round_started is None:
            self._round_started, self._round_level = now - seconds, self.allowed() or 1
        self._round.add(seconds, tokens_in, tokens_out)
        if self._round.n < max(2, self._round_level):
            return
        tput = (self._round.tokens_in + self._round.tokens_out) / max(1e-6, now - self._round_started)
        took = self._round.seconds / self._round.n
        level, b = self._round_level, self.best
        self.throughput = round(tput, 1)
        if b is None or tput >= b[1] * QUEUE_GAIN:
            self.best, self._settled = (level, tput, took), 0
            self._grow()
        elif level == b[0]:  # at the best level: keep its figures fresh; now and then try higher
            self.best = (level, tput, took)
            self._settled += 1
            if self._settled >= QUEUE_RETRY:
                self._settled = 0
                self._grow()
        elif took > QUEUE_SLOWER * b[2]:
            self.limit = float(max(1, min(b[0], int(level * 0.75))))
            self.reason = (f"replies took {took:.0f} s, over {QUEUE_SLOWER:g} times the {b[2]:.0f} s at "
                           f"{b[0]} at once: requests were waiting on the GPU")
            self.cuts, self._settled = self.cuts + 1, 1
        else:
            self.limit = float(b[0])
            self.reason = f"throughput stopped rising above {b[0]} at once ({b[1]:.0f} tokens/s)"
            self._settled = 1
        self._new_round()
        report(force=True)

    def _grow(self) -> None:
        top = self.ceiling or max(1, int(self.limit or 1)) * 2
        now = max(1, int(self.limit or 1))
        if now >= top:
            return
        self.limit = float(min(top, max(now + 1, int(now * 1.5))))
        self.raises += 1
        self.reason = ""

    def target(self) -> int | None:
        """What the stated limits allow at TARGET with the requests measured so far
        (a slot sends 60 / seconds requests a minute). None before both are known."""
        if not self._all.n or not self.stated:
            return None
        m = self._all.mean()
        per_minute = 60.0 / max(0.5, m["seconds"])
        uses = {"requests": 1.0, "tokens": m["tokens_in"] + m["tokens_out"], "input": m["tokens_in"],
                "output": m["tokens_out"]}
        bounds = [TARGET * limit / (per_minute * uses[kind]) for kind, limit in self.stated.items() if uses[kind] > 0]
        return max(1, int(min(bounds))) if bounds else None

    def observe(self, headers: Any) -> None:
        self.stated.update(limits_of(headers, self.provider))
        share = share_left(headers, self.provider)
        if share is None:
            return
        if share < LOW:
            self._cut(0.75, f"only {share:.0%} of the provider's limit for this minute was left")
        elif share >= HEALTHY:
            self._raise()

    def _raise(self) -> None:
        """Towards the target, never past the ceiling; only in a run (a start was given)."""
        if self.start is None or self.limit is None or self._clock() - self.last_cut < CUT_EVERY:
            return
        top = self.target()
        if top is None:  # nothing measured yet: back to the start at most
            top = self.start
        if self.ceiling:
            top = min(top, self.ceiling)
        if self.limit >= top:
            return
        before = int(self.limit)
        # Half the remaining way per round of replies (one reply is 1/limit of a round).
        self.limit = min(float(top), self.limit + max(1.0, (top - self.limit) / 2) / max(1.0, self.limit))
        if int(self.limit) > before:
            self.raises += 1
            if int(self.limit) >= self.start:
                self.reason = ""
            report()

    def recover(self) -> None:
        """After a reply. In a run whose provider states no limits (DeepInfra, a rented
        GPU, limits that could not be read): one more at once per round of replies,
        up to the ceiling, until a 429 says otherwise. Otherwise: back towards the
        stage's own number."""
        if self.limit is None or self.queues or self._clock() - self.last_cut < CUT_EVERY:
            return  # a rented GPU's number follows its throughput (_queue_round)
        if self.start is not None and not self.stated:
            top = self.ceiling or self.start
            if self.limit < top:
                before = int(self.limit)
                self.limit = min(float(top), self.limit + 1.0 / max(1.0, self.limit))
                if int(self.limit) > before:
                    self.raises += 1
                    report()
            return
        base = self.start if self.start is not None else self.asked
        if self.limit >= max(1, base):
            return
        self.limit += 1.0 / max(1.0, self.limit)  # about one more per round of replies
        if self.limit >= max(1, base):
            self.limit = float(base) if self.start is not None else None
            self.reason = ""
        report()


_GATES: dict[tuple[int, str], Gate] = {}
CURRENT: contextvars.ContextVar[Gate | None] = contextvars.ContextVar("yegi_rate_gate", default=None)


def _planned(key: str) -> dict[str, int]:
    """This step's start and ceiling for a model, from the run's plan."""
    folder, stage = os.environ.get("YEGI_RUN_DIR"), os.environ.get("YEGI_STAGE", "")
    if not folder:
        return {}
    try:
        plan = json.loads((Path(folder) / START_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    step = stage.removeprefix("test: ")
    # A model the step's own settings do not name (the embedding model, used in
    # every step) takes the run-wide entry.
    found = (plan.get(step) or {}).get(key) or (plan.get("*") or {}).get(key) or {}
    return {k: int(found[k]) for k in ("start", "ceiling") if isinstance(found.get(k), int | float)}


def at_once(default: int) -> int:
    """How many calls a fan-out inside a step may have open.

    In a run: the most this step's plan lets any of its models have at once (the
    machine's bound); each model's gate then decides how many are really sent, from
    the account's limits and the replies. Outside a run (a command typed by hand):
    `default`."""
    folder, stage = os.environ.get("YEGI_RUN_DIR"), os.environ.get("YEGI_STAGE", "")
    if not folder:
        return max(1, int(default))
    try:
        plan = json.loads((Path(folder) / START_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return max(1, int(default))
    step = stage.removeprefix("test: ")
    rows = (plan.get(step) or plan.get("*") or {}).values()
    ceilings = [int(r["ceiling"]) for r in rows if isinstance(r.get("ceiling"), int | float)]
    return max(ceilings) if ceilings else max(1, int(default))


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
        g = _GATES[(loop, key)] = Gate(key, provider, **_planned(key), queues=queues(provider, model))
        server = _number(os.environ.get(GPU_MAX_ENV))
        if g.queues and server:  # the rented server's own most at once
            g.ceiling = int(min(g.ceiling or server, server))
            if g.limit is not None:
                g.limit = min(g.limit, float(g.ceiling))
    return g


def queues(provider: str, model: str) -> bool:
    """A model on a GPU rented for the run: it queues instead of answering 429."""
    from backend.app.services.concurrency_sizing import is_rented

    return is_rented(provider, model)


async def observe_response(response: Any) -> None:
    """httpx response hook of the providers' clients: every reply's headers reach
    the gate of the request that got it."""
    g = CURRENT.get()
    if g is not None:
        g.observe(response.headers)


def hooks() -> dict[str, list[Any]]:
    return {"response": [observe_response]}


_written = 0.0


def snapshot() -> dict[str, Any]:
    return {g.key: {"in_flight": g.in_flight, "allowed": g.allowed(), "asked": g.asked, "start": g.start,
                    "ceiling": g.ceiling, "target": g.target(), "reason": g.reason, "refusals": g.refusals,
                    "slowed": g.cuts, "raised": g.raises, "rented_gpu": g.queues,
                    "throughput": g.throughput, "best": g.best[0] if g.best else None,
                    "waiting_seconds": round(max(0.0, g.wait_until - g._clock()), 1),
                    "measured": {t: s.mean() for t, s in g.shapes.items()}}
            for g in _GATES.values()}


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
    try:
        from backend.app.core.files import atomic_write_json

        atomic_write_json(Path(folder) / STATUS_FILE, {"stage": os.environ.get("YEGI_STAGE", ""),
                                                       "at": time.time(), "models": snapshot()})
    except OSError:
        pass


def save_shapes(status_file: Path, cache: Path) -> int:
    """Fold a step's measured requests into `cache` ({"provider/model/task": mean
    seconds and tokens}), so the next plan starts from them. Returns tasks saved."""
    try:
        now = json.loads(status_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    try:
        saved = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    except (OSError, ValueError):
        saved = {}
    n = 0
    for model, state in (now.get("models") or {}).items():
        for task, m in (state.get("measured") or {}).items():
            if not m.get("n"):
                continue
            old = saved.get(f"{model}/{task}") or {}
            k, j = int(old.get("n", 0)), int(m["n"])
            saved[f"{model}/{task}"] = {
                "n": k + j, "at": time.time(),
                **{f: round((float(old.get(f, 0)) * k + float(m[f]) * j) / (k + j), 2)
                   for f in ("seconds", "tokens_in", "tokens_out")}}
            n += 1
    if n:
        from backend.app.core.files import atomic_write_json

        cache.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(cache, saved)
    return n


def load_shapes(cache: Path) -> dict[str, dict[str, float]]:
    try:
        return json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    except (OSError, ValueError):
        return {}
