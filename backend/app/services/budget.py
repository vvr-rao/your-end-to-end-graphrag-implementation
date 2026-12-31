"""The spending limit of a run of `cli ingest`.

Every paid request reserves the most it can cost before it is sent, and is
settled with what it did cost. Both happen in the control database, so any
number of programs share one limit and cannot spend the same money twice.

A request ends as
* settled:   the reply came, its cost is known;
* released:  it never reached the provider, or was answered with an error;
* uncertain: it was sent and no reply came, or only a part of one. The provider
             may bill it, so its whole reservation stays held until the user says
             what happened.

The cost of a model without a known price is NULL, never 0.

Outside a run (YEGI_BUDGET_RUN is not set) nothing here is active.
"""
from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

import httpx
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, InterfaceError

from backend.app.services import supervised
from backend.app.services.prices import price_of

# Tokens are counted here with OpenAI's tokenizer. Claude counted up to twice as
# many for the same text in earlier runs, and Qwen splits numbers into digits.
_COUNT_MARGIN = {"openai": 1.1}
_USUAL_MARGIN = 2.1
_PER_REQUEST = 50  # the message frame
IMAGE_TOKENS = 10_000  # more than any provider counts for one page


@dataclass(frozen=True)
class Quote:
    """The most one request can use."""
    provider: str
    model: str
    task: str
    tokens_in: int
    tokens_out: int = 0
    images: int = 0
    writes_cache: bool = False

    def usd(self) -> float | None:
        if (price := price_of(self.model)) is None:
            return None
        tokens = (self.tokens_in * _COUNT_MARGIN.get(self.provider, _USUAL_MARGIN) + _PER_REQUEST
                  + self.images * IMAGE_TOKENS)
        dear = 1.25 if self.writes_cache and self.provider == "anthropic" else 1.0
        return price.usd(0, self.tokens_out, written=tokens, written_share=dear)


@dataclass(frozen=True)
class Used:
    usd: float | None
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_cached: int = 0  # of tokens_in, served from the provider's cache


async def charged(quote: Quote, send: Callable[[], Awaitable[Any]], used: Callable[[Any], Used]) -> Any:
    """Send one request inside the run's limit. Each try needs its own call."""
    if not (run := os.environ.get("YEGI_BUDGET_RUN")):
        return await send()
    most = quote.usd()
    charge = await _reserve(run, quote, most)
    try:
        reply = await send()
        paid = used(reply)
    except BaseException as exc:
        free = most == 0  # a rented model is paid by the hour: a lost reply costs nothing more
        await asyncio.shield(_close(charge, "released" if free or _not_billed(exc) else "uncertain", Used(0.0)))
        raise
    if paid.usd is None:  # the reply does not say what it used
        paid = Used(most, paid.tokens_in, paid.tokens_out, paid.tokens_cached)
    await asyncio.shield(_close(charge, "settled", paid))
    return reply


def _not_billed(exc: BaseException | None) -> bool:
    """The provider answered with an error, or was never reached. An error inside a
    streamed reply is neither: the answer had begun with status 200. Anthropic's
    client still raises a status error for it, so the status of the answer decides."""
    while exc is not None:
        status = getattr(getattr(exc, "response", None), "status_code", None) or getattr(exc, "status_code", None)
        if (isinstance(status, int) and status >= 400) or isinstance(
                exc, httpx.ConnectError | httpx.ConnectTimeout | httpx.PoolTimeout):
            return True
        exc = exc.__cause__
    return False


async def _reserve(run: str, quote: Quote, usd: float | None) -> int:
    args = {"r": run, "s": os.environ.get("YEGI_STAGE", ""), "t": quote.task, "p": quote.provider, "m": quote.model,
            "u": usd or 0.0, "x": usd, "h": os.environ.get("YEGI_BUDGET_HOLDER") or str(os.getpid())}
    try:
        while not supervised.stopping():
            if usd is None and (await _ledger.ask(_BUDGET, args))[0]["cap"] is not None:
                await _stop("price", f"The price of {quote.model} is not known, so it cannot be kept within the limit. Add it "
                                     "under `prices:` in the models.yaml of the run's folder, then resume.", quote.task)
            if rows := await _ledger.ask(_RESERVE, args):
                if not supervised.stopping():
                    return rows[0]["id"]
                await _close(rows[0]["id"], "released", Used(0.0))
                break
            b = (await _ledger.ask(_BUDGET, args))[0]
            if not b["fits_later"]:
                await _stop("budget", _over(b, args["u"], args["s"]), quote.task)
            with supervised.parked():
                await asyncio.sleep(0.25)  # room comes back as open requests are settled
    except LedgerGoneError as exc:
        await _stop("database", "The control database does not answer, so nothing more can be paid for. Start it, then "
                                "resume.", str(exc))
    with supervised.parked():  # the program is ending; nothing more is sent
        await asyncio.Event().wait()
    raise AssertionError("unreachable")


async def _stop(kind: str, message: str, detail: str) -> None:
    with supervised.parked():
        await supervised.stop_after_open_requests(kind, message, detail)


def _over(b: dict[str, Any], need: float, stage: str) -> str:
    if b["stage_full"]:
        said = (f"The step {stage} has used ${b['stage_used']:.2f} of its limit of ${b['stage_cap']:.2f} and its next request "
                f"can cost up to ${need:.2f}. Change ingestion.stage_limits_usd in the config.yaml of the run's folder, then resume.")
    else:
        said = (f"${b['spent']:.2f} of ${b['cap']:.2f} is spent and the next request can cost up to ${need:.2f}. Raise the limit "
                "with `ingest resume --max-cost-usd`, or cancel.")
    if b["uncertain"] > 0:
        said += (f" ${b['uncertain']:.2f} is held for requests whose reply never came; `ingest resolve` releases it if your "
                 "provider did not bill them.")
    return said


async def _close(charge: int, state: str, paid: Used) -> None:
    sql, args = (_UNCERTAIN, {"i": charge}) if state == "uncertain" else (
        _SETTLE, {"i": charge, "s": state, "u": paid.usd, "a": paid.tokens_in, "b": paid.tokens_out,
                   "c": paid.tokens_cached})
    for wait in (0, 1, 3, 10):
        await asyncio.sleep(wait)
        try:
            await _ledger.ask(sql, args)
            return
        except LedgerGoneError as exc:
            gone = exc
    # The reply must not be lost for this: the charge stays open and becomes uncertain.
    print(f"[budget] a charge could not be closed, the control database does not answer: {gone}", flush=True)


async def abandon(holder: str) -> None:
    """A program we started is gone: what it had open is uncertain."""
    if run := os.environ.get("YEGI_BUDGET_RUN"):
        await _ledger.ask("UPDATE control.charges SET " + OPEN_TO_UNCERTAIN +
                          " WHERE run_id = :r AND holder = :h AND state = 'reserved'", {"r": run, "h": holder})


_UNCERTAIN = "UPDATE control.charges SET state = 'uncertain', closed_at = now() WHERE id = :i AND state = 'reserved'"
# An open request with no reply may have been billed, unless it could cost nothing at
# all: a known price of $0 (a rented model, paid by the hour) is released. A NULL
# reservation is an unknown price, and stays uncertain.
OPEN_TO_UNCERTAIN = ("state = CASE WHEN reserved_usd = 0 THEN 'released' ELSE 'uncertain' END, "
                     "usd = CASE WHEN reserved_usd = 0 THEN 0 END, closed_at = now()")

# One statement each: the row lock on `budgets` is held only inside the server,
# and a waiting statement checks the limit again on the row it then gets.
_ROOM = ("(b.cap IS NULL OR b.spent + b.held + {u} <= b.cap + 1e-9) AND (b.stage_caps->>{s} IS NULL OR "
         "coalesce((b.stages->>{s})::float8, 0) + {u} <= (b.stage_caps->>{s})::float8 + 1e-9)").format(
    u="CAST(:u AS float8)", s="CAST(:s AS text)")

_RESERVE = f"""
WITH room AS (
  UPDATE control.budgets b SET held = b.held + CAST(:u AS float8),
    stages = b.stages || jsonb_build_object(CAST(:s AS text), coalesce((b.stages->>CAST(:s AS text))::float8, 0) + CAST(:u AS float8))
  WHERE b.run_id = :r AND {_ROOM} RETURNING b.run_id)
INSERT INTO control.charges (run_id, stage, task, provider, model, reserved_usd, holder)
SELECT run_id, CAST(:s AS text), :t, :p, :m, CAST(:x AS float8), :h FROM room RETURNING id"""

_SETTLE = """
WITH c AS (
  UPDATE control.charges SET state = :s, usd = CAST(:u AS float8), input_tokens = :a, output_tokens = :b, cached_tokens = :c,
    closed_at = now()
  WHERE id = :i AND state = 'reserved' RETURNING run_id, stage, coalesce(reserved_usd, 0) AS reserved_usd)
UPDATE control.budgets b SET held = greatest(0, b.held - c.reserved_usd), spent = b.spent + coalesce(CAST(:u AS float8), 0),
  stages = b.stages || jsonb_build_object(c.stage, coalesce((b.stages->>c.stage)::float8, 0) - c.reserved_usd + coalesce(CAST(:u AS float8), 0))
FROM c WHERE b.run_id = c.run_id"""

# `fits_later`: it would fit if every open request turned out to cost nothing.
_BUDGET = """
SELECT b.cap, b.spent, o.uncertain, (b.stage_caps->>CAST(:s AS text))::float8 AS stage_cap,
  coalesce((b.stages->>CAST(:s AS text))::float8, 0) AS stage_used,
  coalesce(coalesce((b.stages->>CAST(:s AS text))::float8, 0) - o.open_here + CAST(:u AS float8)
           > (b.stage_caps->>CAST(:s AS text))::float8 + 1e-9, false) AS stage_full,
  coalesce(b.spent + b.held - o.open_usd + CAST(:u AS float8) <= b.cap + 1e-9, true)
  AND coalesce(coalesce((b.stages->>CAST(:s AS text))::float8, 0) - o.open_here + CAST(:u AS float8)
               <= (b.stage_caps->>CAST(:s AS text))::float8 + 1e-9, true) AS fits_later
FROM control.budgets b, LATERAL (
  SELECT coalesce(sum(reserved_usd) FILTER (WHERE state = 'reserved'), 0) AS open_usd,
    coalesce(sum(reserved_usd) FILTER (WHERE state = 'reserved' AND stage = CAST(:s AS text)), 0) AS open_here,
    coalesce(sum(reserved_usd) FILTER (WHERE state = 'uncertain'), 0) AS uncertain
  FROM control.charges WHERE run_id = b.run_id AND state IN ('reserved', 'uncertain')) o
WHERE b.run_id = :r"""


class LedgerGoneError(Exception):
    """The control database does not answer."""


class _Ledger:
    """The control database, from a thread of its own: the commands start one
    event loop after the other, and a connection belongs to one loop."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.engine: Any = None
        self.lock = threading.Lock()

    async def ask(self, sql: str, args: dict[str, Any]) -> list[dict[str, Any]]:
        with self.lock:
            if self.loop is None:
                self.loop = asyncio.new_event_loop()
                threading.Thread(target=self.loop.run_forever, daemon=True).start()
        asked: Future[list[dict[str, Any]]] = asyncio.run_coroutine_threadsafe(self._run(sql, args), self.loop)
        try:
            return await asyncio.wrap_future(asked)
        except (OSError, TimeoutError, DBAPIError) as exc:
            if isinstance(exc, DBAPIError) and not exc.connection_invalidated and not isinstance(exc, InterfaceError):
                raise
            raise LedgerGoneError(str(exc)) from exc

    async def _run(self, sql: str, args: dict[str, Any]) -> list[dict[str, Any]]:
        if self.engine is None:
            from backend.app.db.engine import make_small_engine

            self.engine = make_small_engine(os.environ["CONTROL_DATABASE_URL"], size=2, overflow=0)
        statement = text(sql)
        named = {k: v for k, v in args.items() if k in statement.compile().params}
        async with self.engine.begin() as con:
            res = await con.execute(statement, named)
            return [dict(r) for r in res.mappings()] if res.returns_rows else []


_ledger = _Ledger()


async def models_used() -> dict[str, list[str]]:
    """Model -> the tasks it was asked for in this run, from the ledger: every
    request sent, also one without a complete reply, but not one the provider
    refused. Empty outside a run."""
    if not (run := os.environ.get("YEGI_BUDGET_RUN")):
        return {}
    out: dict[str, list[str]] = {}
    for r in await _ledger.ask("SELECT DISTINCT model, task FROM control.charges WHERE run_id = :r "
                               "AND state <> 'released' ORDER BY model, task", {"r": run}):
        out.setdefault(r["model"], []).append(r["task"])
    return out
