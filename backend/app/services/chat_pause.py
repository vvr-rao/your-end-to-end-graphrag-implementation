"""Pausing CHAT while its graph database is copied or replaced.

Both sides meet in the conversations database, which is never replaced:

* CHAT holds a shared advisory lock for as long as it answers a request.
* `cli ingest` marks the graph as updating, so new requests are told when to
  retry, then waits for the lock, so answers being written finish first.

Postgres drops the lock by itself when either side dies. A pause also ends by
itself after `expires_after` seconds, because the live graph is never changed
during one. Without a separate conversations database nothing is ever paused.
"""
from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from backend.app.core.config import get_settings
from backend.app.db.engine import get_conversation_engine, get_engine

log = logging.getLogger(__name__)

LOCK = 2_041_127_018

_STATUS = text("SELECT updating AND coalesce(expires_at > now(), true), reason, retry_after_seconds "
               "FROM graphrag.chat_status WHERE id = 1")


class GraphUpdating(Exception):
    """Not an error: the graph is being replaced. Ask again after `retry_after` seconds."""

    def __init__(self, reason: str | None, retry_after: int) -> None:
        self.retry_after = retry_after
        super().__init__(reason or "The knowledge graph is being updated.")


# The graph schema CHAT's connections last read. A publish to a server switches
# schemas, not databases (ingestion/server_publish.py): the new `graphrag` is
# another schema with the same name, so open connections and their prepared
# statements are dropped when it changes.
_graph_schema: int | None = None
_IDENTITY = text("SELECT CAST(to_regnamespace('graphrag') AS oid), to_regclass('graphrag.chat_status') IS NOT NULL")


async def check_graph_identity() -> None:
    """On a server (no separate conversations database): a new graph since the
    last request resets CHAT's connections; a paused one (replace in place) is
    told to retry."""
    global _graph_schema
    engine = get_engine()
    async with engine.connect() as con:
        schema, has_status = (await con.execute(_IDENTITY)).one()
        status = (await con.execute(_STATUS)).one() if has_status else None
        await con.rollback()
    if _graph_schema is not None and schema != _graph_schema:
        log.warning("the graph was replaced on the server: CHAT's database connections are renewed")
        await engine.dispose()
        from backend.app.db import embedding_guard
        embedding_guard._verified.clear()  # checked again against the new graph
        for reset in _ON_NEW_GRAPH:
            reset()
    _graph_schema = schema
    if status and status[0]:
        raise GraphUpdating(status[1], status[2])


_ON_NEW_GRAPH: list = []  # cache resets run when the graph changes under CHAT


def on_new_graph(reset) -> None:  # type: ignore[no-untyped-def]
    _ON_NEW_GRAPH.append(reset)


def shares_graph_database() -> bool:
    """Conversations in the graph's own database (Render + Supabase): a publish
    switches the graph under CHAT, so each question checks the graph's identity."""
    s = get_settings()
    return not s.conversations_database_url or s.conversations_database_url == s.database_url


@asynccontextmanager
async def answering() -> AsyncIterator[None]:
    """Hold off a replacement of the graph while a request reads it."""
    if shares_graph_database():
        try:
            await check_graph_identity()
        except GraphUpdating:
            raise
        except Exception as exc:  # unreachable database: the request reports it itself
            log.error("the graph database did not answer: %s", type(exc).__name__)
        yield
        return
    con, got = None, False
    try:
        try:
            con = await get_conversation_engine().connect()
            # The lock first, then the status: the other side marks the graph as
            # updating before it waits for the lock.
            got = (await con.execute(text("SELECT pg_try_advisory_lock_shared(:k)"), {"k": LOCK})).scalar_one()
            updating, reason, retry_after = (await con.execute(_STATUS)).one()
            await con.commit()
        except Exception as exc:
            # Missing or unreachable: `cli ingest` cannot pause anything there
            # either. The question can still be answered; it will not be saved.
            log.error("the conversations database did not answer: %s", type(exc).__name__)
        else:
            if updating or not got:
                raise GraphUpdating(reason, retry_after)
        yield
    finally:
        if con is not None:
            await _let_go(con, got)


async def _let_go(con: AsyncConnection, got: bool) -> None:
    """The answer was sent already, so nothing here may fail the request."""
    try:
        if got:
            await con.rollback()
            await con.execute(text("SELECT pg_advisory_unlock_shared(:k)"), {"k": LOCK})
        await con.close()
    except Exception as exc:
        log.warning("the conversations database went away: %s", type(exc).__name__)
        with suppress(Exception):
            await con.invalidate()
            await con.close()


async def require_ready() -> None:
    """Raises if CHAT could not be paused. `answering` lets questions through in
    that case; a run that replaces the graph must not start."""
    async with get_conversation_engine().connect() as con:
        (await con.execute(_STATUS)).one()


async def set_status(updating: bool, reason: str | None = None, *, expires_after: int | None = None) -> None:
    async with get_conversation_engine().begin() as con:
        await con.execute(text(
            "UPDATE graphrag.chat_status SET updating = :u, reason = :r, changed_at = now(), "
            "expires_at = now() + make_interval(secs => CAST(:s AS double precision)) WHERE id = 1"),
            {"u": updating, "r": reason, "s": expires_after})


@asynccontextmanager
async def pause_chat(reason: str, *, wait_seconds: int, expires_after: int) -> AsyncIterator[None]:
    """New questions are told to retry; waits up to `wait_seconds` for answers
    being written. Raises TimeoutError, with CHAT running again, if one takes
    longer."""
    await set_status(True, reason, expires_after=wait_seconds + expires_after)
    try:
        async with get_conversation_engine().connect() as con:
            await con.execute(text(f"SET lock_timeout = '{int(wait_seconds)}s'"))
            try:
                await con.execute(text("SELECT pg_advisory_lock(:k)"), {"k": LOCK})
            except Exception as exc:
                if "lock timeout" in str(exc):
                    raise TimeoutError(f"CHAT was still answering after {wait_seconds} s") from exc
                raise
            try:
                await con.commit()
                yield
            finally:
                await con.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": LOCK})
                await con.execute(text("RESET lock_timeout"))
                await con.commit()
    finally:
        await set_status(False)
