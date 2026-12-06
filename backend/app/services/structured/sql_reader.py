"""Read-only SQL for the structured-data build steps, with few round trips.

The table analysis and the stored-query tests send thousands of small
queries. A session per query costs BEGIN, three ``SET`` statements and a
ROLLBACK besides the query itself -- about 7 round trips, ~1.5 s against a
cloud database 230 ms away (the 5-table pharma subset sends ~17,600
statements: over an hour from a laptop to Supabase).

Inside :func:`reading` a task keeps ONE transaction open and sends only the
query; its settings go in one statement, once. A query that fails marks the
transaction for rollback and the next query sets up again, so one bad query
never poisons the rest. Outside :func:`reading` each query gets a one-shot
transaction with the same settings (one statement instead of three).

Concurrent tasks each open their own :func:`reading` block (the reader lives
in a context variable, which asyncio copies per task), so each holds its own
pooled connection: bound the number of tasks by the pool
(:func:`sql_concurrency`).
"""
from __future__ import annotations

import contextvars
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from sqlalchemy import text as sql_text

_current: contextvars.ContextVar["_Reader | None"] = contextvars.ContextVar("structured_sql_reader", default=None)

async def _setup(session, timeout_ms: int, *, read_only: bool, search_path: str | None) -> None:
    """All settings in ONE statement, local to the transaction. Switching a
    transaction to read-only is allowed at any point (only read-write must
    come first); ``search_path=None`` keeps the session's path."""
    parts, binds = ["set_config('statement_timeout', :timeout, true)"], {"timeout": str(int(timeout_ms))}
    if search_path:
        parts.append("set_config('search_path', :search_path, true)")
        binds["search_path"] = search_path
    if read_only:
        parts.append("set_config('transaction_read_only', 'on', true)")
    await session.execute(sql_text("SELECT " + ", ".join(parts)), binds)


class ReadSession:
    """What a caller gets inside :func:`read_session`: ``execute`` like a
    session's, but a failure marks the reader so the next query starts a
    clean transaction (the caller may catch and continue)."""

    def __init__(self, session, reader: "_Reader | None") -> None:
        self._session = session
        self._reader = reader

    async def execute(self, sql: Any, binds: dict | None = None):
        try:
            return await self._session.execute(sql_text(sql) if isinstance(sql, str) else sql, binds or {})
        except BaseException:
            if self._reader is not None:
                self._reader.failed = True
            raise


class _Reader:
    def __init__(self, session=None, *, read_only: bool = True, search_path: str | None = "graphrag") -> None:
        self._owned = session is None
        self.session = session
        self.read_only = read_only
        self.search_path = search_path
        self.timeout: int | None = None
        self.failed = False

    async def ready(self, timeout_ms: int):
        if self.session is None:
            from backend.app.db.engine import get_sessionmaker

            self.session = get_sessionmaker()()
        if self.failed:
            await self.session.rollback()
            self.failed = False
            self.timeout = None
        if self.timeout != int(timeout_ms) or not self.session.in_transaction():
            await _setup(self.session, timeout_ms, read_only=self.read_only, search_path=self.search_path)
            self.timeout = int(timeout_ms)
        return ReadSession(self.session, self)

    async def close(self) -> None:
        if self.session is None:
            return
        if self._owned:
            try:
                await self.session.rollback()
            finally:
                await self.session.close()
        elif self.failed:
            await self.session.rollback()


@asynccontextmanager
async def reading(session=None, *, read_only: bool = True,
                  search_path: str | None = "graphrag") -> AsyncIterator[None]:
    """Run the block's structured reads on one transaction. ``session`` = use
    the caller's session (it must hold no pending writes: a failed query rolls
    it back) instead of a pooled connection of its own."""
    reader = _Reader(session, read_only=read_only, search_path=search_path)
    token = _current.set(reader)
    try:
        yield
    finally:
        _current.reset(token)
        await reader.close()


@asynccontextmanager
async def read_session(timeout_ms: int) -> AsyncIterator[ReadSession]:
    """A session ready for read-only queries with ``timeout_ms``: the active
    reader's (see :func:`reading`) or a one-shot transaction."""
    reader = _current.get()
    if reader is not None:
        yield await reader.ready(timeout_ms)
        return
    from backend.app.db.engine import get_sessionmaker

    async with get_sessionmaker()() as s:
        try:
            await _setup(s, timeout_ms, read_only=True, search_path="graphrag")
            yield ReadSession(s, None)
        finally:
            await s.rollback()


def sql_concurrency() -> int:
    """How many structured SQL tasks run at once: ``concurrency.table_sql``
    (default 8), never more than the database pool minus two connections
    for everything else."""
    from backend.app.core.config import get_settings
    from backend.app.db.engine import configured_pool_ceiling

    try:
        want = int(((get_settings().app_config or {}).get("concurrency") or {}).get("table_sql") or 8)
    except (TypeError, ValueError):
        want = 8
    ceiling = configured_pool_ceiling()
    if ceiling:
        want = min(want, max(1, ceiling - 2))
    return max(1, want)
