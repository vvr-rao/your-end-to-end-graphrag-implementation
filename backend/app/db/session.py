"""Async session helpers + FastAPI dependency.

Two ways to obtain a session:

  1. As a FastAPI dependency: `session: AsyncSession = Depends(get_session)`.
  2. As a context manager in service / CLI code:
     `async with session_scope() as session: ...`

Both go through the same factory; the context manager wraps in a
transaction with auto-rollback on exception.
"""
from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.engine import get_conversation_sessionmaker, get_sessionmaker


async def get_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency: yields a session, commits if the handler
    succeeds, rolls back on any exception."""
    async with get_sessionmaker()() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


def session_scope() -> AbstractAsyncContextManager[AsyncSession]:
    """Service / CLI context manager. Same commit-on-success +
    rollback-on-exception contract as the FastAPI dependency."""
    return _scope(get_sessionmaker())


def conversation_scope() -> AbstractAsyncContextManager[AsyncSession]:
    """The same for saved conversations, which may live in their own database."""
    return _scope(get_conversation_sessionmaker())


@asynccontextmanager
async def _scope(make_session: Callable[[], AsyncSession]) -> AsyncIterator[AsyncSession]:
    async with make_session() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
