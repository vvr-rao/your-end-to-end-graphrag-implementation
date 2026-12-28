"""Async SQLAlchemy engine + session factory.

Built once per process. The engine is sized small for the Supabase
Session Pooler (`aws-*.pooler.supabase.com`), which already does its
own internal pooling to the backend Postgres -- we just need a few
client-side slots to avoid head-of-line blocking on long queries.
"""
from __future__ import annotations

from functools import lru_cache

from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from backend.app.core.config import get_settings

# Ceilings on a POOLED server only (`is_pooled_server`): a Supabase project has a
# finite client-connection budget shared by every process. A plain Postgres is
# bounded by its own max_connections, which the run's plan reads.
_MAX_POOL = 16

# Hard ceiling, including an explicit request. Past this a run is more likely
# to exhaust the project's connection budget than to go faster.
_ABS_MAX_POOL = 64

def is_pooled_server(dsn: str | None = None) -> bool:
    """A server behind a connection pooler with a client budget of its own:
    Supabase (session or transaction pooler), any host named `*pooler*`, port 6543
    (pgbouncer's usual), or `database.pooled: true` in config.yaml. Only there do
    `database.pool_size` / `max_overflow` pin the pool; on a plain Postgres (the
    compose one) the pool follows what the run asks for, and the plan sizes that
    from the server's own `max_connections`."""
    settings = get_settings()
    if (settings.app_config.get("database", {}) or {}).get("pooled") is True:
        return True
    try:
        url = make_url(str(dsn or settings.database_url))
    except Exception:
        return False
    host = (url.host or "").lower()
    return host.endswith((".supabase.co", ".supabase.com")) or "pooler" in host or url.port == 6543


def _pin() -> dict:
    """`database.pool_size` / `max_overflow` / `pool_timeout`, the pool size and
    overflow only on a pooled server."""
    cfg = dict(get_settings().app_config.get("database", {}) or {})
    if not is_pooled_server():
        cfg.pop("pool_size", None)
        cfg.pop("max_overflow", None)
    return cfg


# Raised by `set_pool_minimum` before the engine is built, so a caller that
# knows it will run N concurrent workers gets a pool that can serve them.
_pool_minimum: int = 0


def configured_pool_ceiling() -> int | None:
    """`pool_size + max_overflow` when `database.pool_size` is set explicitly.

    An explicit pool_size is the OPERATOR DECLARING THE SERVER'S LIMIT, so it
    is a hard ceiling that a concurrency request may not breach. Supabase free
    tier in session mode caps the whole project at 15 client connections;
    without this, `database.pool_size: 10` was silently overridden by
    `set_pool_minimum(64)` (which `_resolve_concurrency` calls for the config's
    own `concurrency.entity_extraction: 64`, with no CLI flag involved) and the
    engine opened a 64-connection pool -- reproducing the EMAXCONNSESSION
    failure the pin was added to prevent. Measured 2026-09-27.

    Returns None when pool_size is unset or the server is not pooled
    (`is_pooled_server`): a plain Postgres has no client budget beyond its own
    `max_connections`, which the plan reads.
    """
    cfg = _pin()
    if cfg.get("pool_size") in (None, ""):
        return None
    pool = int(cfg["pool_size"])
    overflow = int(cfg.get("max_overflow") or pool)
    return pool + overflow


def set_pool_minimum(n: int) -> bool:
    """Ask for a pool able to serve `n` concurrent workers.

    Returns True if the request will be honoured. Must be called BEFORE the
    engine is created -- `get_engine` is lru_cached, so once a pool exists its
    size is fixed for the process and the caller must reduce concurrency
    instead.

    Returns False when the request exceeds an explicit `database.pool_size`
    ceiling, so the caller reduces concurrency rather than the pool growing
    past what the server accepts.
    """
    global _pool_minimum
    if get_engine.cache_info().currsize:        # engine already built
        return False
    ceiling = configured_pool_ceiling()
    if ceiling is not None and int(n) > ceiling:
        # Do not raise the minimum: the pool must stay within the declared
        # ceiling, and the caller is told to cap its worker count instead.
        return False
    if ceiling is None and not is_pooled_server():
        # A plain Postgres: the server's max_connections is the bound (the plan
        # sizes the run from it), not a number of ours.
        _pool_minimum = max(_pool_minimum, int(n))
        return True
    _pool_minimum = max(_pool_minimum, min(int(n), _ABS_MAX_POOL))
    return int(n) <= _ABS_MAX_POOL


def _ssl_context_for(dsn: str):
    """Build an SSL context for the DSN if the host is Supabase. The
    pooler presents a self-signed-chain cert from the sandbox's
    perspective (we lack Supabase's root CA), so we skip cert
    verification while keeping TLS 1.3 encryption + cipher negotiation
    on. The same approach the user's other Supabase clients use."""
    import ssl as _ssl

    if not any(s in dsn for s in (".supabase.co", ".supabase.com")):
        return None
    ctx = _ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = _ssl.CERT_NONE
    return ctx


def _asyncpg_args(raw_dsn: str) -> tuple[str, dict]:
    """asyncpg doesn't accept libpq-style `sslmode`: strip it, and pass a real
    SSL context where the host needs one. `application_name` lets `cli ingest`
    tell this app's connections from other programs'."""
    dsn, _, query = raw_dsn.partition("?")
    params = [kv for kv in query.split("&") if kv and not kv.startswith(("sslmode=", "ssl="))]
    if params:
        dsn += "?" + "&".join(params)
    connect_args: dict = {"server_settings": {"application_name": "yegi"}}
    ssl_ctx = _ssl_context_for(dsn)
    if ssl_ctx is not None:
        connect_args["ssl"] = ssl_ctx
    return dsn, connect_args


def make_small_engine(raw_dsn: str, *, size: int = 4, overflow: int = 12) -> AsyncEngine:
    """A few connections, for the conversations and control databases."""
    dsn, connect_args = _asyncpg_args(raw_dsn)
    return create_async_engine(dsn, connect_args=connect_args, pool_size=size, max_overflow=overflow,
                               pool_pre_ping=True, pool_recycle=300)


def make_admin_engine(raw_dsn: str) -> AsyncEngine:
    """For statements about databases themselves, which cannot run from inside
    the database they are about, nor inside a transaction."""
    dsn, connect_args = _asyncpg_args(raw_dsn)
    return create_async_engine(make_url(dsn).set(database="postgres"), connect_args=connect_args,
                               isolation_level="AUTOCOMMIT", poolclass=NullPool)


@lru_cache(maxsize=1)
def get_conversation_engine() -> AsyncEngine:
    """Where conversations are saved: their own database when one is set."""
    settings = get_settings()
    dsn = settings.conversations_database_url
    return make_small_engine(dsn) if dsn and dsn != settings.database_url else get_engine()


@lru_cache(maxsize=1)
def get_engine() -> AsyncEngine:
    """Single shared engine for the whole process. The connection-string
    validator in core/config.py has already normalized the scheme to
    `postgresql+asyncpg://` and force-appended `sslmode=require` on
    Supabase hosts. We strip `sslmode` (libpq-only param) here and pass
    a real `ssl=` SSLContext via connect_args instead."""
    settings = get_settings()
    dsn, connect_args = _asyncpg_args(str(settings.database_url))

    # Pool sizing. The old fixed 4 + 4 was chosen for the API, where a request
    # holds a connection briefly. The batch CLI is the opposite: every worker
    # holds a session across several slow LLM calls, so with
    # `concurrency.entity_extraction: 64` against 8 slots, 36 of 62 chunks died
    # on `QueuePool limit of size 4 overflow 4 reached ... timeout 30.00`
    # (measured 2026-09-20). A 20-chunk smoke test passed clean, which is why
    # the mismatch stayed hidden.
    #
    # `database.pool_size` / `database.max_overflow` make it explicit, and the
    # default now follows the largest configured concurrency rather than a
    # constant -- capped, because a Supabase project has a finite client
    # budget and one runaway process should not consume it.
    _db_cfg = _pin()
    _pooled = is_pooled_server()
    _conc = (settings.app_config.get("concurrency", {}) or {})
    _want = max([4, *(int(v) for v in _conc.values()
                      if isinstance(v, (int, float)) and v)])
    _derived = min(_MAX_POOL, _want) if _pooled else _want
    _pool = int(_db_cfg.get("pool_size") or _derived)
    _overflow = int(_db_cfg.get("max_overflow") or _pool)
    # A caller that declared its worker count wins over the DERIVED default:
    # the pool exists to serve the work, not the other way round. But it does
    # NOT win over an explicit `database.pool_size`, which is the operator
    # declaring what the server accepts -- see `configured_pool_ceiling`.
    if _pool_minimum and (_pool + _overflow) < _pool_minimum:
        if _db_cfg.get("pool_size") in (None, ""):
            _pool = min(_ABS_MAX_POOL, _pool_minimum) if _pooled else _pool_minimum
            _overflow = 0
    return create_async_engine(
        dsn,
        connect_args=connect_args,
        pool_size=_pool,
        max_overflow=_overflow,
        pool_timeout=float(_db_cfg.get("pool_timeout") or 60),
        pool_pre_ping=True,           # quickly detect dropped pooler connections
        pool_recycle=300,             # recycle conns after 5 min idle
        echo=False,
        future=True,
    )


def pool_capacity() -> int:
    """Total connections this process may hold (pool + overflow).

    The CLI caps worker concurrency at this, because a worker holds its
    session across several slow LLM calls: more workers than connections does
    not go faster, it just queues until `pool_timeout` and then fails the
    chunk.
    """
    e = get_engine()
    return int(e.pool.size()) + int(getattr(e.pool, "_max_overflow", 0) or 0)


@lru_cache(maxsize=1)
def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """Factory for AsyncSession; one per request / per CLI invocation."""
    return async_sessionmaker(
        get_engine(),
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


@lru_cache(maxsize=1)
def get_conversation_sessionmaker() -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_conversation_engine(), class_=AsyncSession, expire_on_commit=False, autoflush=False)


def reset_engine_cache() -> None:
    """Clear the engine + sessionmaker caches so the next get_engine()
    builds a fresh engine bound to the current event loop.

    Use this BETWEEN asyncio.run() boundaries (e.g. multi-step CLI
    commands that interleave Alembic with async ops). DOES NOT await
    engine.dispose() -- the old engine's loop is already closed at
    that point, and trying to await on it raises 'Event loop is
    closed'. Underlying asyncpg connections leak briefly but the
    Supabase pooler reclaims them via idle timeout."""
    for cached in (get_engine, get_sessionmaker, get_conversation_engine, get_conversation_sessionmaker):
        cached.cache_clear()


async def dispose_engine() -> None:
    """Tear down the global engine cleanly (test fixtures + graceful
    shutdown WITHIN the same event loop). For CLI use that crosses
    loop boundaries, call `reset_engine_cache()` instead."""
    for cached in (get_engine, get_conversation_engine):
        if cached.cache_info().currsize > 0:
            await cached().dispose()
    reset_engine_cache()
