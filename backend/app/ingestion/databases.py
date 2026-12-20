"""The working copy of the graph, and switching CHAT to it.

CHAT keeps answering from the live database while a run writes to a copy. When
the copy is complete and checked, both are renamed in one transaction, so the
address in .env never changes. CHAT pauses for the copy and for the switch, not
for the run in between. The replaced database is kept for `ingest rollback`.

Every database made here has the run's id in its name; nothing else is dropped.
"""
from __future__ import annotations

import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncConnection

from backend.app.db.engine import make_admin_engine, make_small_engine
from backend.app.db.local_schema import quoted
from backend.app.ingestion.control import IngestError

APP = "yegi"  # application_name of this app's connections


def name_of(dsn: str) -> str:
    return make_url(dsn).database or ""


def with_name(dsn: str, name: str) -> str:
    return make_url(dsn).set(database=name).render_as_string(hide_password=False)


async def same_database(a: str, b: str) -> bool:
    """Whether two addresses lead to one database. Names do not tell: every
    Supabase project calls its database `postgres`, and one database can have
    several addresses. An advisory lock exists only inside its database."""
    key = secrets.randbits(62)
    async with connect(a) as one, connect(b) as two:
        await one.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": key})
        return not (await two.execute(text("SELECT pg_try_advisory_xact_lock(:k)"), {"k": key})).scalar_one()


def names(live: str, run_id: str) -> dict[str, str]:
    out = {"work": f"{live}_work_{run_id}", "smoke": f"{live}_test_{run_id}", "previous": f"{live}_before_{run_id}"}
    if max(map(len, out.values())) > 63:
        raise IngestError(f"The database name {live} is too long: a run adds up to 24 characters and Postgres allows 63.")
    return out


def undone_name(live: str, run_id: str) -> str:
    return f"{live}_undone_{run_id}"


@asynccontextmanager
async def admin(dsn: str) -> AsyncIterator[AsyncConnection]:
    engine = make_admin_engine(dsn)
    try:
        async with engine.connect() as con:
            yield con
    finally:
        await engine.dispose()


@asynccontextmanager
async def connect(dsn: str) -> AsyncIterator[AsyncConnection]:
    engine = make_small_engine(dsn)
    try:
        async with engine.connect() as con:
            yield con
    finally:
        await engine.dispose()


async def cannot_copy(dsn: str) -> str | None:
    """Why this server's databases cannot be copied and renamed, or None."""
    url = make_url(dsn)
    if (url.host or "").endswith((".supabase.co", ".supabase.com")):
        return "Supabase gives each project one fixed database"
    if url.database == "postgres":
        return "the server's own database 'postgres' cannot be renamed"
    try:
        async with admin(dsn) as con:
            allowed = (await con.execute(text(
                "SELECT r.rolsuper OR (r.rolcreatedb AND pg_has_role(d.datdba, 'MEMBER')) FROM pg_roles r, pg_database d "
                "WHERE r.rolname = current_user AND d.datname = :n"), {"n": url.database})).scalar_one_or_none()
    except Exception as exc:
        return f"its 'postgres' database cannot be opened ({type(exc).__name__})"
    if allowed is None:
        return f"there is no database {url.database}"
    return None if allowed else "this user may not create databases, or does not own this one"


async def exists(con: AsyncConnection, name: str) -> bool:
    return (await con.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": name})).first() is not None


async def size_of(dsn: str) -> int:
    async with admin(dsn) as con:
        return (await con.execute(text("SELECT pg_database_size(CAST(:n AS text))"), {"n": name_of(dsn)})).scalar_one()


async def _disconnect(con: AsyncConnection, name: str) -> None:
    """A database can be copied or renamed only while nobody uses it. This app's
    own connections are idle by now and open again by themselves."""
    await con.execute(text("SELECT pg_terminate_backend(pid, 5000) FROM pg_stat_activity WHERE datname = :n "
                           "AND application_name = :a AND pid <> pg_backend_pid()"), {"n": name, "a": APP})
    others = (await con.execute(text(
        "SELECT DISTINCT coalesce(nullif(application_name, ''), usename, 'unknown') FROM pg_stat_activity "
        "WHERE datname = :n AND pid <> pg_backend_pid() ORDER BY 1"), {"n": name})).scalars().all()
    if others:
        raise IngestError(f"Other programs are connected to the database {name}: {', '.join(others)}. "
                          "Close them, then resume.")


async def copy(dsn: str, target: str) -> None:
    """Make `target` a complete copy. CHAT must be paused. A copy that was cut
    off is started again: only the caller's record says one is complete."""
    live = name_of(dsn)
    async with admin(dsn) as con:
        await drop(con, target)
        await _disconnect(con, live)
        await con.execute(text(f"CREATE DATABASE {quoted(target)} TEMPLATE {quoted(live)}"))


async def create_empty(dsn: str, target: str) -> None:
    async with admin(dsn) as con:
        await drop(con, target)
        await con.execute(text(f"CREATE DATABASE {quoted(target)}"))


async def drop(con: AsyncConnection, name: str) -> None:
    if await exists(con, name):
        await _disconnect(con, name)
        await con.execute(text(f"DROP DATABASE {quoted(name)}"))


async def switch(dsn: str, work: str, previous: str) -> None:
    """`work` becomes the live database and the live one `previous`: both or
    neither. CHAT must be paused. Safe to repeat after an interruption."""
    live = name_of(dsn)
    async with admin(dsn) as con:
        if not await exists(con, work) and await exists(con, previous):
            return  # done already
        await _disconnect(con, live)
        await _disconnect(con, work)
        # One message with several statements: Postgres runs it as one transaction.
        raw = await con.get_raw_connection()
        await raw.driver_connection.execute(
            f"ALTER DATABASE {quoted(live)} RENAME TO {quoted(previous)};"
            f"ALTER DATABASE {quoted(work)} RENAME TO {quoted(live)}")


async def fingerprint(dsn: str) -> dict[str, Any]:
    """Changes when documents, the ontology or tables are changed by any command."""
    async with connect(dsn) as con:
        if not (await con.execute(text("SELECT to_regclass('graphrag.documents') IS NOT NULL"))).scalar_one():
            return {}
        row = (await con.execute(text("""
            SELECT (SELECT current_value FROM graphrag.graph_version_state WHERE id = 1) AS version,
                   (SELECT count(*) FROM graphrag.documents WHERE status = 'ACTIVE') AS documents,
                   (SELECT count(*) FROM graphrag.chunks) AS chunks,
                   (SELECT count(*) FROM graphrag.entities) AS entities,
                   (SELECT count(*) FROM graphrag.ontology_classes) AS ontology_classes,
                   (SELECT count(*) FROM graphrag.intelligence_artifacts) AS artifacts,
                   (SELECT count(*) FROM graphrag.graph_relationships) AS relationships"""))).mappings().one()
        return dict(row)


_BROKEN = {
    "documents without text": "SELECT count(*) FROM graphrag.documents d WHERE d.status = 'ACTIVE' "
                              "AND NOT EXISTS (SELECT 1 FROM graphrag.chunks c WHERE c.document_id = d.id)",
    "text without a search vector": "SELECT count(*) FROM graphrag.chunks WHERE embedding IS NULL",
    "relationships of entities that do not exist":
        "SELECT count(*) FROM graphrag.graph_relationships r WHERE "
        "(r.source_node_type = 'entity' AND NOT EXISTS (SELECT 1 FROM graphrag.entities e WHERE e.id = r.source_node_id)) "
        "OR (r.target_node_type = 'entity' AND NOT EXISTS (SELECT 1 FROM graphrag.entities e WHERE e.id = r.target_node_id))",
    "entities whose class does not exist":
        "SELECT count(*) FROM graphrag.entities e WHERE e.class_id IS NOT NULL "
        "AND NOT EXISTS (SELECT 1 FROM graphrag.ontology_classes c WHERE c.id = e.class_id)",
}


async def broken(dsn: str) -> list[str]:
    """What makes a graph unfit to publish. Empty when it is complete."""
    async with connect(dsn) as con:
        out = []
        for what, sql in _BROKEN.items():
            if n := (await con.execute(text(sql))).scalar_one():
                out.append(f"{n} {what}")
        return out
