"""Is the database as new as this program? CHAT checks at startup and keeps
answering either way; what it cannot do is logged and said in the answer."""
from __future__ import annotations

import asyncio
import logging
import re
from functools import lru_cache
from pathlib import Path

from sqlalchemy import text

from backend.app.core.config import get_settings
from backend.app.db.local_schema import CONVERSATIONS
from backend.app.db.session import conversation_scope, session_scope

log = logging.getLogger(__name__)

OK, BEHIND, UNREACHABLE, UNCHECKED = "ok", "behind", "unreachable", "unchecked"
_MIGRATIONS = Path(__file__).resolve().parents[1] / "db" / "migrations"


class _Last:
    """What the latest check found. /health shows `status` without asking the database."""
    status = UNCHECKED
    message: str | None = None


def last_status() -> str:
    return _Last.status


@lru_cache(maxsize=1)
def _revisions() -> list[str]:
    """Every migration this program has, oldest first."""
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    config = Config()
    config.set_main_option("script_location", str(_MIGRATIONS).replace("%", "%%"))
    return [r.revision for r in ScriptDirectory.from_config(config).walk_revisions()][::-1]


async def check_schema() -> str:
    """Compare, log what is wrong and remember it. Never raises."""
    try:
        status, message = await asyncio.wait_for(_compare(), 10)
    except Exception as exc:
        status, message = UNREACHABLE, f"The database could not be checked ({brief(exc)})."
    if status != OK and message != _Last.message:
        log.error("DATABASE CHECK: %s", message)
    elif status == OK and _Last.status not in (OK, UNCHECKED):
        log.warning("DATABASE CHECK: the database is up to date now.")
    _Last.status, _Last.message = status, message
    return status


async def _compare() -> tuple[str, str | None]:
    known = _revisions()
    async with session_scope() as s:
        found = None
        if (await s.execute(text("SELECT to_regclass('graphrag.alembic_version') IS NOT NULL"))).scalar_one():
            found = (await s.execute(text("SELECT version_num FROM graphrag.alembic_version LIMIT 1"))).scalar()
    if found is None:
        return BEHIND, "The graph database has no tables yet. Run: uv run python -m backend.app.cli db-migrate"
    if found not in known:
        log.warning("DATABASE CHECK: revision %s is unknown to this program, which is probably older.", found)
    elif found != known[-1]:
        return BEHIND, (
            f"The graph database is at revision {found}; this program needs {known[-1]}. Questions are still answered "
            "where possible, but answers may not be saved. Back up the database, then run: "
            "uv run python -m backend.app.cli db-migrate")
    if get_settings().conversations_database_url:
        async with conversation_scope() as s:
            steps = 0
            if (await s.execute(text("SELECT to_regclass('graphrag.schema_steps') IS NOT NULL"))).scalar_one():
                steps = (await s.execute(text("SELECT coalesce(max(step), 0) FROM graphrag.schema_steps"))).scalar_one()
        if steps < len(CONVERSATIONS):
            return BEHIND, ("The conversations database is not set up for this program, so answers are not saved. Run: "
                            "uv run python -m backend.app.cli conversation setup")
    return OK, None


async def not_saved(exc: Exception, what: str) -> str:
    """Log why an answer was not saved; returns the sentence shown with the answer."""
    log.error("%s: %s", what, brief(exc))
    status = await check_schema()
    if status == BEHIND:
        return f"{what}: the database needs an update. The server log says how."
    return f"{what}: the database refused it. The server log has the reason."


async def saved_again() -> None:
    """After a successful save: notice that the database was updated meanwhile."""
    if _Last.status not in (OK, UNCHECKED):
        await check_schema()


def brief(exc: BaseException) -> str:
    """One line without the statement's values, which hold the answer's text."""
    cause = getattr(exc, "orig", None) or exc
    first = (str(cause).splitlines() or [""])[0]
    return f"{type(exc).__name__}: " + re.sub(r"^<class '[^']*'>: ", "", first)[:300]
