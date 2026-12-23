"""The compose `migrate` service: brings the schema up to date, then gives
conversations their own database, but only on the compose `postgres`.

When DATABASE_URL points to another server (YEGI_DATABASE_URL in .env, e.g.
Supabase), nothing is written to it unless YEGI_MIGRATE_EXTERNAL=yes: a schema
change there should be a decision, not a side effect of `docker compose up`.

    python -m backend.app.db.compose_migrate
"""
from __future__ import annotations

import os
import subprocess
import sys
from urllib.parse import urlsplit

COMPOSE_HOST = "postgres"  # the compose service name


def host_of(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def plan(env: dict[str, str]) -> tuple[bool, str]:
    """(run the migration?, what to say)."""
    host = host_of(env.get("DATABASE_URL", ""))
    if host == COMPOSE_HOST:
        return True, "Bringing the compose database up to date."
    if env.get("YEGI_MIGRATE_EXTERNAL", "").strip().lower() == "yes":
        return True, f"DATABASE_URL points to {host or 'another server'}; YEGI_MIGRATE_EXTERNAL=yes, so it is migrated."
    return False, (f"DATABASE_URL points to {host or 'a server other than the compose postgres'}, not the compose "
                   "postgres: db-migrate and conversation setup skipped, nothing written there. To migrate it, set "
                   "YEGI_MIGRATE_EXTERNAL=yes in .env and run: docker compose run --rm migrate")


def main() -> int:
    run, message = plan(dict(os.environ))
    print(f"[migrate] {message}", flush=True)
    if not run:
        return 0
    for step in (["db-migrate"], ["conversation", "setup"]):
        code = subprocess.call([sys.executable, "-m", "backend.app.cli", *step])
        if code:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
