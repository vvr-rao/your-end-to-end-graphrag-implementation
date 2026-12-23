#!/usr/bin/env python3
"""Bring up the local docker-compose Postgres and wait until it's healthy.
Only used on the "local database" path. It is Postgres 17 (docker-compose.yml);
a database made before M6 on Postgres 16 is copied over once with
`docker compose --profile upgrade run --rm pg-upgrade` (see README).

    uv run python scripts/db_up.py

Docker itself is cross-platform; this just replaces the bash polling.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _skillutil import ROOT  # noqa: E402

SERVICE = "postgres"


def main() -> int:
    print(f"[db-up] docker compose up -d --wait {SERVICE}")
    # --wait returns once the health check passes (or fails), so no polling here.
    up = subprocess.run(["docker", "compose", "up", "-d", "--wait", "--wait-timeout", "120", SERVICE], cwd=str(ROOT))
    if up.returncode != 0:
        print("[db-up] Postgres did not start: is Docker running? `docker compose logs postgres` shows why.",
              file=sys.stderr)
        return up.returncode
    print("[db-up] Postgres is healthy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
