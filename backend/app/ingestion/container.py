"""Entry point of the INGESTION image.

* No arguments: the ingestion service (backend/app/ingestion/service.py).
* A program first (`python`, `sh`, ...): that program, so the helper scripts run
  inside the container: `docker compose run --rm ingestion python scripts/deploy_smoke.py`.
* Anything else is the CLI: `docker compose run --rm ingestion diagnose`,
  `... ingest start ...`.
"""
from __future__ import annotations

import os
import sys

PROGRAMS = frozenset({"python", "python3", "sh", "bash"})


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] in PROGRAMS:
        os.execvp(args[0], args)  # replaces this process; raises OSError if it cannot
        return 127
    if args:
        from backend.app.cli.main import main as cli

        return cli(args)
    import uvicorn

    uvicorn.run("backend.app.ingestion.service:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8100")),
                proxy_headers=False, access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
