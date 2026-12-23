"""Entry point of the INGESTION image. With arguments it is the CLI
(`docker compose run --rm ingestion diagnose`, `... ingest start ...`);
without, it runs the ingestion service (backend/app/ingestion/service.py)."""
from __future__ import annotations

import os
import sys


def main() -> int:
    if len(sys.argv) > 1:
        from backend.app.cli.main import main as cli

        return cli(sys.argv[1:])
    import uvicorn

    uvicorn.run("backend.app.ingestion.service:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8100")),
                proxy_headers=False, access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
