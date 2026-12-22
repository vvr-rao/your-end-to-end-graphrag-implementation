"""The INGESTION container's own web service: separate from CHAT
(backend/app/main.py), whose every route becomes an MCP tool, so nothing here
can be reached through CHAT or MCP. Published on 127.0.0.1 only
(docker-compose.yml). The UI's ingestion routes come in M7; for now:

    GET /health    no token: the service is up (Docker's health check)
    GET /diagnose  bearer token: the `diagnose` report as JSON (read-only)
"""
from __future__ import annotations

import secrets

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from backend.app.core.config import get_settings

app = FastAPI(title="YEGI ingestion", docs_url=None, redoc_url=None, openapi_url=None)


def _authorised(request: Request) -> bool:
    scheme, _, token = (request.headers.get("Authorization") or "").partition(" ")
    expected = get_settings().bearer_token
    return scheme.lower() == "bearer" and bool(expected) and secrets.compare_digest(token.strip(), expected)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "ingestion"}


@app.get("/diagnose")
async def diagnose(request: Request) -> JSONResponse:
    if not _authorised(request):
        return JSONResponse({"detail": "Missing or invalid bearer token."}, status_code=401,
                            headers={"WWW-Authenticate": 'Bearer realm="ingestion"'})
    from backend.app.ingestion.diagnose import collect

    report = await run_in_threadpool(collect)  # it runs its own event loop for the database checks
    return JSONResponse({"failed": report.failed,
                         "checks": [{"status": s, "what": w, "detail": d} for s, w, d in report.rows]})
