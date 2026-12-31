"""The INGESTION container's own web service: separate from CHAT
(backend/app/main.py), whose every route becomes an MCP tool, so nothing here
can be reached through CHAT or MCP. Published on 127.0.0.1 only
(docker-compose.yml).

    GET /health    no token: the service is up (Docker's health check)
    GET /diagnose  the `diagnose` report as JSON (read-only)
    the UI's INGESTION routes: backend/app/ingestion/api.py

Everything but /health needs the shared bearer token, compared in constant time.
CORS is the outermost layer, so a refused token still carries the headers the
browser needs to show "wrong token" instead of "Failed to fetch".
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from backend.app.api.middleware.auth import guarded
from backend.app.core import token_check
from backend.app.core.config import get_settings
from backend.app.core.logs import show_logs
from backend.app.ingestion.api import clean_upload_parts, router


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    level = show_logs(get_settings().log_level)
    if token_check.stop_if_weak(get_settings().bearer_token, "INGESTION"):
        yield
        return
    logging.getLogger(__name__).info("INGESTION started (log level %s)", level)
    clean_upload_parts()  # what uploads cut off by a stop or a crash left
    yield


app = FastAPI(title="YEGI ingestion", docs_url=None, redoc_url=None, openapi_url=None, lifespan=_lifespan)


class _Token(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if request.method == "OPTIONS" or request.url.path == "/health":
            return await call_next(request)
        return await guarded(request, call_next, "ingestion")


app.add_middleware(_Token)
app.add_middleware(token_check.NotStartedMiddleware, who="INGESTION")
app.add_middleware(CORSMiddleware, allow_origins=get_settings().frontend_origins, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "ingestion", **token_check.stack()}


@app.get("/diagnose")
async def diagnose() -> JSONResponse:
    from backend.app.ingestion.diagnose import collect

    report = await run_in_threadpool(collect)  # it runs its own event loop for the database checks
    return JSONResponse({"failed": report.failed,
                         "checks": [{"status": s, "what": w, "detail": d} for s, w, d in report.rows]})
