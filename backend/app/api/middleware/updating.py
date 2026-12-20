"""Answers 503 with a retry time while the graph is being replaced."""
from __future__ import annotations

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from backend.app.api.middleware.auth import _PUBLIC_PATHS
from backend.app.services.chat_pause import GraphUpdating, answering


class GraphUpdatingMiddleware:
    """Every route that reads the graph. An MCP tool call reaches the same routes
    through the app, so agents get the same reply."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not _reads_graph(scope["method"], scope["path"]):
            await self.app(scope, receive, send)
            return
        try:
            async with answering():
                await self.app(scope, receive, send)
        except GraphUpdating as busy:
            reply = JSONResponse(
                {"detail": f"{busy} Try again in {busy.retry_after} seconds.", "status": "updating",
                 "retry_after_seconds": busy.retry_after},
                status_code=503, headers={"Retry-After": str(busy.retry_after)})
            await reply(scope, receive, send)


def _reads_graph(method: str, path: str) -> bool:
    if method == "OPTIONS" or path in _PUBLIC_PATHS or path.startswith(("/docs", "/mcp")):
        return False
    # Reading and starting conversations needs only their own database; a new
    # turn needs the graph.
    return not path.startswith(("/conversations", "/retrieval_runs")) or path.endswith("/turns")
