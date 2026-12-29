"""Bearer-token auth middleware.

Single shared token from `settings.bearer_token`. Every request needs
an `Authorization: Bearer <token>` header except the paths in
`_PUBLIC_PATHS`.

Real per-user auth is deferred (single-tenant per spec).
"""
from __future__ import annotations

import secrets

from fastapi import Request, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response

from backend.app.core.config import get_settings
from backend.app.core.token_check import FailureLimiter, client_address

# Wrong tokens per address, on a server only (ENV=production).
LIMITER = FailureLimiter()


_PUBLIC_PATHS: frozenset[str] = frozenset({
    "/health",
    "/docs",
    "/openapi.json",
    "/redoc",
})


class BearerAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        # CORS preflight requests must pass through unauthenticated --
        # browsers don't send auth headers on OPTIONS, so 401-ing the
        # preflight blocks the actual request from ever being sent.
        # The wrapped CORSMiddleware adds the allow-origin headers.
        if request.method == "OPTIONS":
            return await call_next(request)
        path = request.url.path
        # Public paths bypass auth.
        if path in _PUBLIC_PATHS or path.startswith("/docs/"):
            return await call_next(request)
        # Middleware can't raise HTTPException because the global
        # exception handler doesn't run on raw ASGI middleware errors.
        # Return JSONResponse(401) directly.
        return await guarded(request, call_next, "api")


async def guarded(request: Request, call_next, realm: str) -> Response:
    """The token check. On a server, an address that keeps sending wrong tokens
    is refused for a while (429), whatever it sends meanwhile."""
    server = get_settings().env == "production"
    address, source = client_address(request) if server else ("", "")
    if server and (wait := LIMITER.blocked_for(address)):
        return JSONResponse(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                            content={"detail": "Too many wrong tokens from this address. Try again later."},
                            headers={"Retry-After": str(int(wait) + 1)})
    if not token_ok(_extract_bearer(request)):
        if server:
            LIMITER.failed(address, source)
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={"detail": "Missing or invalid bearer token."},
            headers={"WWW-Authenticate": f'Bearer realm="{realm}"'},
        )
    return await call_next(request)


def token_ok(token: str | None) -> bool:
    """In constant time: how much of a wrong token matched is not measurable."""
    expected = get_settings().bearer_token
    return bool(token) and bool(expected) and secrets.compare_digest(token.encode(), expected.encode())


def _extract_bearer(request: Request) -> str | None:
    auth = request.headers.get("Authorization")
    if not auth:
        return None
    parts = auth.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip() or None
