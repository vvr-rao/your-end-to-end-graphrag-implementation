"""The shared BEARER_TOKEN: refuse weak ones, and slow down guessing.

A token is refused when it is empty, a known placeholder (the one `.env.example`
used to ship, and the usual ones) or shorter than `MIN_LENGTH` characters. CHAT,
INGESTION, `render-init` and `scripts/deploy_smoke.py` refuse to work with one,
and `diagnose` reports it. The value is never printed or logged.

On a server (ENV=production) an address that sends `MAX_FAILURES` wrong tokens
within `WINDOW_S` is refused for `BLOCK_S`; the log says how many, never the token.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time

MIN_LENGTH = 32
PLACEHOLDERS = frozenset({
    "replace-me-with-a-strong-random-token", "replace-me", "changeme", "change-me", "change_me",
    "your-token", "your_token", "token", "secret", "password", "bearer-token", "<token>", "...",
})
MAKE_ONE = ("Make one: run `python3 scripts/new_token.py` in the clone (or, without Python, "
            "`docker run --rm -v \"${PWD}:/w\" -w /w python:3.12-slim python scripts/new_token.py`). "
            "It writes a new BEARER_TOKEN into .env without showing it. Then run `docker compose up -d`.")

log = logging.getLogger(__name__)


def token_problem(token: str | None) -> str | None:
    """Why this token must not be used, or None. Never quotes the token."""
    value = (token or "").strip()
    if not value:
        return "BEARER_TOKEN is not set in .env."
    if value.lower() in PLACEHOLDERS or value.lower().startswith("replace-me"):
        return "BEARER_TOKEN in .env is still the example's placeholder, which anyone can read in the repository."
    if len(value) < MIN_LENGTH:
        return f"BEARER_TOKEN in .env is {len(value)} characters long; it needs at least {MIN_LENGTH}."
    return None


class WeakTokenError(RuntimeError):
    """CHAT or INGESTION was given a token that must not be used."""


def refuse_weak_token(token: str | None, who: str) -> None:
    """Raise WeakTokenError, saying what to do, when `who` must not use this token."""
    if problem := token_problem(token):
        raise WeakTokenError(f"{who} will not start: {problem} {MAKE_ONE}")


EXIT_CONFIG = 78  # sysexits EX_CONFIG: a setting is wrong


def stop_if_weak(token: str | None, who: str) -> None:
    """At startup (CHAT and INGESTION): with a weak token, one plain line on
    stderr and the process ends, with no traceback from the server around it."""
    try:
        refuse_weak_token(token, who)
    except WeakTokenError as exc:
        _exit(str(exc))


def _exit(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()
    os._exit(EXIT_CONFIG)


# --- wrong tokens on a server --------------------------------------------------

MAX_FAILURES = 10
WINDOW_S = 60.0
BLOCK_S = 300.0
_MAX_ADDRESSES = 10_000


class FailureLimiter:
    """Wrong tokens per address: after MAX_FAILURES within WINDOW_S the address
    is refused for BLOCK_S (every request, so guessing cannot go on)."""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: dict[str, list[float]] = {}
        self._blocked: dict[str, float] = {}
        self._told = False

    def blocked_for(self, address: str) -> float:
        """Seconds this address is still refused (0: not refused)."""
        now = self._clock()
        with self._lock:
            until = self._blocked.get(address)
            if until is None:
                return 0.0
            if until <= now:
                del self._blocked[address]
                return 0.0
            return until - now

    def failed(self, address: str, source: str = "connection") -> None:
        now = self._clock()
        with self._lock:
            recent = [t for t in self._failures.get(address, []) if now - t < WINDOW_S]
            recent.append(now)
            self._failures[address] = recent
            if len(recent) >= MAX_FAILURES:
                self._blocked[address] = now + BLOCK_S
                self._failures.pop(address, None)
                log.warning("%d wrong bearer tokens from %s (address from %s) within %d s: refused for %d s",
                            len(recent), address, source, WINDOW_S, BLOCK_S)
            elif len(recent) in (3, 6):
                log.info("%d wrong bearer tokens from %s (address from %s) within %d s",
                         len(recent), address, source, WINDOW_S)
            if len(recent) == 1 and not self._told:  # once: so a check on the server can confirm the header
                self._told = True
                log.info("wrong-token limit: client addresses are read from %s (this one: %s)", source, address)
            if len(self._failures) > _MAX_ADDRESSES:  # old addresses first
                for old in [a for a, ts in self._failures.items() if now - ts[-1] >= WINDOW_S]:
                    del self._failures[old]
                while len(self._failures) > _MAX_ADDRESSES:
                    self._failures.pop(next(iter(self._failures)))


# Where the client's address is read from, in order. Render puts Cloudflare in
# front of web services: Cloudflare sets CF-Connecting-IP to the address that
# connected to it (overwriting one a client sent), while Render's proxy only
# APPENDS to X-Forwarded-For, so its last entry can be a proxy's address shared
# by everyone. YEGI_CLIENT_IP_HEADER names another header to use first.
CLIENT_IP_HEADERS = ("cf-connecting-ip", "x-forwarded-for")


def client_address(request) -> tuple[str, str]:
    """(address, where it came from). X-Forwarded-For: its last entry."""
    wanted = os.environ.get("YEGI_CLIENT_IP_HEADER", "").strip().lower()
    for header in ((wanted,) if wanted else ()) + CLIENT_IP_HEADERS:
        value = request.headers.get(header, "").strip()
        if value:
            return (value.split(",")[-1].strip(), header)
    return (request.client.host if request.client else "unknown", "connection")
