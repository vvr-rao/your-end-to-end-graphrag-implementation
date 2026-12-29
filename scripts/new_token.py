"""Write a fresh BEARER_TOKEN into .env, without showing it.

    python3 scripts/new_token.py              # in the clone; .env is made from .env.example if missing
    python3 scripts/new_token.py --replace    # also when .env already has a good token
    docker run --rm -v "${PWD}:/w" -w /w python:3.12-slim python scripts/new_token.py   # without Python

The token is 43 random characters (secrets.token_urlsafe(32)). Only the
BEARER_TOKEN line changes; every other line of .env stays as it is. You run this
yourself: Claude Code never writes .env. Afterwards run `docker compose up -d`,
and paste the token (open .env in your editor) into the browser's Settings ->
Connection; on Render, run render-init again.

Standard library only, so it runs with any Python 3.9+.
"""
from __future__ import annotations

import argparse
import os
import secrets
import sys
import tempfile
from pathlib import Path

MIN_LENGTH = 32  # as backend/app/core/token_check.py
PLACEHOLDER_PREFIX = "replace-me"


def _good(value: str) -> bool:
    value = value.strip().strip('"').strip("'")
    return len(value) >= MIN_LENGTH and not value.lower().startswith(PLACEHOLDER_PREFIX)


def write_token(env: Path, *, replace: bool = False) -> str:
    """Put a new token in `env`; returns what happened (never the token)."""
    example = env.with_name(".env.example")
    if env.exists():  # bytes: read_text would turn CRLF into LF
        text = env.read_bytes().decode("utf-8")
    elif example.exists():
        text = example.read_bytes().decode("utf-8")
    else:
        text = ""
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    token = secrets.token_urlsafe(32)
    for i, line in enumerate(lines):
        key, sep, value = line.partition("=")
        if sep and key.strip() == "BEARER_TOKEN":
            if _good(value) and not replace:
                return (f"{env} already has a good BEARER_TOKEN; nothing changed. Use --replace for a new one "
                        "(then paste it again in the browser and run render-init again).")
            lines[i] = f"BEARER_TOKEN={token}"
            break
    else:
        lines.append(f"BEARER_TOKEN={token}")
    body = newline.join(lines) + newline
    fd, tmp = tempfile.mkstemp(dir=env.parent, prefix=".env.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(body)
        if env.exists():
            os.chmod(tmp, env.stat().st_mode & 0o777)
        else:
            os.chmod(tmp, 0o600)
        os.replace(tmp, env)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return (f"A new BEARER_TOKEN ({len(token)} characters) is in {env}; it is not shown here. "
            "Run `docker compose up -d`, then paste it from .env into the browser's Settings -> Connection.")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--env-file", type=Path, default=Path(".env"))
    p.add_argument("--replace", action="store_true", help="Replace a token that is already good.")
    args = p.parse_args(argv)
    print(write_token(args.env_file, replace=args.replace))
    return 0


if __name__ == "__main__":
    sys.exit(main())
