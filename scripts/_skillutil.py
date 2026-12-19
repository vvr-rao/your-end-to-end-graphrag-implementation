"""Shared utilities for the cross-platform skill helpers.

The build skills used to embed bash (arrays, grep, ls|head). That broke on native
Windows and depended on a bash shell everywhere. These helpers move that logic into
Python so the skills only ever invoke `uv run python scripts/<helper>.py` — one
command that behaves identically on Linux, macOS, and Windows.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path


def repo_root() -> Path:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        if out:
            return Path(out)
    except Exception:
        pass
    return Path.cwd()


ROOT = repo_root()

# A value that is blank or still a "...placeholder..." counts as NOT configured.
_PLACEHOLDER = re.compile(r"\.\.\.")


def env_file() -> Path:
    """The .env in use. YEGI_ENV_FILE names another one; empty means none."""
    return Path(os.environ.get("YEGI_ENV_FILE", ROOT / ".env"))


def env_present(key: str, env_path: Path | None = None) -> bool:
    """True iff `key` is set to a real value in .env — not blank, not a placeholder.

    Reads the file directly and returns only a boolean; the VALUE is never returned
    or printed, so this is safe to use under the credential firewall.
    """
    p = env_path or env_file()
    if not p.is_file():
        return False
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    for line in lines:
        s = line.strip()
        if s.startswith(f"{key}="):
            val = s[len(key) + 1:].strip().strip('"').strip("'")
            return bool(val) and not _PLACEHOLDER.search(val)
    return False


# Keys whose VALUE a script may read: identifiers, never credentials.
_NON_SECRET_KEYS = frozenset({"DEEPINFRA_FLASH_MODEL", "DEDICATED_BACKEND", "MODAL_LLM_BASE_URL"})


def env_value_nonsecret(key: str, env_path: Path | None = None) -> str | None:
    """Value of a NON-secret .env key (e.g. a deployment's model id).

    Refuses any key not on the allow-list, so it can never become a path for
    reading credentials. Blank / placeholder values return None.
    """
    if key not in _NON_SECRET_KEYS:
        raise ValueError(f"{key} is not an allow-listed non-secret key")
    p = env_path or env_file()
    if not p.is_file():
        return None
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith(f"{key}="):
            val = s[len(key) + 1:].strip().strip('"').strip("'")
            return val if val and not _PLACEHOLDER.search(val) else None
    return None


def latest_version_dir(suffix: str, root: Path | None = None) -> Path | None:
    """Newest output_ontologies/v<TS>-<suffix>/ folder.

    Version folders are named v<UTC-ISO-timestamp>-<subcommand>, so a lexical sort
    on the name is a chronological sort — deterministic and cross-platform (unlike
    `ls -dt`, which depends on filesystem mtime)."""
    base = (root or ROOT) / "output_ontologies"
    if not base.is_dir():
        return None
    dirs = sorted(
        (d for d in base.glob(f"v*-{suffix}") if d.is_dir()),
        key=lambda d: d.name,
    )
    return dirs[-1] if dirs else None


def set_env_values(values: dict[str, str], env_path: Path | None = None) -> list[str]:
    """Set `KEY=value` lines in .env (replace in place, else append), keeping
    every other line and the file's line endings. Returns the KEYS changed --
    never the values, so a script may store a generated secret without it
    reaching the console."""
    p = env_path or env_file()
    if p == Path():
        raise RuntimeError("YEGI_ENV_FILE is empty, so there is no .env file to write to")
    raw = p.read_bytes().decode("utf-8") if p.exists() else ""
    nl = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.splitlines()
    changed: list[str] = []
    for key, val in values.items():
        new = f"{key}={val}"
        for i, line in enumerate(lines):
            if line.strip().startswith(f"{key}="):
                if line != new:
                    lines[i] = new
                    changed.append(key)
                break
        else:
            lines.append(new)
            changed.append(key)
    if changed:
        p.write_bytes((nl.join(lines) + nl).encode("utf-8"))
    return changed
