"""Writing files so that a killed run never leaves half of one."""
from __future__ import annotations

import json
import os
from contextlib import suppress
from pathlib import Path
from typing import Any


def atomic_write_text(path: Path, text: str) -> None:
    """UTF-8, written beside the target and renamed. Works on Linux, macOS and Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        with suppress(OSError):
            tmp.unlink()


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
