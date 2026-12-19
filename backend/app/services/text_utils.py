"""Small text helpers shared by the build and CHAT."""
from __future__ import annotations

import json
import re
from typing import Any


def _extract_json(text: str) -> Any:
    """Permissive JSON extractor: tries full string, then locates the
    first {...} block. Returns parsed object or None on failure."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def _normalize_name(name: str) -> str:
    """Lowercase + strip non-alphanumerics (except internal spaces)."""
    s = re.sub(r"[^\w\s]", "", name, flags=re.UNICODE).strip().lower()
    return re.sub(r"\s+", " ", s)
