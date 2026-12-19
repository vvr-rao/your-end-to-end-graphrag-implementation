"""Which weights a rented GPU is running, so that saved results can be reused
by the next rental of the same model.

scripts/modal_gpu.py records each rental in `.build/rented_models.json`. When
the running server itself reports the exact weights YEGI asked for, results are
saved under those weights. Otherwise they are saved under the rental and are
reused only while it lasts. Hosted models (OpenAI, Anthropic, Groq, serverless
DeepInfra) and a DeepInfra deployment's own id are returned unchanged.
"""
from __future__ import annotations

import json
import re
from typing import Any

from backend.app.core.config import REPO_ROOT
from backend.app.core.files import atomic_write_json

RECORD = REPO_ROOT / ".build" / "rented_models.json"
_SNAPSHOT = re.compile(r"(?:^|/)models--([^/]+)/snapshots/([0-9a-f]{7,64})/?$")


def _read() -> dict[str, Any]:
    try:
        data = json.loads(RECORD.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"{RECORD} cannot be read ({exc}), so it is unknown which model the rented GPU runs. "
            "Start the rental again, or delete the file if no GPU is rented.") from exc
    return data if isinstance(data, dict) else {}


def exact_weights(path: str | None) -> str | None:
    """'org/name@commit' for a downloaded snapshot's path, else None."""
    m = _SNAPSHOT.search(path or "")
    return f"{m.group(1).replace('--', '/', 1)}@{m.group(2)}" if m else None


def record_rental(model: str, *, rental: str, requested: str | None, reported: str | None) -> str | None:
    """Remember what `model` (the id in models.yaml) runs on. Returns the
    confirmed weights, or None when the server did not confirm the request."""
    weights = exact_weights(requested)
    confirmed = weights if weights and weights == exact_weights(reported) else None
    try:
        data = _read()
    except RuntimeError:
        data = {}  # the rental that just started is what counts
    data[model] = {"rental": rental, "requested": requested, "reported": reported, "confirmed_weights": confirmed}
    atomic_write_json(RECORD, data)
    return confirmed


def cache_identity(model: str) -> str:
    """The model's name in cache keys."""
    rec = _read().get(model)
    if not rec:
        return model
    return rec.get("confirmed_weights") or f"{model}#{rec['rental']}"
