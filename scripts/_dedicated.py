"""Moved to backend/app/services/dedicated_model.py, which `cli ingest` uses too."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.app.services.dedicated_model import BACKENDS, MODAL_SERVED_MODEL, PLACEHOLDER, render  # noqa: E402

__all__ = ["BACKENDS", "MODAL_SERVED_MODEL", "PLACEHOLDER", "render"]
