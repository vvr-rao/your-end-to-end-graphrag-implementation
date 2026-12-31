"""The servers' own log lines (CHAT and INGESTION).

uvicorn sets up only its own loggers, so without this an info line of
`backend.app` goes nowhere, on Render too. LOG_LEVEL chooses what is shown.
"""
from __future__ import annotations

import logging

LOGGERS = ("backend.app", "llm_router")
_NAME = "yegi-log"


def show_logs(level: str | None) -> str:
    """Send the program's own log lines to stderr, once each. Returns the level used."""
    wanted = (level or "").strip().upper()
    if wanted not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        wanted = "INFO"
    for name in LOGGERS:
        logger = logging.getLogger(name)
        logger.setLevel(wanted)
        # A program that set up logging itself already shows them.
        if logging.getLogger().handlers or any(h.get_name() == _NAME for h in logger.handlers):
            continue
        handler = logging.StreamHandler()
        handler.set_name(_NAME)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    return wanted
