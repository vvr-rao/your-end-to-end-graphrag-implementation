"""Profile and CHAT settings (services/ui_settings.py). Not MCP tools.

GET  /settings   the settings, their defaults and descriptions
PUT  /settings   {"values": {key: value}}: value null restores the default

Anyone with the shared token can change them, on Render too. Other settings
(ingestion, models) are refused here: they exist only where INGESTION runs.
"""
from __future__ import annotations

import json
import os
from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import text

from backend.app.core.config import get_settings
from backend.app.db.session import conversation_scope
from backend.app.services import ui_settings

router = APIRouter(tags=["settings"])
GROUPS = (ui_settings.PROFILE, ui_settings.CHAT)


class SettingsChange(BaseModel):
    values: dict[str, Any]


async def stored_chat_settings() -> dict[str, Any]:
    async with conversation_scope() as s:
        rows = (await s.execute(text("SELECT key, value FROM graphrag.chat_settings"))).all()
    return {k: v for k, v in rows}


def _answer(stored: dict[str, Any]) -> dict[str, Any]:
    return {"deployment": "render" if os.environ.get("RENDER") else "local",
            "note": "Anyone with the shared token can change these settings.",
            "settings": ui_settings.describe(GROUPS, get_settings().app_config, stored)}


def _not_ready(exc: Exception) -> HTTPException:
    return HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                         f"Settings cannot be stored yet ({type(exc).__name__}): the database needs an update "
                         "(conversation setup, or db-migrate when conversations are in the graph database).")


@router.get("/settings", operation_id="settings_get")
async def get_chat_settings() -> dict[str, Any]:
    try:
        return _answer(await stored_chat_settings())
    except Exception as exc:
        raise _not_ready(exc) from exc


@router.put("/settings", operation_id="settings_put")
async def put_chat_settings(body: SettingsChange) -> dict[str, Any]:
    try:
        checked = ui_settings.validate(GROUPS, get_settings().app_config, body.values)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    try:
        async with conversation_scope() as s:
            for key, value in checked.items():
                if value is None:
                    await s.execute(text("DELETE FROM graphrag.chat_settings WHERE key = :k"), {"k": key})
                else:
                    await s.execute(text(
                        "INSERT INTO graphrag.chat_settings (key, value) VALUES (:k, CAST(:v AS jsonb)) "
                        "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, changed_at = now()"),
                        {"k": key, "v": json.dumps(value)})
            await s.commit()
        return _answer(await stored_chat_settings())
    except Exception as exc:
        raise _not_ready(exc) from exc
