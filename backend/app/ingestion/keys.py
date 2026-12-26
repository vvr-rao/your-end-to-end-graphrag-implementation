"""The key check of `ingest start` (plan and start) and `ingest resume`.

Nothing is planned, started or resumed until every key the run's model preset
needs is set, accepted and offered every model the preset uses
(services/key_check.py). The result is stored for Settings (without the key).
"""
from __future__ import annotations

import json
from typing import Any

from backend.app.ingestion.control import Control, IngestError
from backend.app.services import key_check


async def stored(control: Control) -> list[dict[str, Any]]:
    return await control.all("SELECT provider, status, message, models, not_offered, checked_at FROM key_checks "
                             "ORDER BY provider")


async def check_and_store(control: Control, models_config: dict[str, Any], settings: Any) -> tuple[
        list[key_check.KeyStatus], dict[str, str]]:
    """The check now, and the fingerprints of keys refused at the check before."""
    before = {r["provider"]: r["fingerprint"] for r in await control.all(
        "SELECT provider, fingerprint FROM key_checks WHERE status = 'refused'")}
    rows = await key_check.check(models_config, settings)
    values = ", ".join(f"(:p{i}, :s{i}, :m{i}, CAST(:o{i} AS jsonb), CAST(:n{i} AS jsonb), :f{i})"
                       for i in range(len(rows)))
    args: dict[str, Any] = {}
    for i, r in enumerate(rows):
        args |= {f"p{i}": r.provider, f"s{i}": r.status, f"m{i}": r.message, f"o{i}": json.dumps(r.models),
                 f"n{i}": json.dumps(r.not_offered), f"f{i}": r.fingerprint}
    insert = (f" INSERT INTO key_checks (provider, status, message, models, not_offered, fingerprint) "
              f"VALUES {values}") if rows else ""
    # One statement: Settings never sees half a check.
    await control.all(f"WITH gone AS (DELETE FROM key_checks){insert}" if rows else "DELETE FROM key_checks",
                      **args)
    return rows, before


async def require(models_config: dict[str, Any], settings: Any, *, resuming: bool = False) -> None:
    """Raise IngestError, with what to do, unless every key is OK."""
    control = await Control.open()
    try:
        rows, before = await check_and_store(control, models_config, settings)
    finally:
        await control.close()
    reason = key_check.refusal(rows, before if resuming else None)
    if reason:
        raise IngestError(reason)
