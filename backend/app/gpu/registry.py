"""The GPU providers this computer has credentials for. Tests replace `providers`."""
from __future__ import annotations

from backend.app.core.config import get_settings
from backend.app.gpu.providers import GpuProvider


def providers() -> dict[str, GpuProvider]:
    s = get_settings()
    out: dict[str, GpuProvider] = {}
    if s.deepinfra_api_key:
        from backend.app.gpu.deepinfra import DeepInfraGpu

        out["deepinfra"] = DeepInfraGpu(s.deepinfra_api_key)
    if s.modal_token_id and s.modal_token_secret:
        from backend.app.gpu.modal import ModalGpu

        out["modal"] = ModalGpu(s.modal_token_id, s.modal_token_secret)
    return out


def watchdog(installation: str, interval_seconds: int):  # -> Watchdog | None
    """The watchdog runs on Modal, so it needs the Modal token."""
    s = get_settings()
    if not (s.modal_token_id and s.modal_token_secret):
        return None
    from backend.app.gpu.watchdog import Watchdog

    return Watchdog(installation, s.modal_token_id, s.modal_token_secret, interval_seconds=interval_seconds)
