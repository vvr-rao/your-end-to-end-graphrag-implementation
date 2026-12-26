"""What a GPU provider must offer a run of `cli ingest`.

Every resource is created under a tag, `yegi-<installation>-<run>-<n>`, so it can
be found again when its id was never saved, and so cleanup never touches anything
it did not create. Real providers are in `deepinfra.py` and `modal.py`; tests use
fakes with the same interface.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Protocol

TAG = re.compile(r"^yegi-[0-9a-f]{8}-[0-9a-z]{1,32}-\d{1,9}$")


class GpuError(Exception):
    """Something went wrong with a rental. The message says what to do."""


class NoCapacityError(GpuError):
    """The provider has no free GPU of this kind. Nothing was created."""


class RefusedError(GpuError):
    """The provider answered that it will not create this. Nothing was created."""


@dataclass(frozen=True)
class Offer:
    """One GPU configuration, at the rate the provider states now."""
    provider: str
    gpu: str
    count: int
    usd_per_hour: float
    # Billing is rounded up to this many seconds.
    increment_seconds: int
    # From creation until it answers, measured: billed, and part of the approved time.
    startup_seconds: int
    # Stops itself at its deadline. Otherwise only the watchdog does, if the computer is off.
    stops_itself: bool
    label: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Found:
    id: str
    tag: str
    # starting, running, stopping, gone or failed
    state: str
    detail: str = ""


@dataclass(frozen=True)
class Endpoint:
    """Where the rented model answers. Nothing here is secret."""
    backend: str  # deepinfra or modal (backend/app/services: _dedicated.render)
    model: str | None = None  # DeepInfra: the deployment's model id
    base_url: str | None = None  # Modal: the server's OpenAI-compatible URL
    max_requests: int | None = None  # the server's own most at once (vLLM max_num_seqs)


class GpuProvider(Protocol):
    name: str

    async def offers(self) -> list[Offer]:
        """What can be rented now, cheapest preferred first. Free to ask."""

    async def create(self, tag: str, offer: Offer, *, deadline: float, api_key: str | None) -> str:
        """Start it and return the provider's id. NoCapacityError or RefusedError: nothing was
        created. Any other error: it may have been created; look for the tag."""

    async def find(self, tag: str) -> list[Found]:
        """Everything that carries this tag and is not gone."""

    async def ours(self, prefix: str) -> list[Found]:
        """Everything whose tag starts with `yegi-<installation>-`."""

    async def status(self, provider_id: str) -> Found:
        ...

    async def endpoint(self, provider_id: str) -> Endpoint | None:
        """None until it answers requests."""

    async def delete(self, provider_id: str) -> None:
        """Ask for it to stop. Whether it is gone is asked with `status`."""
