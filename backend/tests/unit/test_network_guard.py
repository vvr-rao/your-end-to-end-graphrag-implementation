"""The guard itself: nothing here leaves this computer."""
from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import threading

import pytest
import sitecustomize

from backend.app.core.config import REPO_ROOT, Settings
from backend.tests.conftest import BLOCKED_LOG, DUMMY_KEYS

Blocked = sitecustomize.Blocked


def _forget() -> None:
    BLOCKED_LOG.unlink()


@pytest.mark.parametrize("call", [
    lambda: socket.create_connection(("192.0.2.1", 443), timeout=1),
    lambda: socket.getaddrinfo("api.openai.com", 443),
    lambda: socket.gethostbyname("api.openai.com"),
    lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("192.0.2.1", 53)),
], ids=["address", "name", "old-name-lookup", "datagram"])
def test_the_network_is_blocked(blocked_calls, call) -> None:
    with pytest.raises(Blocked):
        call()
    assert len(blocked_calls()) == 1
    _forget()


async def test_a_provider_call_stops_at_once_and_is_not_retried(blocked_calls, monkeypatch, tmp_path) -> None:
    from backend.app.services.embeddings import Embedder
    from backend.tests.baseline.support import use_shipped_config

    use_shipped_config(monkeypatch, tmp_path)
    with pytest.raises(BaseException):  # noqa: B017 - the batch error or the guard's own
        await asyncio.wait_for(Embedder().embed(["text"]), timeout=10)
    assert len(blocked_calls()) == 1 and "openai" in blocked_calls()[0]
    _forget()


def test_a_program_started_by_a_test_is_blocked_too(blocked_calls) -> None:
    code = "import socket\ntry:\n    socket.create_connection(('192.0.2.1', 443), 1)\nexcept Exception:\n    pass"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode != 0 and "Blocked" in out.stderr
    assert len(blocked_calls()) == 1 and "192.0.2.1" in blocked_calls()[0]
    _forget()


def test_this_computer_stays_reachable(blocked_calls) -> None:
    server = socket.create_server(("127.0.0.1", 0))
    thread = threading.Thread(target=lambda: server.accept()[0].close())
    thread.start()
    socket.create_connection(("localhost", server.getsockname()[1]), timeout=5).close()
    thread.join()
    server.close()
    assert not blocked_calls()


def test_settings_hold_dummy_keys_and_the_real_env_file_cannot_be_opened(blocked_calls) -> None:
    s = Settings()
    assert Settings.model_config["env_file"] is None
    for name in ("openai_api_key", "groq_api_key", "anthropic_api_key", "deepinfra_api_key", "modal_token_id",
                 "modal_token_secret", "langsmith_api_key", "render_api_key"):
        assert getattr(s, name) == DUMMY_KEYS[name.upper()]
    assert s.modal_llm_base_url is None and "localhost:1/" in s.database_url
    assert os.environ["HF_TOKEN"].startswith("dummy") and os.environ["BIOPORTAL_API_KEY"].startswith("dummy")
    with pytest.raises(Blocked):
        open(REPO_ROOT / ".env")  # noqa: SIM115 - stopped before it is opened
    assert blocked_calls() == ["reading the real .env"]
    _forget()
