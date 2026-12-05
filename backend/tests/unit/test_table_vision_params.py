"""Table vision on OpenAI GPT-5.x/6.x must send `max_completion_tokens`
(no `max_tokens`, no temperature): those models answer 400 otherwise, and
every vision page silently fell back to pdfplumber (found 2026-12-01)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.app.services import table_extract as te


class _Client:
    def __init__(self):
        self.kwargs = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kw):
        self.kwargs = kw
        msg = SimpleNamespace(content='{"tables": []}')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)


@pytest.mark.parametrize("model,reasoning", [("gpt-6-luna", True), ("gpt-5.4", True), ("gpt-4.1", False)])
async def test_openai_vision_token_param(monkeypatch, model, reasoning):
    client = _Client()
    monkeypatch.setattr(te, "_get_vision_client", lambda: client)
    monkeypatch.setattr(te, "_estimate_cost", lambda resp: 0.0)
    await te._vision_call_openai("s", "u", "AAAA", model=model, timeout=5, temperature=0.0, max_tokens=123)
    if reasoning:
        assert client.kwargs["max_completion_tokens"] == 123
        assert "max_tokens" not in client.kwargs and "temperature" not in client.kwargs
    else:
        assert client.kwargs["max_tokens"] == 123 and client.kwargs["temperature"] == 0.0
