"""Groq's reasoning models take their own parameters (console.groq.com/docs/reasoning,
2026-12-26): gpt-oss low/medium/high with its reasoning left out of the reply;
Qwen 3 none..high with reasoning_format hidden (its default "raw" puts <think> in
the content, and JSON mode refuses raw)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from backend.app.services import llm_router as r


@pytest.mark.parametrize("model, effort, sent", [
    ("openai/gpt-oss-120b", "none", {"reasoning_effort": "low", "include_reasoning": False}),
    ("openai/gpt-oss-120b", "high", {"reasoning_effort": "high", "include_reasoning": False}),
    ("openai/gpt-oss-120b", None, {"include_reasoning": False}),
    ("qwen/qwen3.8-27b", "none", {"reasoning_effort": "none", "reasoning_format": "hidden"}),
    ("qwen/qwen3.8-27b", None, {"reasoning_format": "hidden"}),
    ("llama-3.1-8b-instant", None, {}),
])
def test_each_groq_model_gets_its_own_reasoning_parameters(model, effort, sent):
    assert r.groq_reasoning_kwargs(model, effort) == sent


def test_a_value_a_groq_model_refuses_is_refused_before_any_call():
    with pytest.raises(ValueError, match="takes reasoning_effort"):
        r.groq_reasoning_kwargs("qwen/qwen3.8-27b", "xhigh")


def test_the_provider_sends_them_in_the_body_with_json_mode():
    seen = {}

    async def create(**kw):
        seen.update(kw)
        msg = SimpleNamespace(content='{"ok": true}')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=9, completion_tokens=4))

    p = r.GroqProvider.__new__(r.GroqProvider)
    p._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    out = asyncio.run(p.chat(model="qwen/qwen3.8-27b", system="s", user="u", temperature=0.0, max_tokens=64,
                             timeout=30, response_format="json_object", reasoning_effort="none"))
    assert out.text == '{"ok": true}'
    assert seen["response_format"] == {"type": "json_object"}
    assert seen["extra_body"] == {"reasoning_effort": "none", "reasoning_format": "hidden"}


def test_the_task_check_accepts_groq_reasoning_models_only():
    router = r.LLMRouter.__new__(r.LLMRouter)
    router._tasks = {"a": {"provider": "groq", "model": "openai/gpt-oss-120b", "reasoning_effort": "none"},
                     "b": {"provider": "groq", "model": "qwen/qwen3.8-27b", "reasoning_effort": "none"}}
    router._validate_reasoning_effort()
    router._tasks = {"c": {"provider": "groq", "model": "llama-3.1-8b-instant", "reasoning_effort": "low"}}
    with pytest.raises(ValueError, match="Groq's gpt-oss / Qwen 3"):
        router._validate_reasoning_effort()


def test_their_limits_are_known():
    for model, out in (("openai/gpt-oss-120b", 65_536), ("qwen/qwen3.8-27b", 16_384)):
        assert r.max_output_for(model) == out and r.context_window_for(model) == 131_072


def test_the_shipped_groq_preset_asks_only_for_what_its_models_offer():
    """config/models.groq.example.yaml: every Groq task has a price, an effort its model
    takes, an output limit within the model's maximum and no stream (the Groq SDK
    cannot report usage on one), and no task still names the model Groq removed."""
    from pathlib import Path

    import yaml

    from backend.app.services import prices

    root = Path(__file__).resolve().parents[3]
    tasks = yaml.safe_load((root / "config/models.groq.example.yaml").read_text(encoding="utf-8"))["tasks"]
    groq = {n: s for n, s in tasks.items() if s.get("provider") == "groq"}
    assert set(groq) == {"match_dedup", "table_lookups"}
    for name, spec in groq.items():
        model = spec["model"]
        assert model != "llama-3.3-70b-versatile", name
        assert prices.PRICES.get(model), (name, model)
        assert spec.get("max_tokens", 0) <= r._MODEL_MAX_OUTPUT[model], name
        assert not spec.get("stream"), name
        r.groq_reasoning_kwargs(model, spec.get("reasoning_effort"))  # raises on a refused value


def test_the_default_preset_is_the_openai_preset():
    """models.example.yaml (the shipped default) runs every task on OpenAI and has
    exactly the openai preset's settings; the Groq preset differs from it only in
    the tasks measured as at least as good AND cheaper on Groq."""
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[3] / "config"
    load = lambda name: yaml.safe_load((root / name).read_text(encoding="utf-8"))  # noqa: E731
    default, openai, groq = load("models.example.yaml"), load("models.openai.example.yaml"), load("models.groq.example.yaml")
    assert default == openai
    assert {s.get("provider") for s in default["tasks"].values()} == {"openai"}
    assert groq["defaults"] == openai["defaults"] and set(groq["tasks"]) == set(openai["tasks"])
    assert {n for n in openai["tasks"] if groq["tasks"][n] != openai["tasks"][n]} == {"match_dedup", "table_lookups"}
    assert groq["tasks"]["chunk_classification"]["model"] == openai["tasks"]["chunk_classification"]["model"]
