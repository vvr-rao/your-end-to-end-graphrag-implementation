"""M7f: key status per provider, from each provider's free model list (mocked)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.app.services import key_check, presets

KEY = "sk-secret-value-0123456789"


def lists(answers: dict[str, tuple[int, object]], seen: list[str] | None = None):
    async def get(url: str, headers: dict[str, str]):
        if seen is not None:
            seen.append(url)
        for start, answer in answers.items():
            if url.startswith(start):
                if isinstance(answer, Exception):
                    raise answer
                return answer
        raise AssertionError(url)

    return get


def models(*ids: str) -> tuple[int, dict]:
    return 200, {"object": "list", "data": [{"id": i} for i in ids]}


def run(coro):
    return asyncio.run(coro)


def test_missing_key_is_said_with_what_to_do():
    r = run(key_check.check_one("openai", None, {"gpt-x"}, get=lists({})))
    assert r.status == "missing" and "OPENAI_API_KEY" in r.message
    assert "Edit .env, run `docker compose up -d`, then press Check again" in r.message


def test_refused_key():
    r = run(key_check.check_one("groq", KEY, {"llama"}, get=lists({"https://api.groq.com": (401, {})})))
    assert r.status == "refused" and "Groq refused GROQ_API_KEY" in r.message


def test_a_model_not_offered_to_the_key_is_named():
    r = run(key_check.check_one("openai", KEY, {"gpt-x", "gpt-y"},
                                get=lists({"https://api.openai.com": models("gpt-x")})))
    assert (r.status, r.not_offered) == ("no_access", ["gpt-y"]) and "does not offer it gpt-y" in r.message


def test_ok_when_every_model_is_offered():
    r = run(key_check.check_one("openai", KEY, {"gpt-x"}, get=lists({"https://api.openai.com": models("gpt-x", "z")})))
    assert r.status == "ok" and not r.not_offered


def test_no_answer_is_not_called_a_bad_key():
    r = run(key_check.check_one("openai", KEY, {"gpt-x"}, get=lists({"https://api.openai.com": OSError("down")})))
    assert r.status == "unreachable" and "internet" in r.message


def test_anthropic_lists_every_page():
    seen: list[str] = []
    pages = {"https://api.anthropic.com/v1/models?limit=1000&after_id=a": models("claude-b"),
             "https://api.anthropic.com/v1/models?limit=1000": (200, {"data": [{"id": "claude-a"}], "has_more": True,
                                                                      "last_id": "a"})}
    r = run(key_check.check_one("anthropic", KEY, {"claude-a", "claude-b"}, get=lists(pages, seen)))
    assert r.status == "ok" and len(seen) == 2


def test_deepinfra_checks_the_key_with_its_account_endpoint():
    """Its model list serves a key without the models:read scope as anonymous."""
    bad = run(key_check.check_one("deepinfra", KEY, {"Qwen/x"}, get=lists({"https://api.deepinfra.com/v1/me": (401, {}),
                                                                           "https://api.deepinfra.com/v1/models": models("Qwen/x")})))
    assert bad.status == "refused"
    scope = run(key_check.check_one("deepinfra", KEY, {"Qwen/x"}, get=lists({"https://api.deepinfra.com/v1/me": (403, {}),
                                                                             "https://api.deepinfra.com/v1/models": models("Qwen/x")})))
    assert scope.status == "ok"  # 403 there names a missing account:read scope; the key was accepted


def test_the_key_never_leaves_the_check():
    rows = [run(key_check.check_one("openai", KEY, {"gpt-y"}, get=lists({"https://api.openai.com": status}))) for status in
            ((401, {}), models("gpt-x"), models("gpt-y"))]
    shown = json.dumps([r.public() for r in rows]) + (key_check.refusal(rows) or "")
    assert KEY not in shown and KEY[:6] not in shown and KEY[-6:] not in shown
    assert all(r.fingerprint and KEY not in r.fingerprint for r in rows)


def test_a_key_refused_again_unchanged_says_the_container_may_have_the_old_value():
    refused = run(key_check.check_one("openai", KEY, set(), get=lists({"https://api.openai.com": (401, {})})))
    again = key_check.refusal([refused], {"openai": refused.fingerprint})
    assert key_check.STALE in again and "docker compose up -d" in again
    new = key_check.refusal([refused], {"openai": "another key"})
    assert key_check.STALE not in new and "refused OPENAI_API_KEY" in new
    ok = run(key_check.check_one("openai", KEY, set(), get=lists({"https://api.openai.com": models()})))
    assert key_check.refusal([ok]) is None


def test_a_presets_needs_come_from_its_file():
    needs = key_check.needs({"tasks": {"a": {"provider": "openai", "model": "gpt-x"},
                                       "b": {"provider": "groq", "model": "llama"},
                                       "off": {"provider": "anthropic", "model": "c", "enabled": False},
                                       "gpu": {"provider": "modal", "model": "modal/qwen27b"},
                                       "rented": {"provider": "deepinfra", "model": "__DEEPINFRA_FLASH_MODEL__"}},
                             "embeddings": {"provider": "openai", "model": "text-embedding-3-small"}})
    assert needs == {"openai": {"gpt-x", "text-embedding-3-small"}, "groq": {"llama"}, "deepinfra": set()}


@pytest.mark.parametrize("name, keys", [("groq-openai", {"OPENAI_API_KEY", "GROQ_API_KEY"}),
                                        ("openai", {"OPENAI_API_KEY"}),
                                        ("anthropic", {"ANTHROPIC_API_KEY", "OPENAI_API_KEY"}),
                                        ("deepinfra", {"DEEPINFRA_API_KEY"})])
def test_each_shipped_preset_is_described_with_the_keys_it_needs(name, keys):
    about = next(p for p in presets.describe() if p["name"] == name)
    assert about["title"] and about["text"] and about["cost"] and about["speed"]
    assert keys <= set(about["keys"]), about["keys"]
    assert about["gpu"] is (name == "deepinfra")


def test_the_check_reads_the_keys_from_the_service_settings():
    settings = SimpleNamespace(openai_api_key=None, groq_api_key=KEY, anthropic_api_key=None, deepinfra_api_key=None)
    rows = run(key_check.check({"tasks": {"a": {"provider": "groq", "model": "llama"},
                                          "b": {"provider": "openai", "model": "gpt-x"}}}, settings,
                               get=lists({"https://api.groq.com": models("llama")})))
    assert {r.provider: r.status for r in rows} == {"groq": "ok", "openai": "missing"}


@pytest.mark.parametrize("value", ["sk-...", "gsk_...", "<your key>", "changeme"])
def test_an_example_value_is_missing_not_refused(value):
    asked = []

    async def get(url, headers):
        asked.append(url)
        return 401, {}

    row = asyncio.run(key_check.check_one("openai", value, {"gpt-6-luna"}, get=get))
    assert row.status == "missing" and "example value" in row.message and asked == []


def test_the_shipped_env_example_has_no_placeholder_keys():
    text = (Path(__file__).resolve().parents[3] / ".env.example").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.endswith("_API_KEY=") or "_API_KEY=" not in line or line.startswith("#"):
            continue
        assert False, f"a key in .env.example must ship empty: {line.split('=')[0]}"
