"""Search vectors are sized like every other LLM step (M7e, 2026-12-26): their
model's limits are read at plan time, the gate sends as many at once as the plan
and the replies allow, a 429 slows it without failing the batch, and no fan-out in
the run path keeps a fixed number of its own."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import types
from pathlib import Path

import pytest

from backend.app.ingestion import concurrency
from backend.app.services import concurrency_sizing as sizing
from backend.app.services import embeddings, rate_gate

ROOT = Path(__file__).resolve().parents[3]
FREE = concurrency.Machine(memory_mb=None, cpus=1000, connections=None)


def test_the_embedding_model_is_probed_and_sized_from_its_own_limits():
    specs = {"embeddings": {"provider": "openai", "model": "text-embedding-3-small"},
             "entity_extract": {"provider": "openai", "model": "gpt-x", "max_tokens": 16384}}
    limits = {("openai", "text-embedding-3-small"): {"tpm": 10_000_000, "rpm": 10_000, "seconds": 6.0},
              ("openai", "gpt-x"): {"tpm": 200_000, "rpm": 500, "seconds": 6.0}}
    assert ("openai", "text-embedding-3-small") in concurrency._models(specs, sizing.STAGE_TASKS)
    sized = concurrency.size(limits, specs, {}, FREE)
    assert sized["embeddings"]["limited_by"].startswith("text-embedding-3-small")
    assert sized["embeddings"]["start"] > sized["entity_extraction"]["start"]  # its own, larger limit
    run = concurrency.starts(sized, specs)["*"]["openai/text-embedding-3-small"]
    assert run == {"start": sized["embeddings"]["start"], "ceiling": sized["embeddings"]["value"]}


def test_an_embedding_model_is_probed_on_the_embeddings_endpoint():
    asked = {}

    class Raw:
        headers = {"x-ratelimit-limit-tokens": "5000000", "x-ratelimit-limit-requests": "5000"}

        def parse(self):
            return types.SimpleNamespace(usage=types.SimpleNamespace(prompt_tokens=1))

    class Endpoint:
        @staticmethod
        async def create(**kw):
            asked.update(kw)
            return Raw()

    client = types.SimpleNamespace(embeddings=types.SimpleNamespace(with_raw_response=Endpoint))
    row = asyncio.run(sizing._probe_openai_compatible(client, "openai", "text-embedding-3-small"))
    assert asked == {"model": "text-embedding-3-small", "input": "hi"}
    assert row == {"tokens_in": 1, "tokens_out": 0, "tpm": 5_000_000, "rpm": 5000}


def _plan(tmp_path, monkeypatch, step: str, rows: dict) -> None:
    (tmp_path / rate_gate.START_FILE).write_text(json.dumps({step: rows, "*": rows}), encoding="utf-8")
    monkeypatch.setenv("YEGI_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("YEGI_STAGE", step)
    monkeypatch.delenv("YEGI_BUDGET_RUN", raising=False)
    rate_gate._GATES.clear()


def _embedder(monkeypatch, create) -> embeddings.Embedder:
    settings = types.SimpleNamespace(openai_api_key="test", deepinfra_api_key=None)
    e = embeddings.Embedder(model="text-embedding-3-small", dim=4, batch_size=1, provider="openai",
                            settings=settings)
    e._client = types.SimpleNamespace(embeddings=types.SimpleNamespace(create=create))
    monkeypatch.setattr(embeddings, "_rate_limit_patience", lambda: 3600.0)
    return e


def _reply(n: int):
    return types.SimpleNamespace(data=[types.SimpleNamespace(embedding=[1.0, 0, 0, 0]) for _ in range(n)],
                                 usage=types.SimpleNamespace(prompt_tokens=3 * n))


def test_the_embedder_sends_as_many_at_once_as_the_plan_allows(tmp_path, monkeypatch):
    _plan(tmp_path, monkeypatch, "register-documents",
          {"openai/text-embedding-3-small": {"start": 3, "ceiling": 3}})
    open_now = most = 0

    async def create(**kw):
        nonlocal open_now, most
        open_now += 1
        most = max(most, open_now)
        await asyncio.sleep(0.01)
        open_now -= 1
        return _reply(len(kw["input"]))

    e = _embedder(monkeypatch, create)
    vectors = asyncio.run(e.embed([f"text {i}" for i in range(12)]))
    assert len(vectors) == 12
    assert most == 3  # the plan's number, not a fixed one
    assert not any(f.name == "concurrency" for f in dataclasses.fields(e))


def test_429s_slow_the_embedder_and_do_not_fail_the_batch(tmp_path, monkeypatch):
    _plan(tmp_path, monkeypatch, "embed-relationships",
          {"openai/text-embedding-3-small": {"start": 4, "ceiling": 8}})
    calls = 0

    class Refused(Exception):
        status_code = 429
        response = None

    async def create(**kw):
        nonlocal calls
        calls += 1
        if calls <= 6:  # more refusals than the 4 attempts a batch has for other errors
            raise Refused("rate limited")
        return _reply(len(kw["input"]))

    e = _embedder(monkeypatch, create)

    async def go():
        vectors = await e.embed(["one"])
        return vectors, rate_gate.gate("openai", "text-embedding-3-small")  # this loop's gate

    vectors, gate = asyncio.run(go())
    assert vectors == [[1.0, 0, 0, 0]] and calls == 7
    assert gate.refusals == 6 and gate.cuts >= 1 and gate.allowed() < 4


def test_a_fan_out_in_a_run_takes_the_plans_number_and_outside_one_its_default(tmp_path, monkeypatch):
    monkeypatch.delenv("YEGI_RUN_DIR", raising=False)
    assert rate_gate.at_once(8) == 8
    _plan(tmp_path, monkeypatch, "mine-aliases", {"openai/gpt-x": {"start": 5, "ceiling": 40},
                                                 "groq/g": {"start": 1, "ceiling": 12}})
    assert rate_gate.at_once(8) == 40


# Fan-outs bound by something other than an LLM's limits, sized by the plan from the
# machine: PDF table workers (memory) and data-table SQL (database connections).
NOT_LLM = {"backend/app/services/table_extract.py", "backend/app/services/structured/db_load.py",
           "backend/app/services/structured/refine.py:sql_concurrency"}


def test_no_llm_fan_out_keeps_a_number_of_its_own():
    bad = []
    for path in (ROOT / "backend" / "app").rglob("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "Semaphore(" not in line or "rate_gate.at_once(" in line:
                continue
            if rel in NOT_LLM or any(rel == k.split(":")[0] and k.split(":")[1] in line for k in NOT_LLM if ":" in k):
                continue
            bad.append(f"{rel}:{n}: {line.strip()}")
    assert not bad, "fan-outs with a number of their own:\n" + "\n".join(bad)


def test_the_embedder_has_no_fixed_number():
    src = (ROOT / "backend/app/services/embeddings.py").read_text(encoding="utf-8")
    assert not re.search(r"concurrency\s*:\s*int\s*=\s*\d", src)
    assert not re.search(r"Semaphore\(\s*\d", src)


@pytest.fixture(autouse=True)
def _fresh_gates():
    rate_gate._GATES.clear()
    yield
    rate_gate._GATES.clear()
