"""Automatic concurrency (M7e): each run sizes its requests at a time from the
provider's rate limits, this machine and the database, and slows down while the
provider is near its limit. No paid calls: limits come from made-up headers."""
from __future__ import annotations

import argparse
import asyncio
import re
from pathlib import Path
from typing import ClassVar

import pytest
import yaml

from backend.app.ingestion import concurrency
from backend.app.services import concurrency_sizing as sizing
from backend.app.services import rate_gate
from backend.app.services.llm_router import ChatResult, LLMRouter

ROOT = Path(__file__).resolve().parents[3]
FREE = concurrency.Machine(memory_mb=None, cpus=None, connections=None)  # nothing but the rate limits


def _specs(model: str = "gpt-x", provider: str = "openai") -> dict[str, dict]:
    tasks = {t for ts in sizing.STAGE_TASKS.values() for t in ts}
    return {t: {"provider": provider, "model": model, "max_tokens": 32768} for t in tasks}


HIGH = {("openai", "gpt-x"): {"tpm": 30_000_000, "rpm": 10_000}}
LOW = {("openai", "gpt-x"): {"tpm": 200_000, "rpm": 500}}


# --- sized from the rate limits --------------------------------------------------

def test_a_high_tier_key_gets_many_requests_at_once_and_a_low_tier_few():
    high = concurrency.size(HIGH, _specs(), {}, FREE)
    low = concurrency.size(LOW, _specs(), {}, FREE)
    for knob in ("summarization", "entity_extraction", "artifact_generation", "chunk_classification"):
        assert high[knob]["value"] >= 8 * low[knob]["value"], knob
    assert high["entity_extraction"]["value"] == sizing.MAX_SUGGESTION
    assert low["entity_extraction"]["value"] == 3  # 200k * 25% / 15k tokens a request
    assert low["entity_extraction"]["limited_by"] == "gpt-x TPM 200k"
    # large replies: never more than LARGE_CALL_CAP, and fewer on a low tier
    assert high["class_proposal"] == {"value": 16, "limited_by": "large replies (at most 16 at once)",
                                      "used_in": "expand-ontology, class proposals"}
    assert low["class_proposal"]["value"] == 1


def test_anthropic_input_and_output_limits_are_named():
    specs = _specs("claude-x", "anthropic")
    sized = concurrency.size({("anthropic", "claude-x"): {"itpm": 2_000_000, "otpm": 40_000, "rpm": 4000}},
                             specs, {}, FREE)
    assert sized["entity_extraction"]["limited_by"] == "claude-x output tokens per minute 40k"
    assert sized["entity_extraction"]["value"] == 40_000 // 4 // 3000


def test_deepinfra_and_a_rented_gpu_use_a_stated_safe_value():
    limits = {("deepinfra", "Qwen/x"): sizing.safe_limits("deepinfra", "Qwen/x"),
              ("modal", "modal/qwen27b"): sizing.safe_limits("modal", "modal/qwen27b")}
    sized = concurrency.size(limits, _specs("Qwen/x", "deepinfra"), {}, FREE)
    assert sized["entity_extraction"]["value"] == sizing.SAFE_DEEPINFRA_SERVERLESS
    assert "DeepInfra sends no limits; safe value" in sized["entity_extraction"]["limited_by"]
    gpu = concurrency.size(limits, _specs("modal/qwen27b", "modal"), {}, FREE)
    assert gpu["entity_extraction"]["value"] == sizing.SAFE_RENTED_GPU
    assert "rented GPU" in gpu["entity_extraction"]["limited_by"]


def test_a_model_whose_limits_could_not_be_read_gets_few_and_says_why():
    sized = concurrency.size({("openai", "gpt-x"): {"error": "AuthenticationError: bad key"}}, _specs(), {}, FREE)
    assert sized["entity_extraction"]["value"] == concurrency.UNKNOWN
    assert "unknown" in sized["entity_extraction"]["limited_by"]


# --- the machine, the database and the user's cap -----------------------------------

def test_low_memory_wins_over_a_high_tier():
    box = concurrency.Machine(memory_mb=40, cpus=8, connections=64)
    sized = concurrency.size(HIGH, _specs(), {}, box)
    assert sized["entity_extraction"] == {"value": 40 // concurrency.CALL_MB,
                                          "limited_by": "memory: 40 MB free for the run",
                                          "used_in": "extract-entities"}
    assert sized["class_proposal"]["value"] == 40 // concurrency.LARGE_CALL_MB
    assert sized["table_extraction"]["value"] == 1  # less than one PDF worker's 200 MB


def test_memory_is_measured_from_the_container_when_it_has_a_limit():
    from backend.app.ingestion.machine import Container

    mb = 1024 * 1024
    group = Container(memory_limit=1024 * mb, memory_used=300 * mb, cpus=2.0, oom_kills=0, version="v2")
    box = concurrency.machine_now(group=group, host=(16_000 * mb, 32_000 * mb))
    assert box.memory_mb == (1024 - 300 - concurrency.CONTAINER_RESERVE_MB
                             - concurrency.STEP_BASE_MB)
    assert box.cpus == 2.0


def test_cpus_and_database_connections_bound_their_stages():
    box = concurrency.Machine(memory_mb=100_000, cpus=1, connections=12, connections_why="database connections: 12")
    sized = concurrency.size(HIGH, _specs(), {}, box)
    assert sized["entity_extraction"] == {"value": 12, "limited_by": "database connections: 12",
                                          "used_in": "extract-entities"}
    assert sized["table_sql"]["value"] == 10
    assert sized["summarization"] == {"value": concurrency.CALLS_PER_CPU, "limited_by": "CPUs: 1",
                                      "used_in": "summaries (expand-ontology, register-documents)"}


def test_database_connections_are_what_the_server_has_free():
    n, why = concurrency.database_connections((100, 30), None)
    assert (n, why) == (60, "database connections: 70 of 100 free")
    assert concurrency.database_connections((100, 30), 20)[0] == 20
    assert concurrency.database_connections(None, None)[0] == 64


def test_a_cap_in_settings_wins_and_a_blank_one_is_automatic():
    sized = concurrency.size(HIGH, _specs(), {"concurrency": {"entity_extraction": 3, "summarization": None}}, FREE)
    assert sized["entity_extraction"] == {"value": 3, "limited_by": "your cap in Settings",
                                          "used_in": "extract-entities"}
    assert sized["summarization"]["value"] == sizing.MAX_SUGGESTION


# --- no stage reads a fixed default -------------------------------------------------

_READS = (
    r"_resolve_concurrency\(\s*args,\s*\"(\w+)\"",
    r"get\(\s*\"concurrency\"[^)]*\)\s*or\s*\{\}\s*\)?\s*\.get\(\s*\"(\w+)\"",
)
# `conc = cfg.get("concurrency") ...` then `conc.get("x"` within the next lines.
_ASSIGNED = re.compile(r"\b(\w+)\s*=\s*\(?[\w.]*get\(\s*\"concurrency\"")


def _keys_the_code_reads() -> set[str]:
    found: set[str] = set()
    for path in (ROOT / "backend" / "app").rglob("*.py"):
        if "ingestion" in path.parts:  # the plan's own `concurrency` record, not a setting
            continue
        text = path.read_text(encoding="utf-8")
        if "concurrency" not in text:
            continue
        for pattern in _READS:
            found |= set(re.findall(pattern, text))
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if m := _ASSIGNED.search(line):
                near = "\n".join(lines[i:i + 12])
                found |= set(re.findall(rf"\b{re.escape(m.group(1))}\.get\(\s*\"(\w+)\"", near))
    return found


def test_every_concurrency_setting_the_code_reads_is_sized():
    read = _keys_the_code_reads()
    assert {"summarization", "entity_extraction", "class_proposal", "dedup", "table_profile", "table_sql",
            "table_extraction", "table_page_vision", "class_judges", "evaluation", "table_mining",
            "table_refine", "artifact_generation", "chunk_classification"} <= read
    unsized = read - set(concurrency.KNOBS) - {"concurrency"}
    assert not unsized, f"read but never sized for a run: {sorted(unsized)}"


def test_the_shipped_config_leaves_every_setting_blank():
    block = yaml.safe_load((ROOT / "config" / "config.example.yaml").read_text(encoding="utf-8"))["concurrency"]
    assert set(block) == set(concurrency.KNOBS)
    assert all(v is None for v in block.values()), {k: v for k, v in block.items() if v is not None}


@pytest.mark.parametrize("tier", [HIGH, LOW])
def test_a_run_with_blank_caps_reads_the_sized_values_never_a_default(tier, tmp_path, monkeypatch):
    """The run's own config.yaml carries a sized value for every setting, and the
    stages' readers return it (not their old 4 or 8)."""
    from backend.app.cli import main
    from backend.app.core import config as core_config
    from backend.app.services import pipeline_llm, table_extract
    from backend.app.services.structured import prune_expand_hook, sql_reader

    path = tmp_path / "config.yaml"
    path.write_text((ROOT / "config" / "config.example.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    box = concurrency.Machine(memory_mb=100_000, cpus=64, connections=40)
    sized = concurrency.size(tier, _specs(), yaml.safe_load(path.read_text(encoding="utf-8")), box)
    concurrency.write_into(path, sized)
    monkeypatch.setenv("APP_CONFIG_PATH", str(path))
    core_config.get_settings.cache_clear()
    try:
        cfg = core_config.get_settings().app_config
        assert {k: cfg["concurrency"][k] for k in concurrency.KNOBS} == {k: v["value"] for k, v in sized.items()}
        for stage in ("summarization", "entity_extraction", "artifact_generation"):
            assert main._resolve_concurrency(argparse.Namespace(concurrency=None), stage) == sized[stage]["value"]
        assert pipeline_llm.resolve_expansion_concurrency(cfg) == (sized["chunk_classification"]["value"],
                                                                    sized["class_proposal"]["value"])
        assert pipeline_llm._dedup_concurrency() == sized["dedup"]["value"]
        assert prune_expand_hook.resolve_concurrency(None, cfg) == sized["table_profile"]["value"]
        assert table_extract.table_extraction_concurrency() == sized["table_extraction"]["value"]
        assert table_extract.page_vision_concurrency() == sized["table_page_vision"]["value"]
        assert sql_reader.sql_concurrency() <= sized["table_sql"]["value"]
    finally:
        core_config.get_settings.cache_clear()


# --- measured once per plan, recorded for the ledger ----------------------------------

def test_limits_are_probed_once_per_model_and_used_again_for_a_while(tmp_path):
    asked: list[tuple[str, str]] = []

    async def probe(provider, model):
        asked.append((provider, model))
        return {"provider": provider, "model": model, "tpm": 1_000_000, "rpm": 1000, "tokens_in": 8,
                "tokens_out": 1}

    specs = {"entity_extract": {"provider": "openai", "model": "a"},
             "class_proposal": {"provider": "openai", "model": "b"},
             "concept_extract": {"provider": "openai", "model": "a"}}
    cache = tmp_path / "rate-limits.json"
    limits, sent = asyncio.run(concurrency.measure(specs, cache=cache, probe=probe, now=1000.0))
    assert sorted(asked) == [("openai", "a"), ("openai", "b")]
    assert limits[("openai", "a")]["tpm"] == 1_000_000
    assert sorted(sent, key=lambda p: p["model"]) == [
        {"provider": "openai", "model": "a", "tokens_in": 8, "tokens_out": 1},
        {"provider": "openai", "model": "b", "tokens_in": 8, "tokens_out": 1}]
    _, again = asyncio.run(concurrency.measure(specs, cache=cache, probe=probe, now=1000.0 + 60))
    assert again == [] and len(asked) == 2  # Plan, then Start: no second request
    asyncio.run(concurrency.measure(specs, cache=cache, probe=probe, now=1000.0 + concurrency.PROBE_TTL_SECONDS))
    assert len(asked) == 4


def test_a_probe_reads_the_limit_headers_and_its_tokens():
    class Raw:
        headers: ClassVar[dict] = {"x-ratelimit-limit-tokens": "2000000", "x-ratelimit-limit-requests": "5000"}

        def parse(self):
            return type("R", (), {"usage": type("U", (), {"prompt_tokens": 8, "completion_tokens": 1})()})()

    class Client:
        class chat:  # noqa: N801
            class completions:  # noqa: N801
                class with_raw_response:  # noqa: N801
                    @staticmethod
                    async def create(**kw):
                        return Raw()

    row = asyncio.run(sizing._probe_openai_compatible(Client(), "openai", "gpt-4.1"))
    assert row == {"tokens_in": 8, "tokens_out": 1, "tpm": 2_000_000, "rpm": 5000}


# --- during the run: slower on 429s, back up when they stop ---------------------------

class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def test_a_429_halves_the_requests_and_they_recover_afterwards():
    clock = Clock()
    g = rate_gate.Gate("openai/gpt-x", _clock=clock)
    g.asked, g.in_flight = 20, 20
    g.rate_limited(wait=5)
    assert g.allowed() == 10 and g.wait_until == 105.0 and "429" in g.reason
    g.rate_limited(wait=5)  # replies already under way do not cut it again
    assert g.allowed() == 10
    clock.t += 3
    g.rate_limited(wait=0)
    assert g.allowed() == 5
    rounds = 0
    while g.allowed() is not None:
        clock.t += 2.5
        for _ in range(g.allowed() or 1):
            g.recover()
        rounds += 1
        assert rounds < 50
    assert g.reason == "" and rounds >= 5  # back to what the stage asked for, gradually


def test_headers_saying_little_is_left_slow_it_down_and_plenty_speeds_it_up():
    clock = Clock()
    g = rate_gate.Gate("anthropic/claude-x", _clock=clock)
    g.asked, g.in_flight = 16, 16
    g.observe({"anthropic-ratelimit-output-tokens-remaining": "3000",
               "anthropic-ratelimit-output-tokens-limit": "80000"})
    assert g.allowed() == 12 and "4%" in g.reason
    g.observe({"x-unrelated": "1"})
    assert g.allowed() == 12
    clock.t += 3
    g.observe({"x-ratelimit-remaining-requests": "900", "x-ratelimit-limit-requests": "1000",
               "x-ratelimit-remaining-tokens": "500000", "x-ratelimit-limit-tokens": "1000000"})
    assert g.limit > 12


def test_an_account_without_credit_is_not_a_rate_limit():
    class QuotaError(Exception):
        status_code = 429

    assert rate_gate.is_rate_limited(QuotaError("Rate limit reached"))
    assert not rate_gate.is_rate_limited(QuotaError("You exceeded your current quota: insufficient_quota"))


class _BusyError(Exception):
    def __init__(self) -> None:
        super().__init__("Error code: 429 - rate_limit_exceeded")
        self.status_code = 429
        self.response = type("R", (), {"headers": {"retry-after": "0"}, "status_code": 429})()


class _Provider:
    """Refuses with 429 whenever more than `room` requests are in flight."""

    def __init__(self, room: int) -> None:
        self.room, self.in_flight, self.peak_after_refusal, self.refused = room, 0, 0, 0

    async def chat(self, **kw):
        self.in_flight += 1
        try:
            if self.in_flight > self.room:
                self.refused += 1
                raise _BusyError()
            if self.refused:
                self.peak_after_refusal = max(self.peak_after_refusal, self.in_flight)
            await asyncio.sleep(0.01)
            return ChatResult(text="{}", model=kw["model"], provider="openai", prompt_tokens=1, completion_tokens=1,
                              cost_usd=0.0)
        finally:
            self.in_flight -= 1


def _router(provider, retries: dict) -> LLMRouter:
    r = LLMRouter.__new__(LLMRouter)
    r.reset_counters()
    r._settings = None  # type: ignore[assignment]
    r._providers = {"openai": provider}
    r._tasks = {"entity_extract": {"provider": "openai", "model": "gpt-x", "max_tokens": 100, "timeout": 30}}
    r._retry = retries
    return r


def test_a_burst_of_429s_slows_the_stage_and_never_fails_it(monkeypatch):
    monkeypatch.setattr(rate_gate, "CUT_EVERY", 0.0)
    provider = _Provider(room=3)
    router = _router(provider, {"max_attempts": 2, "initial_wait_seconds": 0, "max_wait_seconds": 0})

    async def stage() -> tuple[list, int]:
        replies = await asyncio.gather(*(router.chat("entity_extract", system="s", user="u") for _ in range(30)))
        return replies, rate_gate.gate("openai", "gpt-x").cuts

    replies, cuts = asyncio.run(stage())
    assert len(replies) == 30  # far more 429s than max_attempts, and every request succeeded
    assert provider.refused > 2 and cuts > 0


def test_rate_limit_retries_end_only_after_the_patience_and_other_errors_after_max_attempts():
    provider = _Provider(room=0)
    router = _router(provider, {"max_attempts": 2, "initial_wait_seconds": 0, "max_wait_seconds": 0,
                                "rate_limit_patience_seconds": 0.3})
    from backend.app.services.llm_router import RateLimitedTooLongError

    with pytest.raises(RateLimitedTooLongError, match="gpt-x kept refusing"):
        asyncio.run(router.chat("entity_extract", system="s", user="u"))
    assert provider.refused > 2


def test_a_stage_that_ended_on_the_rate_limit_pauses_the_run(tmp_path):
    from backend.app.ingestion import engine

    log = tmp_path / "x.log"
    log.write_text("rate limited task=a try=3\nTraceback ...\nbackend.app.services.llm_router.RateLimitedTooLongError: "
                   "openai/gpt-x kept refusing\n", encoding="utf-8")
    e = engine.Engine.__new__(engine.Engine)
    e.folder, e.lost, e.gpu, e.request, e.memory_full = tmp_path, False, None, None, None
    problem = e._problem(1, log)
    assert problem["kind"] == "rate_limit" and "rate_limit" in engine._PAUSE
    log.write_text("rate limited task=a try=3\nValueError: something else\n", encoding="utf-8")
    assert e._problem(1, log)["kind"] == "error"  # an earlier 429 in the log does not decide


def test_the_run_page_gets_what_the_gates_allow_now(tmp_path, monkeypatch):
    monkeypatch.setenv("YEGI_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("YEGI_STAGE", "extract-entities")
    rate_gate._GATES.clear()

    async def go() -> None:
        g = rate_gate.gate("openai", "gpt-x")
        g.asked = 8
        g.rate_limited(0)

    asyncio.run(go())
    import json

    now = json.loads((tmp_path / rate_gate.STATUS_FILE).read_text(encoding="utf-8"))
    assert now["stage"] == "extract-entities"
    assert now["models"]["openai/gpt-x"]["allowed"] == 4
    assert "429" in now["models"]["openai/gpt-x"]["reason"]

    from backend.app.ingestion.api import _requests_now

    (tmp_path / "config.yaml").write_text("concurrency:\n  entity_extraction: 8\n  dedup: 4\n", encoding="utf-8")
    shown = _requests_now(tmp_path, "running")
    assert shown["values"] == {"entity_extraction": 8, "dedup": 4}
    assert shown["now"]["models"]["openai/gpt-x"]["allowed"] == 4
    assert _requests_now(tmp_path, "paused")["now"] is None


def test_deepinfra_reports_its_limits_and_a_quarter_of_its_requests_at_once_is_used():
    class Response:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {"rate_limit": 200, "tpm_rate_limit": 100_000_000}

    async def get(url):
        assert url == sizing.DEEPINFRA_RATE_LIMIT_URL
        return Response()

    limits = asyncio.run(sizing._deepinfra_account_limits("key", get=get))
    assert limits == {"concurrent": 200, "tpm": 100_000_000}
    sized = concurrency.size({("deepinfra", "Qwen/x"): limits}, _specs("Qwen/x", "deepinfra"), {}, FREE)
    assert sized["entity_extraction"] == {"value": 50, "limited_by": "Qwen/x 200 requests at once (a quarter of it)",
                                          "used_in": "extract-entities"}


def test_a_supervised_program_also_speeds_back_up_after_a_rate_limit(monkeypatch):
    from backend.app.services import supervised

    monkeypatch.setattr(supervised, "RECOVER_EVERY", 0.0)
    monkeypatch.setattr(supervised._State, "limit", 2)
    monkeypatch.setattr(supervised._State, "asked", 5)
    monkeypatch.setattr(supervised._State, "lowered_at", 0.0)
    seen = []
    for _ in range(5):
        supervised._recover()
        seen.append(supervised._State.limit)
    assert seen == [3, 4, None, None, None]
