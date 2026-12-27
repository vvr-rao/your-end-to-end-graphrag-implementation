"""Automatic concurrency (M7e): each run sizes its requests at a time from the
provider's rate limits, this machine and the database, and slows down while the
provider is near its limit. No paid calls: limits come from made-up headers."""
from __future__ import annotations

import argparse
import asyncio
import json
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
# A machine that bounds nothing in these tests: 1,000 CPUs, memory unknown.
FREE = concurrency.Machine(memory_mb=None, cpus=1000, connections=None)
ROOM = 1000 * concurrency.CALLS_PER_CPU


def _specs(model: str = "gpt-x", provider: str = "openai") -> dict[str, dict]:
    tasks = {t for ts in sizing.STAGE_TASKS.values() for t in ts}
    return {t: {"provider": provider, "model": model, "max_tokens": 32768} for t in tasks}


# "seconds": the probe's measured round trip.
HIGH = {("openai", "gpt-x"): {"tpm": 30_000_000, "rpm": 10_000, "seconds": 0.8}}
LOW = {("openai", "gpt-x"): {"tpm": 200_000, "rpm": 500, "seconds": 0.8}}


def _measured(seconds: float, model: str = "gpt-x", provider: str = "openai") -> dict[str, dict]:
    """Earlier runs' measurements for every task: `seconds` and the typical tokens."""
    out = {}
    for t, spec in _specs(model, provider).items():
        tin, tout, _ = sizing.call_shape(t, spec)
        out[f"{provider}/{model}/{t}"] = {"n": 50, "seconds": seconds, "tokens_in": tin, "tokens_out": tout}
    return out


# --- sized from the rate limits --------------------------------------------------
#
# `start`: what the rate limits allow at 70% (rate_gate.TARGET); `value`: the
# ceiling (machine, database, a provider's requests at once) the step's workers are sized to and
# the gate may rise to while the provider's headers show room.

def test_a_high_tier_key_starts_with_many_requests_at_once_and_a_low_tier_with_few():
    shapes = _measured(60.0)
    high = concurrency.size(HIGH, _specs(), {}, FREE, shapes=shapes)
    low = concurrency.size(LOW, _specs(), {}, FREE, shapes=shapes)
    for knob in ("summarization", "entity_extraction", "artifact_generation", "chunk_classification",
                 "class_proposal"):
        assert high[knob]["start"] >= 8 * low[knob]["start"], knob
    # 70% of the limit: 200k TPM, a request of `tokens` every 60 s per slot
    tin, tout, _ = sizing.call_shape("entity_extract", _specs()["entity_extract"])
    assert low["entity_extraction"]["start"] <= int(0.70 * 200_000 / (tin + tout)) + 1
    assert low["entity_extraction"]["limited_by"].startswith("gpt-x TPM 200k at 70%")
    # the ceiling is the machine only, never a rate limit or a fixed number
    assert low["entity_extraction"]["value"] == high["entity_extraction"]["value"] == ROOM

def test_deepinfras_requests_at_once_cap_the_ceiling_not_the_start():
    """DeepInfra states 200 requests at once and 1.1M tokens a minute for the account.
    Large requests read with the probe's quick round trip start low, but the ceiling
    is 70% of the 200, so the gate can climb to it (found in a live run 2026-12-26:
    the start was used as the ceiling and every step stayed at 1-2)."""
    lim = {("deepinfra", "Qwen/X"): {"tpm": 1_100_000, "concurrent": 200, "seconds": 0.8}}
    sized = concurrency.size(lim, _specs("Qwen/X", "deepinfra"), {}, FREE)
    for knob in ("class_proposal", "entity_extraction", "summarization"):
        assert sized[knob]["start"] < 140, knob
        assert sized[knob]["value"] == 140, knob
        assert sized[knob]["ceiling_by"] == "Qwen/X 200 requests at once at 70%", knob


def test_anthropic_input_and_output_limits_are_named():
    specs = _specs("claude-x", "anthropic")
    shapes = {f"anthropic/claude-x/{t}": {"n": 9, "seconds": 60.0, "tokens_in": 1000, "tokens_out": 3000}
              for t in specs}
    sized = concurrency.size({("anthropic", "claude-x"): {"itpm": 2_000_000, "otpm": 40_000, "rpm": 4000}},
                             specs, {}, FREE, shapes=shapes)
    assert sized["entity_extraction"]["limited_by"].startswith("claude-x output tokens per minute 40k at 70%")
    assert sized["entity_extraction"]["start"] == int(40_000 / 3000 * 0.70)

def test_measured_seconds_start_a_slow_task_higher_and_nothing_measured_starts_low():
    """At 3 minutes a request a slot uses a third of the limit a 1-minute one uses:
    three times as many fit. Nothing measured: the probe's short round trip, so low."""
    one = concurrency.size(LOW, _specs(), {}, FREE, shapes=_measured(60.0))["entity_extraction"]
    three = concurrency.size(LOW, _specs(), {}, FREE, shapes=_measured(180.0))["entity_extraction"]
    first = concurrency.size(LOW, _specs(), {}, FREE)["entity_extraction"]
    assert three["start"] >= 3 * one["start"] - 2
    assert "measured 180 s a request" in three["limited_by"]
    assert first["start"] < one["start"] and "estimated from a first probe, then adjusted from the replies" in first["limited_by"]

def test_a_rented_gpu_starts_at_one_and_grows_from_its_replies_to_the_machines_ceiling():
    gpu = concurrency.size({("modal", "modal/qwen27b"): {"rented": True}}, _specs("modal/qwen27b", "modal"), {},
                           FREE)["entity_extraction"]
    assert gpu["start"] == 1 and gpu["value"] == ROOM
    assert "a rented GPU has no rate limit: starts at 1 and rises from the provider's replies" == gpu["limited_by"]

def test_a_model_whose_limits_could_not_be_read_starts_at_one_and_says_why():
    sized = concurrency.size({("openai", "gpt-x"): {"error": "AuthenticationError: bad key"}}, _specs(), {}, FREE)
    assert sized["entity_extraction"]["start"] == 1
    assert sized["entity_extraction"]["limited_by"] == (
        "openai/gpt-x limits not read (AuthenticationError: bad key): starts at 1 and rises from the provider's "
        "replies")

def test_low_memory_wins_over_a_high_tier():
    box = concurrency.Machine(memory_mb=40, cpus=8, connections=64)
    sized = concurrency.size(HIGH, _specs(), {}, box)
    assert sized["entity_extraction"] == {"start": 40 // concurrency.CALL_MB, "value": 40 // concurrency.CALL_MB,
                                          "limited_by": "memory: 40 MB free for the run",
                                          "ceiling_by": "memory: 40 MB free for the run",
                                          "used_in": "extract-entities",
                                          "model_starts": {"openai/gpt-x": 40 // concurrency.CALL_MB}}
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
    """Connections bound only the stages that hold one while waiting for a reply.
    extract-entities and generate-artifacts hold none during an LLM call."""
    box = concurrency.Machine(memory_mb=100_000, cpus=1, connections=12, connections_why="database connections: 12")
    sized = concurrency.size(HIGH, _specs(), {}, box)
    assert (sized["evaluation"]["value"], sized["evaluation"]["ceiling_by"]) == (12, "database connections: 12")
    assert sized["table_sql"]["value"] == 10
    for knob in ("entity_extraction", "artifact_generation", "summarization"):
        assert (sized[knob]["value"], sized[knob]["ceiling_by"]) == (concurrency.CALLS_PER_CPU, "CPUs: 1"), knob


def test_database_connections_are_what_the_server_has_free():
    n, why = concurrency.database_connections((300, 30), None)
    assert (n, why) == (260, "database connections: 270 of 300 free")  # no 64 of ours
    assert concurrency.database_connections((100, 30), 12) == (
        12, "database.pool_size + max_overflow on a pooled server: 12")
    assert concurrency.database_connections(None, None) == (None, "")


def test_a_number_in_config_yaml_never_decides_a_run():
    numbers = {"concurrency": {k: 3 for k in concurrency.KNOBS}, "expansion": {"max_concurrent_llm_calls": 2}}
    assert concurrency.size(HIGH, _specs(), numbers, FREE) == concurrency.size(HIGH, _specs(), {}, FREE)

def test_the_plan_says_where_each_setting_starts_and_how_far_it_may_rise():
    sized = concurrency.size(LOW, _specs(), {}, FREE, shapes=_measured(60.0))
    shown = "\n".join(concurrency.lines(sized, _specs()))
    n = sized["entity_extraction"]["start"]
    assert (f"entity_extraction: {n} at first, limited by gpt-x TPM 200k at 70%" in shown
            and f"up to {ROOM} while the provider says there is room (CPUs: 1000)" in shown)

def test_each_step_gets_its_models_start_and_ceiling():
    sized = concurrency.size(LOW, _specs(), {}, FREE)
    steps = concurrency.starts(sized, _specs())
    assert steps["extract-entities"]["openai/gpt-x"] == {"start": sized["entity_extraction"]["start"],
                                                         "ceiling": sized["entity_extraction"]["value"]}
    expand = steps["expand-ontology"]["openai/gpt-x"]
    assert expand["start"] == min(sized[k]["start"] for k in ("summarization", "chunk_classification",
                                                               "class_proposal", "dedup", "class_judges",
                                                               "table_mining"))
    assert "openai/gpt-x" in steps["*"]


def test_each_model_in_a_step_starts_from_its_own_limits():
    """One setting can cover tasks on two providers (table_profile: table_lookups on
    Groq, table_profile on OpenAI). The slow one must not set the other's start (found
    live 2026-12-26: gpt-6.2-sol at 40M TPM started at 1 beside Groq's 250k)."""
    specs = _specs()
    for t in sizing.STAGE_TASKS["table_profile"][1:]:
        specs[t] = {"provider": "groq", "model": "g-small", "max_tokens": 32768}
    limits = {**HIGH, ("groq", "g-small"): {"tpm": 250_000, "seconds": 0.8}}
    shapes = {**_measured(60.0), **_measured(60.0, "g-small", "groq")}
    sized = concurrency.size(limits, specs, {}, FREE, shapes=shapes)
    step = concurrency.starts(sized, specs)["load-tables"]
    assert step["openai/gpt-x"]["start"] > 8 * step["groq/g-small"]["start"]
    assert sized["table_profile"]["start"] == step["groq/g-small"]["start"]  # the plan names the lowest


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


def test_the_shipped_config_has_no_concurrency_number():
    config = yaml.safe_load((ROOT / "config" / "config.example.yaml").read_text(encoding="utf-8"))
    assert "concurrency" not in config
    assert "max_concurrent_llm_calls" not in (config.get("expansion") or {})
    assert "concurrency" not in (config.get("summarization") or {})

@pytest.mark.parametrize("tier", [HIGH, LOW])
def test_a_run_reads_the_sized_values_never_a_default(tier, tmp_path, monkeypatch):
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
        # the older key concept grouping and the classification audit read
        assert cfg["expansion"]["max_concurrent_llm_calls"] == sized["class_proposal"]["value"]
        assert "concurrency" not in (cfg.get("summarization") or {})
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


def test_a_groq_probe_reads_its_tokens_from_the_async_response_and_no_daily_rpm():
    """The groq SDK's async raw response parses with `await` (found live 2026-12-26:
    the probe read the headers but 0 tokens, so the ledger had no row for it)."""
    class Raw:
        headers: ClassVar[dict] = {"x-ratelimit-limit-tokens": "250000", "x-ratelimit-limit-requests": "500000"}

        async def parse(self):
            return type("R", (), {"usage": type("U", (), {"prompt_tokens": 36, "completion_tokens": 1})()})()

    class Client:
        class chat:  # noqa: N801
            class completions:  # noqa: N801
                class with_raw_response:  # noqa: N801
                    @staticmethod
                    async def create(**kw):
                        return Raw()

    row = asyncio.run(sizing._probe_openai_compatible(Client(), "groq", "qwen/qwen3.8-27b"))
    assert row == {"tokens_in": 36, "tokens_out": 1, "tpm": 250_000, "rpm": None}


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
    assert g.limit == 12  # outside a run the gate never raises on headers...
    g.recover()
    assert g.limit > 12  # ...it only returns to the stage's own number


HEALTHY_HEADERS = {"x-ratelimit-remaining-requests": "9000", "x-ratelimit-limit-requests": "10000",
                   "x-ratelimit-remaining-tokens": "1800000", "x-ratelimit-limit-tokens": "2000000"}


def _slow_gate(clock: Clock, *, ceiling: int) -> rate_gate.Gate:
    """A run's gate for a slow, large task: 2 minutes and 10k tokens a request."""
    g = rate_gate.Gate("openai/gpt-x", "openai", start=4, ceiling=ceiling, _clock=clock)
    for _ in range(20):
        g.measured("class_proposal", 120.0, 6_000, 4_000)
    return g


def _replies(g: rate_gate.Gate, clock: Clock, headers: dict, rounds: int) -> list[int]:
    seen = []
    for _ in range(rounds):
        clock.t += 3
        for _ in range(g.allowed() or 1):
            g.observe(headers)
        seen.append(g.allowed())
    return seen


def test_a_slow_tasks_number_rises_while_the_headers_show_room():
    """2M TPM, 10k tokens and 2 minutes a request: 70% allows 0.7 * 2M / (0.5 * 10k) = 280
    at once. The plan started at 4; the gate climbs to the ceiling, not beyond."""
    clock = Clock()
    g = _slow_gate(clock, ceiling=64)
    assert g.allowed() == 4
    _replies(g, clock, HEALTHY_HEADERS, 1)
    assert g.target() == 280
    seen = _replies(g, clock, HEALTHY_HEADERS, 30)
    assert seen == sorted(seen) and seen[-1] == 64 and g.raises > 0


def test_it_never_passes_its_ceiling():
    clock = Clock()
    g = _slow_gate(clock, ceiling=6)  # the machine's ceiling
    assert max(_replies(g, clock, HEALTHY_HEADERS, 30)) == 6


def test_it_stops_at_70_percent_of_the_limit_when_that_is_lower_than_the_ceiling():
    clock = Clock()
    g = _slow_gate(clock, ceiling=1000)
    seen = _replies(g, clock, HEALTHY_HEADERS, 60)
    assert seen[-1] == 280


def test_it_falls_on_a_429_and_on_little_left_then_rises_again():
    clock = Clock()
    g = _slow_gate(clock, ceiling=64)
    _replies(g, clock, HEALTHY_HEADERS, 30)
    clock.t += 3
    g.rate_limited(wait=0)
    assert g.allowed() == 32 and g.refusals == 1
    clock.t += 3
    g.observe({**HEALTHY_HEADERS, "x-ratelimit-remaining-tokens": "100000"})  # 5% left
    assert g.allowed() == 24
    assert _replies(g, clock, HEALTHY_HEADERS, 30)[-1] == 64


def test_groqs_request_headers_count_a_day_and_never_drive_the_gate():
    """Late in the day little of Groq's daily requests is left; its tokens per minute decide."""
    groq = {"x-ratelimit-remaining-requests": "200", "x-ratelimit-limit-requests": "14400",  # per day
            "x-ratelimit-remaining-tokens": "5500", "x-ratelimit-limit-tokens": "6000"}  # per minute
    assert rate_gate.share_left(groq, "groq") == pytest.approx(5500 / 6000)
    assert rate_gate.limits_of(groq, "groq") == {"tokens": 6000.0}
    assert rate_gate.share_left(groq, "openai") == pytest.approx(200 / 14400)  # the same pair is per minute there
    clock = Clock()
    g = rate_gate.Gate("groq/llama", "groq", start=2, ceiling=8, _clock=clock)
    for _ in range(5):
        g.measured("chunk_classification", 30.0, 500, 100)
    seen = _replies(g, clock, groq, 20)
    assert g.cuts == 0 and seen[-1] == min(8, int(0.7 * 6000 / (2 * 600)))
    low = {**groq, "x-ratelimit-remaining-tokens": "300"}
    clock.t += 3
    g.observe(low)
    assert g.cuts == 1


def test_a_run_gate_takes_its_start_and_ceiling_from_the_plan(tmp_path, monkeypatch):
    import json

    (tmp_path / rate_gate.START_FILE).write_text(json.dumps({
        "extract-entities": {"openai/gpt-x": {"start": 7, "ceiling": 40}},
        "*": {"openai/gpt-x": {"start": 3, "ceiling": 9}}}), encoding="utf-8")
    monkeypatch.setenv("YEGI_RUN_DIR", str(tmp_path))
    for stage, want in (("extract-entities", (7, 40)), ("test: extract-entities", (7, 40)), ("enrich-geo", (3, 9))):
        monkeypatch.setenv("YEGI_STAGE", stage)
        rate_gate._GATES.clear()
        g = rate_gate.gate("openai", "gpt-x")
        assert (g.start, g.ceiling, g.allowed()) == (*want, want[0])
    rate_gate._GATES.clear()


def test_measured_requests_are_saved_for_the_next_plan(tmp_path):
    import json

    status = tmp_path / rate_gate.STATUS_FILE
    cache = tmp_path / "cache" / rate_gate.SHAPES_FILE
    status.write_text(json.dumps({"models": {"openai/gpt-x": {"measured": {
        "entity_extract": {"n": 10, "seconds": 30.0, "tokens_in": 9000, "tokens_out": 1000}}}}}), encoding="utf-8")
    assert rate_gate.save_shapes(status, cache) == 1
    status.write_text(json.dumps({"models": {"openai/gpt-x": {"measured": {
        "entity_extract": {"n": 30, "seconds": 70.0, "tokens_in": 9000, "tokens_out": 3000}}}}}), encoding="utf-8")
    rate_gate.save_shapes(status, cache)
    saved = rate_gate.load_shapes(cache)["openai/gpt-x/entity_extract"]
    assert (saved["n"], saved["seconds"], saved["tokens_out"]) == (40, 60.0, 2500.0)


def test_the_router_measures_every_reply_for_its_gate():
    provider = _Provider(room=100)
    router = _router(provider, {"max_attempts": 2, "initial_wait_seconds": 0, "max_wait_seconds": 0})

    async def go():
        await asyncio.gather(*(router.chat("entity_extract", system="s", user="u") for _ in range(5)))
        return rate_gate.gate("openai", "gpt-x")

    g = asyncio.run(go())
    shape = g.shapes["entity_extract"].mean()
    # >= 0: Windows' monotonic clock ticks every ~15 ms, so a fake reply can measure 0.0 s
    assert shape["n"] == 5 and shape["seconds"] >= 0 and shape["tokens_in"] == 1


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


def test_deepinfra_reports_its_limits_and_70_percent_of_its_requests_at_once_is_the_most():
    class Response:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {"rate_limit": 100, "tpm_rate_limit": 100_000_000}

    async def get(url):
        assert url == sizing.DEEPINFRA_RATE_LIMIT_URL
        return Response()

    limits = asyncio.run(sizing._deepinfra_account_limits("key", get=get))
    assert limits == {"concurrent": 100, "tpm": 100_000_000}
    sized = concurrency.size({("deepinfra", "Qwen/x"): limits}, _specs("Qwen/x", "deepinfra"), {}, FREE,
                             shapes=_measured(60.0, "Qwen/x", "deepinfra"))
    assert sized["entity_extraction"]["value"] == 70  # a provider limit on requests in flight: hard
    assert sized["entity_extraction"]["start"] == 70
    assert sized["entity_extraction"]["limited_by"].startswith("Qwen/x 100 requests at once at 70%")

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


def test_without_limit_headers_a_run_gate_grows_from_its_replies_and_halves_on_a_429():
    """DeepInfra serverless or limits that could not be read: one more per round."""
    clock = Clock()
    g = rate_gate.Gate("deepinfra/Qwen/x", "deepinfra", start=1, ceiling=12, _clock=clock)
    seen = []
    for _ in range(40):
        clock.t += 3
        for _ in range(g.allowed() or 1):
            g.recover()
        seen.append(g.allowed())
    assert seen == sorted(seen) and seen[-1] == 12  # never past the machine's ceiling
    clock.t += 3
    g.rate_limited(0)
    assert g.allowed() == 6


# --- a rented GPU: it queues instead of answering 429 ----------------------------------


def _gpu(ceiling: int = 64, clock: Clock | None = None) -> rate_gate.Gate:
    return rate_gate.Gate("modal/modal/qwen27b", "modal", start=1, ceiling=ceiling, queues=True,
                          _clock=clock or Clock())


def _round(g: rate_gate.Gate, clock: Clock, tokens_per_second: float, seconds: float) -> None:
    """One round at the gate's level: as many replies as allowed, arriving over
    `seconds`, carrying `tokens_per_second` in total."""
    n = max(2, g.allowed())
    for _ in range(n):
        clock.t += seconds / n
        g.measured("entity_extract", seconds, int(tokens_per_second * seconds / n), 0)


def test_a_rented_gpu_rises_while_throughput_rises_and_stops_where_it_stops():
    """A GPU serving 300 tokens/s per request up to 8 at once, then flat: the gate
    settles at the first level it tried past 8 (1, 2, 3, 4, 6, 9, 13: 9), not at
    the machine's ceiling of 64."""
    clock = Clock()
    g = _gpu(64, clock)
    levels = []
    for _ in range(14):
        n = g.allowed()
        _round(g, clock, 300 * min(n, 8), seconds=10.0)
        levels.append(g.allowed())
    assert max(levels) < 64 and g.allowed() == 9
    assert g.best[0] == 9 and "throughput stopped rising above 9 at once" in g.reason
    g.recover()  # the "+1 until a 429" climb is off for a rented GPU
    assert g.allowed() == 9


def test_a_rented_gpu_backs_off_when_replies_slow_down_sharply():
    clock = Clock()
    g = _gpu(64, clock)
    for n_tps in (300, 600, 900):  # 1 -> 2 -> 3 -> 4
        _round(g, clock, n_tps, seconds=10.0)
    best = g.best
    assert g.allowed() > best[0]
    _round(g, clock, best[1], seconds=10.0 * 3)  # same throughput, replies 3x slower
    assert g.allowed() <= best[0] and "requests were waiting on the GPU" in g.reason


def test_a_rented_gpu_tries_higher_again_after_settling():
    clock = Clock()
    g = _gpu(64, clock)
    for _ in range(6):
        _round(g, clock, 300 * min(g.allowed(), 4), seconds=10.0)
    assert g.allowed() == 4
    tried = 0
    for _ in range(rate_gate.QUEUE_RETRY + 1):
        _round(g, clock, 1200, seconds=10.0)
        if g.allowed() > 4:  # one more try after QUEUE_RETRY rounds at the best level
            tried += 1
            break
    assert tried == 1
    _round(g, clock, 1200, seconds=10.0)  # nothing gained: back to the best level
    assert g.allowed() == 4


def test_a_rented_gpu_halves_on_a_timeout_and_never_passes_the_servers_own_most(monkeypatch, tmp_path):
    clock = Clock()
    g = _gpu(64, clock)
    for _ in range(8):
        _round(g, clock, 300 * g.allowed(), seconds=10.0)  # keeps improving
    high = g.allowed()
    clock.t += 5
    g.timed_out()
    assert g.allowed() == max(1, high // 2) and "timed out" in g.reason

    # the server's max_num_seqs, from the rental, is the ceiling
    (tmp_path / rate_gate.START_FILE).write_text(json.dumps(
        {"*": {"modal/modal/qwen27b": {"start": 1, "ceiling": 96}}}), encoding="utf-8")
    monkeypatch.setenv("YEGI_RUN_DIR", str(tmp_path))
    monkeypatch.setenv(rate_gate.GPU_MAX_ENV, "6")
    rate_gate._GATES.clear()
    try:
        gpu = rate_gate.gate("modal", "modal/qwen27b")
        assert gpu.queues and gpu.ceiling == 6
        gpu._clock = clock
        for _ in range(10):
            _round(gpu, clock, 300 * gpu.allowed(), seconds=10.0)
        assert gpu.allowed() == 6
        assert not rate_gate.gate("openai", "gpt-x").queues
    finally:
        rate_gate._GATES.clear()


def test_the_rented_servers_own_most_reaches_the_steps(tmp_path):
    """Modal records the server's max_num_seqs; a DeepInfra deployment reports
    its max_concurrent_requests. Either becomes YEGI_GPU_MAX_REQUESTS."""
    import asyncio as aio

    from backend.app.gpu.deepinfra import DeepInfraGpu
    from backend.app.gpu.providers import Endpoint

    gpu = DeepInfraGpu("k", max_requests=64)

    async def rows():
        return [{"deploy_id": "d1", "status": "running", "model_name": "u/yegi-x",
                 "standard_args": {"max_concurrent_requests": 24}}]

    gpu._list = rows
    assert aio.run(gpu.endpoint("d1")).max_requests == 24

    from backend.app.ingestion.gpu_steps import GpuSteps

    steps = GpuSteps.__new__(GpuSteps)
    steps.engine = type("E", (), {"folder": tmp_path})()
    (tmp_path / "models.yaml").write_text("tasks: {}\n", encoding="utf-8")
    steps._use(Endpoint("modal", base_url="http://x/v1", max_requests=12), "key")
    assert steps.env[rate_gate.GPU_MAX_ENV] == "12"
