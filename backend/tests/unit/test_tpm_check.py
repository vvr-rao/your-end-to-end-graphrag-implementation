"""The concurrency gate sizes each STAGE from the models that stage really calls.

It used to bucket models by a TPM threshold (>= 5M = "mini tier"). On an
account where gpt-4.1 has 30M TPM that put every model in the mini bucket, so
class_proposal / dedup got no suggestion at all -- and the mini suggestion was
applied to extract-entities even though its orphan check runs on gpt-4.1. In
Anthropic mode it probed OpenAI models, because it only looked at OpenAI tasks.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location("tpm_check", ROOT / "scripts" / "tpm_check.py")
tpm = importlib.util.module_from_spec(_SPEC)
sys.modules["tpm_check"] = tpm
_SPEC.loader.exec_module(tpm)  # type: ignore[union-attr]

PRESETS = [
    "config/models.example.yaml",
    "config/models.openai.example.yaml", "config/models.groq.example.yaml",
    "config/models.anthropic.example.yaml",
    "config/models.deepinfra.example.yaml",
]

# The modules whose LLM calls run under each stage's semaphore.
STAGE_MODULES = {
    "entity_extraction": ["backend/app/services/db_entity_extract.py"],
    "artifact_generation": [
        "backend/app/services/db_artifact_gen.py",
        "backend/app/services/db_artifact_rollup.py",
        "backend/app/services/db_insight_gen.py",
    ],
    "summarization": ["backend/app/services/evaluated_summarizer.py"],
    "evaluation": ["backend/app/services/eval_judge.py"],
    "table_profile": ["backend/app/services/structured/profiler.py"],
}


def _tasks(preset: str) -> dict:
    return yaml.safe_load((ROOT / preset).read_text())["tasks"]


# --------------------------------------------------------------------------
# The mapping must not drift from models.yaml or from the code.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("preset", PRESETS)
def test_every_mapped_task_is_routed_in_every_preset(preset):
    routed = _tasks(preset)
    missing = [t for ts in tpm.STAGE_TASKS.values() for t in ts if t not in routed]
    assert not missing, f"{preset} does not route: {missing}"


@pytest.mark.parametrize("stage", sorted(STAGE_MODULES))
def test_every_task_a_stage_calls_is_mapped_to_it(stage):
    """A task missing from STAGE_TASKS is a model the gate never checks, so a
    stage could be sized from a loose limit while one of its calls sits on a
    tight one -- exactly how extract-entities' gpt-4.1 orphan check was missed."""
    all_tasks = set(_tasks("config/models.example.yaml"))
    used: set[str] = set()
    for mod in STAGE_MODULES[stage]:
        src = (ROOT / mod).read_text()
        used |= {t for t in all_tasks if re.search(r"[\"']%s[\"']" % re.escape(t), src)}
        # rollup builds f"{_fam}_evaluate" / f"{_fam}_revise"
        for fam in re.findall(r"_fam = \"(\w+)\"", src) + re.findall(r"else \"(\w+)\"", src):
            used |= {f"{fam}_evaluate", f"{fam}_revise"} & all_tasks
    unmapped = sorted(used - set(tpm.STAGE_TASKS[stage]))
    assert not unmapped, f"{stage} calls {unmapped} but STAGE_TASKS omits them"


# --------------------------------------------------------------------------
# suggest(): each provider's limit shape
# --------------------------------------------------------------------------

def test_unknown_limits_are_not_treated_as_unlimited():
    assert tpm.suggest({}, 8192) is None
    assert tpm.suggest({"rpm": 10_000}, 8192) is None


def test_openai_combined_tpm_and_rpm():
    # 10M TPM at 25% over 20k-token calls -> 125; RPM 500 at 25% -> 125.
    assert tpm.suggest({"tpm": 10_000_000, "rpm": 500}, 8_000) == 125
    # A tight RPM binds even with TPM to spare.
    assert tpm.suggest({"tpm": 150_000_000, "rpm": 40}, 8_000) == 10


def test_anthropic_meters_input_and_output_separately():
    lim = {"itpm": 2_000_000, "otpm": 400_000, "rpm": 4_000}
    # input: 2M*.25/12k = 41; output: 400k*.25/4096 = 24 -> output binds
    assert tpm.suggest(lim, 4_096) == 24


def test_the_suggestion_is_capped():
    assert tpm.suggest({"tpm": 10**12, "rpm": 10**9}, 1_000) == tpm.MAX_SUGGESTION


def test_large_output_calls_are_capped_even_with_tpm_to_spare():
    """class_proposal / match_dedup (32k output on gpt-4.1): TPM alone says 128
    on a 30M account, but concurrent large calls throttle."""
    assert tpm.suggest({"tpm": 30_000_000, "rpm": 10_000}, 12_000, large=True) == tpm.LARGE_CALL_CAP
    assert tpm.call_shape("class_proposal", {"max_tokens": 64_000})[2] is True
    assert tpm.call_shape("entity_extract", {"max_tokens": 64_000})[2] is False


def test_sizing_uses_typical_reply_not_the_max_tokens_ceiling():
    """Claude 5.5 tasks carry max_tokens 64,000 because thinking counts against
    it; sizing on that ceiling suggested 1-3 workers for every Anthropic stage."""
    lim = {"itpm": 2_000_000, "otpm": 400_000, "rpm": 4_000}
    tin, tout, large = tpm.call_shape("entity_extract", {"max_tokens": 64_000})
    assert tout == tpm.OUTPUT_TOKENS_PER_CALL
    assert tpm.suggest(lim, tout, tin, large) > 16
    # a cap below the typical reply still wins
    assert tpm.call_shape("class_proposal", {"max_tokens": 4_096})[1] == 4_096


def test_large_input_tasks_are_sized_on_their_input():
    """table_query_select carries ~100k tokens of table catalogs per call."""
    lim = {"itpm": 2_000_000, "otpm": 400_000, "rpm": 4_000}
    tin, tout, large = tpm.call_shape("table_query_select", {"max_tokens": 64_000})
    assert tin >= 90_000
    assert tpm.suggest(lim, tout, tin, large) == int(2_000_000 * tpm.TARGET_UTILISATION / tin)


@pytest.mark.parametrize("stage", sorted(tpm.STAGE_TASKS))
def test_every_stage_is_a_concurrency_key_the_code_reads(stage):
    """--apply writes concurrency.<stage>; a key no code reads is a silent no-op
    (the structured-data stage was once written as `structured_data`, while
    the profiler reads `table_profile`)."""
    src = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "backend").rglob("*.py")
                    if "tests" not in p.parts)
    assert re.search(r"[\"']" + re.escape(stage) + r"[\"']", src), stage


# --------------------------------------------------------------------------
# stage_suggestions(): a stage is bound by its TIGHTEST task
# --------------------------------------------------------------------------

def test_a_mixed_stage_is_bound_by_its_tight_model(monkeypatch):
    specs = {
        "entity_extract": {"provider": "openai", "model": "mini", "max_tokens": 8192},
        "relationship_orphan_check": {"provider": "openai", "model": "big",
                                      "max_tokens": 8192},
    }
    monkeypatch.setattr(tpm, "_task_specs", lambda: specs)
    monkeypatch.setattr(tpm, "STAGE_TASKS", {"entity_extraction": tuple(specs)})
    limits = {
        ("openai", "mini"): {"tpm": 150_000_000, "rpm": 30_000},
        ("openai", "big"): {"tpm": 1_000_000, "rpm": 10_000},
    }
    sg = tpm.stage_suggestions(limits)["entity_extraction"]
    assert sg["task"] == "relationship_orphan_check"
    tin, tout, large = tpm.call_shape("relationship_orphan_check", specs["relationship_orphan_check"])
    assert sg["value"] == tpm.suggest(limits[("openai", "big")], tout, tin, large)


def test_a_failed_probe_is_reported_not_guessed(monkeypatch):
    specs = {"entity_extract": {"provider": "anthropic", "model": "haiku",
                                "max_tokens": 4096}}
    monkeypatch.setattr(tpm, "_task_specs", lambda: specs)
    monkeypatch.setattr(tpm, "STAGE_TASKS", {"entity_extraction": ("entity_extract",)})
    sg = tpm.stage_suggestions(
        {("anthropic", "haiku"): {"error": "ANTHROPIC_API_KEY not set"}}
    )["entity_extraction"]
    assert sg["value"] is None
    assert sg["unknown"] == ["entity_extract (anthropic/haiku)"]


def test_models_in_use_includes_every_provider(monkeypatch):
    specs = {
        "entity_extract": {"provider": "anthropic", "model": "claude-haiku-4-5"},
        "chunk_classification": {"provider": "groq", "model": "llama"},
        "artifact_chunk_extract": {"provider": "openai", "model": "gpt-4o-mini"},
    }
    monkeypatch.setattr(tpm, "_task_specs", lambda: specs)
    assert set(tpm._models_in_use()) == {
        ("anthropic", "claude-haiku-4-5"), ("groq", "llama"), ("openai", "gpt-4o-mini"),
    }


# --------------------------------------------------------------------------
# apply_concurrency(): writes values, keeps the file's comments
# --------------------------------------------------------------------------

_CFG = """\
chunking:
  streaming_batch_size: 8

# Why these numbers: measured 2026-09-26.
concurrency:
  # mini tier
  summarization: 64   # measured ok
  entity_extraction: 12

database:
  pool_size: 10
"""


def test_apply_updates_in_place_and_keeps_comments(tmp_path):
    f = tmp_path / "config.yaml"
    f.write_text(_CFG)
    changes = tpm.apply_concurrency(f, {"entity_extraction": 64, "summarization": 64})
    out = f.read_text()
    assert "  entity_extraction: 64\n" in out
    assert "  summarization: 64   # measured ok\n" in out
    assert "# Why these numbers: measured 2026-09-26." in out
    assert "  # mini tier\n" in out
    assert changes == ["concurrency.entity_extraction: 12 -> 64"]
    assert yaml.safe_load(out)["database"] == {"pool_size": 10}


def test_apply_keeps_non_ascii_comments_byte_for_byte(tmp_path):
    """config.yaml comments carry dashes, arrows and accents; the edit reads and
    writes UTF-8 whatever the machine's locale (Windows defaults to cp1252)."""
    f = tmp_path / "config.yaml"
    text = _CFG.replace("measured ok", "measured ok \u2014 \u2192 \u2265 caf\u00e9 \u0101")
    f.write_bytes(text.encode("utf-8"))
    tpm.apply_concurrency(f, {"entity_extraction": 64})
    out = f.read_bytes().decode("utf-8")
    assert "measured ok \u2014 \u2192 \u2265 caf\u00e9 \u0101" in out
    assert "  entity_extraction: 64\n" in out


@pytest.mark.parametrize("nl", ["\n", "\r\n"])
def test_apply_keeps_the_files_line_endings(tmp_path, nl):
    """A LF config stays LF on Windows and a CRLF one stays CRLF, including
    edited and added lines (a translated file would show every line changed)."""
    f = tmp_path / "config.yaml"
    f.write_bytes(_CFG.replace("\n", nl).encode("utf-8"))
    tpm.apply_concurrency(f, {"entity_extraction": 64, "brand_new_stage": 3})
    out = f.read_bytes().decode("utf-8")
    assert f"  entity_extraction: 64{nl}" in out
    assert f"  brand_new_stage: 3{nl}" in out
    other = "\r\n" if nl == "\n" else None
    if other:
        assert other not in out
    else:
        assert out.count("\n") == out.count("\r\n")


def test_apply_adds_missing_keys_inside_the_block(tmp_path):
    f = tmp_path / "config.yaml"
    f.write_text(_CFG)
    tpm.apply_concurrency(f, {"dedup": 16})
    parsed = yaml.safe_load(f.read_text())
    assert parsed["concurrency"]["dedup"] == 16
    assert parsed["database"] == {"pool_size": 10}


def test_set_rejects_an_unknown_stage():
    with pytest.raises(SystemExit):
        tpm._parse_sets(["--set", "entity_extractoin=64"])
    assert tpm._parse_sets(["--set", "dedup=8", "--set", "table_extraction=3"]) == {
        "dedup": 8, "table_extraction": 3,
    }


def test_build_memory_check_projects_the_peak_against_this_machine() -> None:
    """Stage 4 + OWL export hold the whole expanded ontology: projected from
    the corpus (measured 2026-10-19), judged against this machine's RAM."""
    from tpm_check import build_memory_check

    small = build_memory_check(415_700, mem=(2200, 2700))         # web-search corpus on the dev VM
    big = build_memory_check(10_000_000, mem=(2200, 2700))         # 10M tokens on the dev VM
    assert small["verdict"] == "fits" and small["peak_mb"] < 400
    assert big["verdict"] == "does_not_fit" and 2200 < big["peak_mb"] < 3000
    assert big["needs_total_mb"] > big["peak_mb"]
    assert build_memory_check(10_000_000, mem=(16000, 16384))["verdict"] == "fits"
    assert build_memory_check(415_700, mem=(-1, -1))["verdict"] == "unknown"


def test_table_concurrency_splits_memory_between_workers_and_pages() -> None:
    """Workers x pages-in-flight from one budget: a tight box gets 1 x 1, a
    roomy one 8 workers x 8 pages, and the plan never exceeds the budget."""
    assert tpm.table_concurrency_for_budget(0) == (1, 1)
    assert tpm.table_concurrency_for_budget(150) == (1, 1)
    w, p = tpm.table_concurrency_for_budget(250)
    assert (w, p) == (1, 8)
    assert tpm.table_concurrency_for_budget(20000) == (8, 8)
    for budget in (210, 450, 900, 1300, 2500):
        w, p = tpm.table_concurrency_for_budget(budget)
        assert w * (tpm._TABLE_WORKER_MB + p * tpm._PAGE_VISION_MB) <= budget


def test_set_accepts_table_page_vision() -> None:
    assert tpm._parse_sets(["--set", "table_page_vision=4"]) == {"table_page_vision": 4}


def test_table_selector_binds_evaluation_only_when_structured_data_is_used(monkeypatch):
    specs = {"answer_simple_qa": {"provider": "anthropic", "model": "m", "max_tokens": 64_000},
             "table_query_select": {"provider": "anthropic", "model": "m", "max_tokens": 64_000}}
    monkeypatch.setattr(tpm, "_task_specs", lambda: specs)
    monkeypatch.setattr(tpm, "STAGE_TASKS", {"evaluation": tuple(specs)})
    lim = {("anthropic", "m"): {"itpm": 2_000_000, "otpm": 400_000, "rpm": 4_000}}
    with_tables = tpm.stage_suggestions(lim, structured=True)["evaluation"]
    without = tpm.stage_suggestions(lim, structured=False)["evaluation"]
    assert with_tables["value"] < without["value"]
    # Without tables the selector's ~100k-token prompt plays no part at all.
    specs.pop("table_query_select")
    monkeypatch.setattr(tpm, "STAGE_TASKS", {"evaluation": tuple(specs)})
    assert tpm.stage_suggestions(lim, structured=False)["evaluation"]["value"] == without["value"]


# --------------------------------------------------------------------------
# evaluation: questions at once, sized per WHOLE question
# --------------------------------------------------------------------------

_Q_SPECS = {t: {"provider": "openai", "model": "m", "max_tokens": 8192}
            for t in ("question_parse", "question_relations", "query_decompose",
                      "entity_probes", "answer_simple_qa", "table_query_select")}


def _eval_suggestion(monkeypatch, limits, structured=False):
    monkeypatch.setattr(tpm, "_task_specs", lambda: _Q_SPECS)
    monkeypatch.setattr(tpm, "STAGE_TASKS", {"evaluation": tuple(_Q_SPECS)})
    return tpm.stage_suggestions({("openai", "m"): limits}, structured=structured)["evaluation"]


def test_questions_at_once_follow_the_keys_own_limits(monkeypatch):
    """Two keys, 20x apart in TPM: the suggestion is 20x apart (not one blanket number)."""
    low = _eval_suggestion(monkeypatch, {"tpm": 2_000_000, "rpm": 100_000})
    high = _eval_suggestion(monkeypatch, {"tpm": 40_000_000, "rpm": 100_000})
    assert low["task"].startswith("one whole question")
    tin = sum(tpm.call_shape(t, _Q_SPECS[t])[0] * n for t, n in tpm.QUESTION_CALLS.items())
    tout = sum(tpm.call_shape(t, _Q_SPECS[t])[1] * n for t, n in tpm.QUESTION_CALLS.items())
    per_worker = (tin + tout) * tpm.QUESTIONS_PER_WORKER_MINUTE
    assert low["value"] == int(2_000_000 * tpm.TARGET_UTILISATION / per_worker)
    assert high["value"] == min(int(40_000_000 * tpm.TARGET_UTILISATION / per_worker), tpm.MAX_SUGGESTION)
    assert high["value"] > 10 * low["value"]


def test_requests_per_minute_also_bound_questions(monkeypatch):
    sg = _eval_suggestion(monkeypatch, {"tpm": 10**12, "rpm": 500})
    reqs = sum(tpm.QUESTION_CALLS.values()) * tpm.QUESTIONS_PER_WORKER_MINUTE
    assert sg["value"] == int(500 * tpm.TARGET_UTILISATION / reqs)


def test_data_tables_lower_the_questions_at_once(monkeypatch):
    lim = {"tpm": 20_000_000, "rpm": 100_000}
    assert (_eval_suggestion(monkeypatch, lim, structured=True)["value"]
            < _eval_suggestion(monkeypatch, lim, structured=False)["value"])


def test_a_whole_question_is_never_sized_looser_than_one_of_its_calls(monkeypatch):
    lim = {"tpm": 5_000_000, "rpm": 100_000}
    sg = _eval_suggestion(monkeypatch, lim)
    tin, tout, large = tpm.call_shape("answer_simple_qa", _Q_SPECS["answer_simple_qa"])
    assert sg["value"] <= tpm.suggest(lim, tout, tin, large)


@pytest.mark.parametrize("preset", PRESETS)
def test_every_question_task_is_routed_in_every_preset(preset):
    routed = _tasks(preset)
    missing = [t for t in {**tpm.QUESTION_CALLS, **tpm.QUESTION_STRUCTURED_CALLS} if t not in routed]
    assert not missing, f"{preset} does not route: {missing}"
