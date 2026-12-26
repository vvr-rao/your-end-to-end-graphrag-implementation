"""Every LLM task named in code must be defined in every preset.

This exists because `retrieval_rounds_plan` was called at retrieval.py:753 and
defined in NO preset. `router.chat()` raised `KeyError: Unknown task`, the
caller's `except Exception` fail-safe swallowed it, and two-round retrieval
silently never ran -- for every provider mode, since it was written. The output
was indistinguishable from the planner legitimately deciding one round sufficed,
so nothing ever surfaced it.

Two distinct failures are covered here, and neither is caught by the other:

  * A task missing from ALL presets -- dead code that looks live.
  * A task missing from ONE preset -- works until someone switches provider
    mode, then raises mid-run after paid work has already happened.

Tasks whose names are built at runtime (chosen by artifact type, or by a
summary-vs-artifact branch) cannot be found by scanning literals, so they are
listed explicitly below. That list is itself asserted against the config, so a
renamed task still fails here rather than in production.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[3]
_PRESETS = sorted((_ROOT / "config").glob("models*.yaml"))

# Task names assembled at runtime rather than passed as literals:
#   db_artifact_gen.py:288-291   task_name = "artifact_chunk_extract[_with_entities]"
#   db_artifact_rollup.py:321    _fam = "summary_merge" if atype == "Summary" else "artifact_merge"
_DYNAMIC_TASKS = {
    "artifact_chunk_extract",
    "artifact_chunk_extract_with_entities",
    "artifact_merge",
    "artifact_merge_evaluate",
    "artifact_merge_revise",
    "summary_merge",
    "summary_merge_evaluate",
    "summary_merge_revise",
}

_CHAT_LITERAL = re.compile(r"""\.chat\(\s*\n?\s*["']([a-z_]+)["']""")


def _tasks(path: Path) -> dict:
    doc = yaml.safe_load(path.read_text()) or {}
    return doc.get("tasks", doc)


def _called_tasks() -> set[str]:
    found: set[str] = set()
    for py in (_ROOT / "backend" / "app").rglob("*.py"):
        found |= {m.group(1) for m in _CHAT_LITERAL.finditer(py.read_text())}
    return found | _DYNAMIC_TASKS


def test_scan_actually_finds_call_sites() -> None:
    """A regex that silently matches nothing would make every test below
    vacuously pass -- the same class of bug being fixed here."""
    called = _called_tasks()
    assert len(called) > 20, f"only found {len(called)} tasks; the scan is broken"
    assert "entity_extract" in called, "known literal call site not found"


@pytest.mark.parametrize("path", _PRESETS, ids=lambda p: p.name)
def test_every_called_task_is_defined(path: Path) -> None:
    missing = sorted(_called_tasks() - set(_tasks(path)))
    assert not missing, (
        f"{path.name} is missing tasks that code calls: {missing}. "
        "router.chat() raises KeyError on these, which callers with a broad "
        "`except` will swallow -- the feature then silently never runs."
    )


def test_retrieval_rounds_plan_is_present_everywhere() -> None:
    """Named explicitly, not just covered by the sweep above, because this is
    the regression: two-round retrieval was dead in all four presets."""
    for path in _PRESETS:
        spec = _tasks(path).get("retrieval_rounds_plan")
        assert spec, f"{path.name} lost retrieval_rounds_plan"
        assert spec.get("response_format") == "json_object", (
            f"{path.name}: the planner's reply is parsed as JSON"
        )


def test_planner_is_sized_like_its_sibling() -> None:
    """It emits the same shape as query_decompose -- a short JSON object of
    sub-questions. A large max_tokens here would just be wasted budget, and a
    tiny one would truncate the second question."""
    for path in _PRESETS:
        t = _tasks(path)
        assert t["retrieval_rounds_plan"]["max_tokens"] == t["query_decompose"]["max_tokens"]


def test_planner_stays_on_a_cheap_model() -> None:
    """It runs on EVERY deep_research query, so it must not be routed to a
    synthesis-class model."""
    expensive = ("gpt-4.1", "gpt-5.4", "claude-opus", "claude-sonnet")
    for path in _PRESETS:
        model = _tasks(path)["retrieval_rounds_plan"]["model"]
        assert not model.startswith(expensive), f"{path.name}: planner on {model}"


# Rough capability ordering, cheapest first. Only used to compare the
# extractor against its reviewer -- not a general quality claim.
_TIER = {
    "claude-haiku-4-5": 1, "gpt-4o-mini": 1,
    "gpt-4.1-mini": 2, "gpt-5.4-mini": 2,
    "claude-sonnet-4-6": 3, "gpt-4.1": 3,
    "claude-opus-4-8": 4, "gpt-5.4": 4,
    "claude-haiku-5-5": 1, "claude-sonnet-5-5": 3, "claude-opus-5-5": 4,
    "gpt-6-luna": 2, "gpt-6.2-sol": 4,
    # deepinfra preset: the dedicated Flash-Next deployment's id is filled in
    # by select_llm_mode.py; until then it is this placeholder.
    "__DEEPINFRA_FLASH_MODEL__": 2, "Qwen/Qwen3.8-27B": 2,
    "modal/qwen27b": 2,  # the same model hosted on Modal (scripts/_dedicated.py)
    # Groq + OpenAI preset (2026-12-26): mid-size open models, reviewed by gpt-6-luna.
    "openai/gpt-oss-120b": 2, "qwen/qwen3.8-27b": 2,
}


def test_entity_reviewer_is_not_weaker_than_the_extractor() -> None:
    """The reviewer must never be the CHEAPER of the pair.

    This replaces an earlier assertion that the two models must DIFFER, on the
    theory that a model reviewing its own output rubber-stamps it. Measured on
    mhrag_doc_023 (fulltext, 3 rounds, n=3 per model) that turned out to be
    the wrong guard. With both tasks on gpt-4.1-mini the loop performed BEST:
    17/18 on the six named people versus 22/30 with a gpt-4o-mini extractor,
    1-2 clean rounds instead of 0, and 0-1 class rewrites instead of 5-10.

    What actually matters is the extractor's own competence. gpt-4o-mini did
    not fail because nobody caught its mistakes -- the reviewer caught them
    fine -- it failed because it would not honour "return the COMPLETE list,
    not a diff" under repeated feedback, so each round traded one recovered
    entity for another lost one.

    The real silent-failure risk the old test was reaching for survives here:
    a config tidy-up that drops the REVIEWER to the cheap tier while the
    extractor stays above it would still run, still cost money, and still
    report verdicts -- while having nothing to add.
    """
    for path in _PRESETS:
        t = _tasks(path)
        assert "entity_validate" in t, f"{path.name}: entity_validate missing"
        ex, val = t["entity_extract"]["model"], t["entity_validate"]["model"]
        assert ex in _TIER, f"{path.name}: untiered entity_extract model {ex}"
        assert val in _TIER, f"{path.name}: untiered entity_validate model {val}"
        assert _TIER[val] >= _TIER[ex], (
            f"{path.name}: entity_validate ({val}) is a weaker tier than "
            f"entity_extract ({ex}) -- the reviewer cannot improve on output "
            f"it is less capable than"
        )


def test_entity_extract_is_off_the_cheapest_tier_in_openai_presets() -> None:
    """Pins the measured switch away from gpt-4o-mini.

    Its failure was not random noise: across 5 runs it missed Ramon Fernandez
    3 times, Rodolphe Saade twice and Karen Reddington once, and it never
    produced a single clean validation round. Reverting this would reopen the
    exact recall complaint that prompted the change.
    """
    for path in _PRESETS:
        t = _tasks(path)
        if t["entity_extract"]["provider"] != "openai":
            continue
        assert t["entity_extract"]["model"] != "gpt-4o-mini", (
            f"{path.name}: entity_extract back on gpt-4o-mini"
        )


def test_entity_validate_returns_structured_json_where_supported() -> None:
    """The caller parses verdicts out of the response, so a provider that has
    a JSON grammar must be told to use it."""
    for path in _PRESETS:
        spec = _tasks(path)["entity_validate"]
        if spec["provider"] == "anthropic":
            continue  # no response_format on Anthropic; prompt asks for JSON
        assert spec["response_format"] == "json_object", path.name
