"""Which steps of a run need the rented GPU. No database, no network."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from backend.app.ingestion.gpu_steps import STEP_TASKS, GpuSteps, dedicated_tasks, gpu_plan, step_uses_gpu

ROOT = Path(__file__).resolve().parents[3]
PRESETS = sorted((ROOT / "config").glob("models*.example.yaml"))
DEEPINFRA = yaml.safe_load((ROOT / "config" / "models.deepinfra.example.yaml").read_text(encoding="utf-8"))
NAMES = ["merge", "expand-ontology", "copy-database", "load-ontology", "copy-for-test", "test: register-documents",
         "test: extract-entities", "test: load-tables", "test: enrich-time", "review-test", "register-documents",
         "extract-entities", "load-tables", "enrich-time", "embed-relationships", "generate-artifacts",
         "mine-aliases", "graph-stats", "eval-corpus", "check-graph", "publish"]


@pytest.mark.parametrize("preset", PRESETS, ids=lambda p: p.name)
def test_every_rented_task_of_a_shipped_preset_belongs_to_a_step(preset: Path) -> None:
    models = yaml.safe_load(preset.read_text(encoding="utf-8"))
    covered = set().union(*STEP_TASKS.values())
    assert sorted(set(dedicated_tasks(models)) - covered) == []


def test_a_step_the_estimate_gives_no_gpu_tokens_still_gets_the_gpu() -> None:
    """Live test 2026-12-21: the estimate assumed cached summaries, so the test's
    register-documents was planned without the GPU and called the model without it."""
    estimate = {"gpu_tokens": {"expand-ontology": (600_000, 200_000), "extract-entities": (300_000, 70_000)}}
    plan = gpu_plan(estimate, DEEPINFRA, {}, NAMES)
    assert {"test: register-documents", "register-documents", "test: extract-entities", "test: load-tables",
            "generate-artifacts", "mine-aliases"} <= set(plan["stages"])
    assert plan["stages"]["test: register-documents"] == 60 and plan["stages"]["expand-ontology"] == 130
    assert not {"merge", "copy-database", "enrich-time", "embed-relationships", "eval-corpus", "publish"} & set(plan["stages"])


def test_a_run_planned_before_the_fix_gets_the_gpu_when_resumed() -> None:
    old_plan = {"gpu": {"tasks": dedicated_tasks(DEEPINFRA), "stages": {"expand-ontology": 136, "extract-entities": 58}}}
    engine = SimpleNamespace(plan=old_plan, control=None, id="r", folder=Path("."))
    steps = GpuSteps(engine, {}, {})
    assert steps.needs("test: register-documents") and steps.needs("register-documents")
    assert not steps.needs("enrich-time") and not steps.needed_after(["graph-stats", "eval-corpus", "publish"])


def test_no_rented_task_no_gpu() -> None:
    models = yaml.safe_load((ROOT / "config" / "models.openai.example.yaml").read_text(encoding="utf-8"))
    assert gpu_plan({}, models, {}, NAMES) is None and not step_uses_gpu("register-documents", [])
