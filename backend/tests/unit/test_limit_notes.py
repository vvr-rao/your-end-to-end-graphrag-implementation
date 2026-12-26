"""Make the plan says when a spending limit is below what one request reserves.

budget.py reserves a request's whole output limit before it is sent, so a run
limit (or a step's limit) below that can never let the request go, whatever the
run has spent. No provider is called here."""
from __future__ import annotations

from backend.app.ingestion import estimates

# One expensive model for class proposals (expand-ontology), cheap ones elsewhere.
MODELS = {"tasks": {
    "class_proposal": {"provider": "anthropic", "model": "claude-opus-5-5", "max_tokens": 64000},
    "chunk_classification": {"provider": "openai", "model": "gpt-6-luna", "max_tokens": 4096},
    "entity_extract": {"provider": "openai", "model": "gpt-6-luna", "max_tokens": 4096},
    "embeddings": {"provider": "openai", "model": "text-embedding-3-small"},
}}
PLAN = {"test_run": False, "test_documents": 5, "data_tables": 0, "ontology_mode": "expand-only", "corpus": "full",
        "pdf_tables": False, "classes_from_tables": False, "testset": None}


def _estimate(models=MODELS):
    items = [{"path": str(n), "status": "eligible", "kind": "txt", "tokens_low": 5_000, "tokens_high": 5_000}
             for n in range(2)]
    return estimates.estimate(PLAN, items, models)


def test_the_largest_request_of_each_step_is_known():
    e = _estimate()
    big = e["largest_request"]["expand-ontology"]
    assert big["task"] == "class_proposal" and big["tokens_out"] == 64000 and big["usd"] > 1.0
    assert e["largest_request"]["extract-entities"]["usd"] < 0.1


def test_a_limit_below_one_request_says_the_run_cannot_send_it():
    e = _estimate()
    need, _ = estimates.lowest_limit(e)
    notes = estimates.limit_notes(e, 0.50)
    assert len(notes) == 1 and "cannot send it" in notes[0] and "class_proposal" in notes[0]
    assert f"${need:.2f}" in notes[0] and need >= e["largest_request"]["expand-ontology"]["usd"]


def test_a_limit_the_request_fits_only_early_may_pause():
    e = _estimate()
    need, worst = estimates.lowest_limit(e)
    cap = worst["usd"] + 0.001  # above the request alone, below it plus what is spent first
    assert cap < need
    notes = estimates.limit_notes(e, cap)
    assert len(notes) == 1 and "may pause" in notes[0] and f"${need:.2f}" in notes[0]


def test_a_limit_that_covers_it_says_nothing():
    e = _estimate()
    need, _ = estimates.lowest_limit(e)
    assert estimates.limit_notes(e, need) == [] and estimates.limit_notes(e, None) == []


def test_the_lowest_limit_counts_only_the_steps_up_to_the_request():
    """A large request in the first step does not need the later steps' money."""
    e = _estimate()
    first = e["largest_request"]["expand-ontology"]["usd"] + e["stages"]["expand-ontology"]["expected"]
    need, worst = estimates.lowest_limit(e)
    assert worst["task"] == "class_proposal"
    assert need == estimates._up(max(first, e["expected"]))


def test_a_step_limit_below_its_largest_request_is_named():
    e = _estimate()
    notes = estimates.limit_notes(e, 100.0, {"expand-ontology": 0.25, "extract-entities": 5.0})
    assert len(notes) == 1 and "step expand-ontology" in notes[0] and "Set at least" in notes[0]


def test_the_plan_lines_carry_the_notes():
    e = _estimate()
    lines = estimates.lines(e, 0.50)
    assert any("cannot send it" in line for line in lines)
    assert "The run pauses before it can cost more than $0.50." in lines


def test_cheap_models_need_no_note():
    cheap = {"tasks": {k: (v | {"provider": "openai", "model": "gpt-6-luna", "max_tokens": 4096})
                       if k != "embeddings" else v for k, v in MODELS["tasks"].items()}}
    e = _estimate(cheap)
    assert estimates.limit_notes(e, 1.0) == []
