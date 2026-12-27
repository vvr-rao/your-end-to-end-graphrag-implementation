"""Fixes from the M7f hand checks (no database, no network):
- a run's documents, its test set and .txt files are never loaded as tables;
- requests at a time drop to what the measured rate allows, without a 429;
- the lowest working spending limit is known with the plan, and Start refuses below it;
- a refused review approval is kept in the run's log."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.app.services import rate_gate
from backend.app.services.structured.discovery import discover_tables


def _folder(tmp: Path) -> Path:
    (tmp / "documents").mkdir()
    (tmp / "documents" / "report.txt").write_text("An annual review.\n", encoding="utf-8")
    (tmp / "tables").mkdir()
    (tmp / "tables" / "companies.csv").write_text("id,name\n1,A\n", encoding="utf-8")
    (tmp / "tables" / "codes.txt").write_text("code|name\n1|x\n", encoding="utf-8")
    (tmp / "testset.json").write_text(json.dumps({"name": "t", "questions": [{"question": "q"}]}), encoding="utf-8")
    (tmp / "rows.json").write_text(json.dumps([{"a": 1}]), encoding="utf-8")
    return tmp


def test_documents_test_sets_and_txt_are_not_tables(tmp_path, monkeypatch):
    monkeypatch.delenv("YEGI_TABLES_EXCLUDE", raising=False)
    monkeypatch.delenv("YEGI_TABLES_TXT", raising=False)
    found = discover_tables(_folder(tmp_path))
    assert sorted(t.rel_path for t in found.tables) == ["rows.json", "tables/companies.csv"]
    why = dict(found.skipped)
    assert "test set" in why["testset.json"]
    assert why["documents/report.txt"].startswith("a .txt file") and why["tables/codes.txt"].startswith("a .txt file")


def test_txt_tables_on_request_but_never_the_runs_documents(tmp_path):
    folder = _folder(tmp_path)
    found = discover_tables(folder, exclude={folder / "documents" / "report.txt"}, txt=True)
    assert "tables/codes.txt" in [t.rel_path for t in found.tables]
    assert dict(found.skipped)["documents/report.txt"] == "a document or the test set of this run, not a table"
    assert "testset.json" in dict(found.skipped)  # a test set is never a table


def test_the_engines_exclusions_reach_every_step(tmp_path, monkeypatch):
    folder = _folder(tmp_path)
    monkeypatch.setenv("YEGI_TABLES_EXCLUDE", json.dumps([str(folder / "rows.json")]))
    monkeypatch.setenv("YEGI_TABLES_TXT", "1")
    names = [t.rel_path for t in discover_tables(folder).tables]
    assert "rows.json" not in names and "tables/codes.txt" in names


def test_requests_at_a_time_drop_to_the_measured_figure_without_a_429():
    """10k RPM, 0.53 s a request: 70% allows 0.7 * 10000 / (60 / 0.53) = 61 at once.
    A plan that started at 126 drops to it with the replies, before any header runs low."""
    g = rate_gate.Gate("openai/text-embedding-3-small", "openai", start=126, ceiling=200, _clock=lambda: 100.0)
    g.observe({"x-ratelimit-limit-requests": "10000", "x-ratelimit-remaining-requests": "9990"})
    assert g.allowed() == 126
    for _ in range(5):
        g.measured("embeddings", 0.53, 400, 0)
    assert g.allowed() == 61 and "allows 61 at once" in g.reason and g.refusals == 0


def test_the_lowest_limit_comes_with_the_plan():
    from backend.app.ingestion.cli import _lowest

    plan = {"estimate": {"expected": 0.9, "stages": {"merge": {"expected": 0.0}, "expand-ontology": {"expected": 0.6}},
                         "largest_request": {"expand-ontology": {"task": "class_proposal", "model": "claude-opus-5-5",
                                                                 "tokens_out": 64000, "usd": 1.52}}}}
    low = _lowest(plan)
    assert low["usd"] >= 0.6 + 1.52 and "class_proposal" in low["why"]
    assert _lowest({"estimate": {"expected": 1.0, "stages": {}}}) is None


def test_a_refused_approval_is_kept_in_the_runs_log(monkeypatch):
    from backend.app.ingestion import cli
    from backend.app.ingestion.control import IngestError

    async def refuse(control, run, confirmed):
        raise IngestError("The changes were not approved: they do not check out.\n  prices: columns must stay")

    monkeypatch.setattr(cli, "_check_table_edits", refuse)
    events = []

    async def event(run_id, kind, message, **kw):
        events.append((kind, message, kw.get("stage")))

    with pytest.raises(IngestError):
        asyncio.run(cli._review_edits(SimpleNamespace(event=event), {"id": "r1"}, "review-table-metadata", True))
    assert events and events[0][0] == "refused" and events[0][1].startswith("Approve refused:")
    assert "columns must stay" in events[0][1] and events[0][2] == "review-table-metadata"
