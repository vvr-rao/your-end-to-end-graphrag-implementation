"""A run whose test covered every document leaves the full run's steps nothing to
do. Their checks must read that as done before, not as nothing read (found in a
live run of examples/live-small, 2 documents, 2026-12-26)."""
from __future__ import annotations

import asyncio

from backend.app.ingestion import stages


def check(fn, report):
    return asyncio.run(fn(None, report))


def test_entities_done_before_pass():
    ok = check(stages._entities_found, {"entities": {"chunks_scanned": 0, "chunks_skipped_already": 2}})
    assert ok.ok and "2 done before" in ok.message
    assert not check(stages._entities_found, {"entities": {"chunks_scanned": 0, "chunks_skipped_already": 0}}).ok


def test_artifacts_done_before_pass():
    ok = check(stages._artifacts_made, {"artifacts": {"chunks_scanned": 0, "chunks_skipped_already_processed": 2}})
    assert ok.ok


def test_dates_done_before_pass():
    ok = check(stages._dates_linked, {"dates": {"chunks_processed": 0, "chunks_skipped": 0, "chunks_done_before": 4}})
    assert ok.ok and "4 done before" in ok.message
    assert not check(stages._dates_linked, {"dates": {"chunks_processed": 0, "chunks_skipped": 0}}).ok
