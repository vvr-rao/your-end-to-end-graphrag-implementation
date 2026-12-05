"""eval-questions runs N questions at once in one process, keeping order and cost."""
from __future__ import annotations

import asyncio
import random
from types import SimpleNamespace

import pytest

from backend.app.evals import question_eval as qe


@pytest.mark.parametrize("conc,expect_peak", [(1, 1), (3, 3), (50, 7)])
async def test_concurrency_bounds_in_flight_and_keeps_order(monkeypatch, conc, expect_peak):
    live = peak = 0
    r = random.Random(conc)

    async def fake(q, **_k):
        nonlocal live, peak
        live += 1
        peak = max(peak, live)
        await asyncio.sleep(r.random() / 50)
        live -= 1
        return SimpleNamespace(cost_usd=0.25, q=q)

    import backend.app.services.retrieval as retrieval
    monkeypatch.setattr(retrieval, "retrieve_and_answer", fake)
    monkeypatch.setattr(qe, "trace_from_result", lambda q, res: {"question": q, "seen": res.q})
    qs = [f"q{i}" for i in range(7)]
    logs = []
    traces, cost = await qe.traces_by_retrieval(qs, concurrency=conc, log=logs.append)
    assert [t["question"] for t in traces] == qs and all(t["seen"] == t["question"] for t in traces)
    assert cost == pytest.approx(0.25 * 7)
    assert peak == expect_peak
    assert logs[-1] == "[eval-questions] 7/7 traced"


async def test_default_is_one_at_a_time(monkeypatch):
    live = peak = 0

    async def fake(q, **_k):
        nonlocal live, peak
        live += 1
        peak = max(peak, live)
        await asyncio.sleep(0.001)
        live -= 1
        return SimpleNamespace(cost_usd=None)

    import backend.app.services.retrieval as retrieval
    monkeypatch.setattr(retrieval, "retrieve_and_answer", fake)
    monkeypatch.setattr(qe, "trace_from_result", lambda q, res: {"question": q})
    _, cost = await qe.traces_by_retrieval(["a", "b", "c"], log=lambda *_: None)
    assert peak == 1 and cost == 0.0
