"""refine_registered runs tables concurrently (2026-12-01): dependency waves
(a looked-up table finishes first; a lookup cycle runs as one sequential
unit), LLM phases overlap, DB writes stay one table at a time -- two tables
covering the same years must not collide minting the same time instances."""
from __future__ import annotations

import asyncio

from backend.app.services.structured.refine import dependency_waves
from backend.tests.unit.test_structured_graph_links import (  # noqa: F401  (fixture)
    PLACES_CSV,
    _profile_reply,
    db,
    db_only,
)
from backend.tests.unit.test_structured_profiler import FakeRouter, _write


def test_independent_tables_share_one_wave():
    assert dependency_waves(["c", "a", "b"], {}) == [[["a"], ["b"], ["c"]]]


def test_looked_up_table_runs_in_an_earlier_wave():
    # locations looks up studies; drugs looks up nothing
    waves = dependency_waves(["drugs", "locations", "studies"], {"locations": {"studies"}})
    assert waves == [[["drugs"], ["studies"]], [["locations"]]]


def test_chain_gives_one_wave_per_level():
    waves = dependency_waves(["a", "b", "c"], {"c": {"b"}, "b": {"a"}})
    assert waves == [[["a"]], [["b"]], [["c"]]]


def test_cycle_is_one_sequential_unit_after_its_own_partner():
    # a <-> b look each other up and both look up z
    waves = dependency_waves(["a", "b", "z", "q"], {"a": {"b", "z"}, "b": {"a"}})
    assert waves == [[["q"], ["z"]], [["a", "b"]]]


def test_unknown_partner_is_ignored():
    assert dependency_waves(["a"], {"a": set()}) == [[["a"]]]


@db_only
async def test_parallel_refine_overlaps_and_mints_shared_years_once(db, tmp_path, monkeypatch):  # noqa: F811
    from sqlalchemy import text

    from backend.app.services.structured import cache as tc
    from backend.app.services.structured import refine as rf
    from backend.app.services.structured.db_load import load_and_link
    from backend.app.services.structured.profiler import profile_folder

    async def embed(texts):
        return [[0.01] * 1024 for _ in texts]

    root = tmp_path / "d"
    _write(root, "hq.csv", PLACES_CSV)
    _write(root, "hq2.csv", PLACES_CSV)          # same years -> same time instances
    cache = tc.MetadataCache()
    run = await profile_folder(root, FakeRouter({"table_profile": [_profile_reply(), _profile_reply()]}),
                               cache=cache, log=lambda *_: None)
    await load_and_link(run, root_name="d", cache=cache, embed=embed, log=lambda *_: None)

    active, peak = [0], [0]
    real = rf.refine_table

    async def tracked(*a, **kw):
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        await asyncio.sleep(0.2)                # make an overlap observable
        try:
            return await real(*a, **kw)
        finally:
            active[0] -= 1

    monkeypatch.setattr(rf, "refine_table", tracked)
    refine = {"columns": [], "usage_notes": [], "common_questions": [],
              "measures": [{"id": "value", "label": "Value", "value_column": "value",
                            "identity_columns": ["name"], "period_columns": ["year"],
                            "qualifier_columns": []}]}
    reports = await rf.refine_registered(FakeRouter({"table_refine": [refine, refine]}), verify=False,
                                         cache=cache, embed=embed, concurrency=2, log=lambda *_: None)
    assert peak[0] == 2                                   # both tables refined at once
    assert sorted(r["table"] for r in reports) == ["hq", "hq2"]
    assert not any("error" in r for r in reports)
    async with db() as s:
        years = sorted((await s.execute(text(
            "SELECT time_identifier FROM graphrag.time_instances WHERE time_identifier LIKE 'YEAR_%'"
        ))).scalars().all())
        edges = (await s.execute(text(
            "SELECT count(*) FROM graphrag.graph_relationships WHERE relationship_type = 'tableTime'"
        ))).scalar()
    assert years == ["YEAR_2022", "YEAR_2023"]            # minted once, no unique-key clash
    assert edges == 4                                     # 2 tables x 2 years
