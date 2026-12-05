"""The 'no match' note against queries that ran, and the measured effect of a
stored total's own conditions. Made-up tables only."""
from __future__ import annotations

import copy
import random
import uuid

import pytest

from backend.app.services.structured import filter_effect as fe
from backend.app.services.structured import retrieval_step as rs
from backend.app.services.structured.metadata import CATALOG_VERSION, finalize_item, items, record_test
from backend.app.services.structured.sql_exec import SqlResult
from backend.tests.unit.test_structured_db import _SAFE, DSN
from backend.tests.unit.test_structured_profiler import FakeRouter


def make(seed: int = 0, *, extra: list | None = None, select: list | None = None) -> dict:
    """A stored total over a table whose every name is made up from a seed."""
    r = random.Random(seed)
    t, kind, amt, units, sheet = ("".join(r.choice("bcdfghjk") for _ in range(8)) for _ in range(5))
    meta = {"table_name": t, "names": (t, kind, amt, units, sheet), "catalog_version": CATALOG_VERSION,
            "source": {"rel_path": f"{t}.csv"},
            "columns": [{"name": sheet, "type": "text"}, {"name": kind, "type": "text"},
                        {"name": amt, "type": "numeric", "role": "measure"},
                        {"name": units, "type": "numeric", "role": "measure"}],
            "metrics": [{"id": "tot", "label": "Total", "params": [
                            {"name": "k", "type": "text", "column": kind, "optional": True}],
                         "query": {"select": select or [{"agg": "sum", "column": amt, "as": "s"}],
                                   "where": extra if extra is not None else [
                                       {"column": sheet, "op": "=", "value": "A"},
                                       {"column": kind, "op": "=", "param": "k", "optional": True},
                                       {"column": amt, "op": "not_null"},
                                       {"column": units, "op": ">", "value": 0}]}}],
            "filters": [], "queries": [], "lookups": []}
    types = {t: {c["name"]: c["type"] for c in meta["columns"]}}
    for sec, it in items(meta):
        assert finalize_item(meta, sec, it, types) is None
        record_test(it, "passed")
    return meta


# (sheet, kind, amount, units): units 0/None rows are the ones the total drops
ROWS = [("A", "x", 10, 1), ("A", "x", 20, 0), ("A", "y", 30, 5), ("A", "y", 40, None), ("A", "z", None, 3),
        ("B", "x", 99, 0)]


# ---- which conditions are measured ---------------------------------------------

def test_selecting_conditions_are_not_measured():
    meta = make()
    _, _, amt, units, _ = meta["names"]
    it = meta["metrics"][0]
    assert [fe.condition_text(w) for w in fe.fixed_conditions(meta, "metrics", it)] == [
        f"{amt} is not empty", f"{units} > 0"]
    for op, val in (("=", 1), ("in", [1]), ("between", [1, 2])):
        assert fe.count_queries(*_item(make(extra=[{"column": units, "op": op, "value": val}]))) is None


def _item(meta):
    return meta, "metrics", meta["metrics"][0]


def test_a_condition_the_caller_fills_is_not_measured():
    units = make()["names"][3]
    meta = make(extra=[{"column": units, "op": ">", "param": "least"}])
    assert fe.fixed_conditions(*_item(meta)) == [] and fe.count_queries(*_item(meta)) is None


def test_a_total_row_column_is_not_measured(monkeypatch):
    meta = make(extra=[])
    _, kind, *_ = meta["names"]
    meta = make(extra=[{"column": kind, "op": "!=", "value": "All"}])
    assert len(fe.fixed_conditions(*_item(meta))) == 1
    monkeypatch.setattr(fe, "item_totals", lambda m, s, i: {m["table_name"]: {kind: "All"}})
    assert fe.fixed_conditions(*_item(meta)) == []


def test_only_a_single_table_sum_whose_sql_is_the_compiled_one_is_measured():
    meta = make()
    amt = meta["names"][2]
    assert fe.count_queries(*_item(meta)) is not None
    stale = copy.deepcopy(meta)
    stale["metrics"][0]["sql"] += " "
    assert fe.count_queries(*_item(stale)) is None
    avg = make(select=[{"agg": "avg", "column": amt, "as": "a"}])
    assert fe.count_queries(*_item(avg)) is None
    joined = copy.deepcopy(meta)
    joined["metrics"][0]["query"]["join"] = {"table": "other", "on": []}
    assert fe.count_queries(*_item(joined)) is None


async def test_a_count_that_fails_gives_no_sentence():
    async def bad(sql, params, declared):
        return SqlResult(sql=sql, error="timeout")

    async def cut(sql, params, declared):
        return SqlResult(sql=sql, columns=["n_0"], rows=[["3"]], truncated=True)

    async def odd(sql, params, declared):        # more kept than there are: not trusted
        return SqlResult(sql=sql, columns=["n_0"], rows=[["9" if " > 0" in sql else "3"]])
    for run in (bad, cut, odd):
        assert await fe.measure(*_item(make()), {}, run) is None


# ---- the note ------------------------------------------------------------------

NM = [{"part": "the grand total", "reason": "it may leave rows out"}]


def test_the_note_is_true_about_what_ran():
    none, = rs.no_match_evidence(NM, 1)
    assert "were not queried" in none["text"] and "do not state table values" in none["text"]
    assert rs.no_match_evidence(NM, 1, [])[0]["text"] == none["text"]
    ran, = rs.no_match_evidence(NM, 1, [{"table": "t", "query_id": "tot"}] * 2)
    assert "not queried" not in ran["text"] and "do not state table values" not in ran["text"]
    assert ran["text"].count("t.tot") == 1 and "it may leave rows out" in ran["text"]
    assert "do not estimate" in ran["text"]
    assert rs.no_match_evidence([], 1, [{"table": "t", "query_id": "tot"}]) == []


@pytest.fixture
def step(monkeypatch):
    meta = make()
    seen: list[str] = []
    state = {"rows": [["40"]], "meta": meta}

    async def cands(*a, **k):
        return [{"id": uuid.uuid4(), "table": meta["table_name"], "meta": meta, "score": 1.0, "via": []}]

    async def run(sql, params, allowed, **kw):
        seen.append(sql)
        if "n_0" in sql:
            return SqlResult(sql=sql, columns=["n_0"], rows=[["2"]], row_count=1)
        return SqlResult(sql=sql, params=dict(params or {}), columns=["s"], rows=state["rows"],
                         row_count=len(state["rows"]))

    async def none(*a, **k):
        return {}
    monkeypatch.setattr(rs, "candidate_tables", cands)
    monkeypatch.setattr(rs, "table_metas", none)
    monkeypatch.setattr(rs, "table_inventory", none)
    monkeypatch.setattr(rs, "run_sql", run)
    return state, seen


async def _ask(meta, reply):
    return await rs.structured_evidence("What is the grand total?", router=FakeRouter({"table_query_select": [reply]}),
                                        entity_ids=[], class_ids=[], qvec=None)


async def test_a_doubted_query_that_ran_stays_usable_and_its_doubt_is_measured(step):
    state, _ = step
    call = {"table": state["meta"]["table_name"], "query_id": "tot", "params": {}}
    ev, plan = await _ask(state["meta"], {"needed": True, "calls": [call], "no_match": NM})
    result, note = ev
    assert "s=40" in result["text"] and "leave out 0 of the 2 rows" in result["text"]
    assert "leave out 0 of the 2" in plan["calls"][0]["filter_effect"]
    assert f"{call['table']}.tot" in note["text"] and "were not queried" not in note["text"]


async def test_a_query_without_rows_does_not_soften_the_note(step):
    state, seen = step
    state["rows"] = []
    call = {"table": state["meta"]["table_name"], "query_id": "tot", "params": {}}
    ev, _ = await _ask(state["meta"], {"needed": True, "calls": [call], "no_match": NM})
    assert "were not queried" in ev[-1]["text"] and not any("n_0" in s for s in seen)


async def test_a_reshaped_result_is_not_measured(step):
    state, _ = step
    meta = state["meta"]
    res = SqlResult(sql="x", columns=["s"], rows=[["1"]])
    assert await rs._filter_effect({"query_id": "tot", "reshape": {"limit": 1}}, res, meta, timeout_ms=9) is None
    assert await rs._filter_effect({"query_id": "tot", "listed_params": ["k"]}, res, meta, timeout_ms=9) is None
    assert await rs._filter_effect({"query_id": "tot"}, res, meta, timeout_ms=9) is not None


# ---- real counts in Postgres ---------------------------------------------------

@pytest.mark.skipif(not _SAFE, reason="needs a migrated database named *_test")
class TestDatabase:
    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("params,left,of", [({}, 2, 4), ({"k": "x"}, 1, 2), ({"k": "y"}, 1, 2), ({"k": "z"}, 0, 0)])
    async def test_the_count_is_the_rows_the_total_really_left_out(self, monkeypatch, seed, params, left, of):
        monkeypatch.setenv("DATABASE_URL", DSN)
        from sqlalchemy import text

        from backend.app.db.engine import dispose_engine, reset_engine_cache
        from backend.app.db.session import session_scope
        reset_engine_cache()
        meta = make(seed)
        t, kind, amt, units, sheet = meta["names"]
        try:
            async with session_scope() as s:
                await s.execute(text(f'CREATE TABLE graphrag."{t}" ("{sheet}" text, "{kind}" text, '
                                     f'"{amt}" numeric, "{units}" numeric)'))
                for a, b, c, d in ROWS:
                    await s.execute(text(f'INSERT INTO graphrag."{t}" VALUES (:a, :b, :c, :d)'),
                                    {"a": a, "b": b, "c": c, "d": d})
            it = meta["metrics"][0]
            res = await rs.run_sql(it["sql"], params, {t}, declared_params=it["params"])
            assert res.error is None
            got = await rs._filter_effect({"query_id": "tot"}, res, meta, timeout_ms=4000)
            assert f"leave out {left} of the {of} rows that hold a value in {amt}" in got
        finally:
            async with session_scope() as s:
                await s.execute(text(f'DROP TABLE IF EXISTS graphrag."{t}"'))
            await dispose_engine()
