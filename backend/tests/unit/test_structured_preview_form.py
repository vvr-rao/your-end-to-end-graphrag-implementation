"""Preview round, query forms and NULL-safe total rows (structured retrieval).

Generic, made-up table only: ``zorbs`` -- spend per vendor, gadget and quarter,
with an 'Overall' row per group that holds the total of the vendors, and annual
rows whose quarter is EMPTY (NULL). Runs the real SQL against the test
database (skipped unless ONTOLOGY_BUILD_TEST_DSN names a ``*_test`` database).
"""

from __future__ import annotations

import json
import uuid

import pytest

from backend.app.services.structured import preview as pv
from backend.app.services.structured import retrieval_step as rs
from backend.app.services.structured.form_query import FORM_LABEL, FormError, form_item
from backend.app.services.structured.metadata import (
    CATALOG_VERSION,
    finalize_item,
    items,
    record_test,
    sql_sha,
)
from backend.app.services.structured.query_builder import build_sql
from backend.tests.unit.test_structured_db import _SAFE, DSN
from backend.tests.unit.test_structured_profiler import FakeRouter

COLS = [{"name": "vendor", "type": "text"}, {"name": "gadget", "type": "text"},
        {"name": "quarter", "type": "integer"}, {"name": "units", "type": "numeric"},
        {"name": "spend", "type": "numeric"}]
TYPES = {"zorbs": {c["name"]: c["type"] for c in COLS}}
TOTALS = {"zorbs": {"vendor": "Overall"}}
GROUPS = {"zorbs": {"vendor": ["gadget", "quarter"]}}
# (vendor, gadget, quarter, units, spend): annual rows have quarter NULL
ROWS = [("V1", "G1", None, 1, 10), ("V2", "G1", None, 2, 20), ("V3", "G1", None, 0, 30),
        ("Overall", "G1", None, 3, 60),
        ("V1", "G2", None, 1, 5), ("V2", "G2", None, 1, 7), ("Overall", "G2", None, 2, 12),
        ("V1", "G1", 1, 1, 4), ("V2", "G1", 1, 1, 6), ("Overall", "G1", 1, 2, 10)]
NODE = uuid.uuid4()


def _meta() -> dict:
    meta = {
        "table_name": "zorbs", "description": "Spend per vendor and gadget",
        "source": {"rel_path": "made/up/zorbs.csv"}, "columns": [dict(c) for c in COLS],
        "analysis": {"total_rows": [{"column": "vendor", "value": "Overall", "groups_by": ["gadget", "quarter"],
                                     "measure": "spend", "share_equal": 1.0, "groups_compared": 3}]},
        "metrics": [{"id": "annual_spend", "label": "Annual spend over all gadgets",
                     "query": {"select": [{"agg": "sum", "column": "spend", "as": "sum_spend"}],
                               "where": [{"column": "quarter", "op": "is_null"},
                                         {"column": "units", "op": ">", "value": 0}]},
                     "params": []}],
        "filters": [],
        "queries": [{"id": "spend_by_vendor", "label": "Annual spend per vendor for gadgets",
                     "query": {"select": ["vendor", {"agg": "sum", "column": "spend", "as": "sum_spend"}],
                               "where": [{"column": "gadget", "op": "=", "param": "g"},
                                         {"column": "quarter", "op": "is_null"}]},
                     "params": [{"name": "g", "type": "text", "column": "gadget"}]},
                    {"id": "spend_by_gadget", "label": "Annual spend per gadget",
                     "query": {"select": ["gadget", {"agg": "sum", "column": "spend", "as": "sum_spend"}],
                               "where": [{"column": "gadget", "op": "=", "param": "g"},
                                         {"column": "quarter", "op": "is_null"}]},
                     "params": [{"name": "g", "type": "text", "column": "gadget"}]}],
        "lookups": [],
    }
    types = {"zorbs": TYPES["zorbs"]}
    for sec, it in items(meta):
        assert finalize_item(meta, sec, it, types) is None
        record_test(it, "passed")
    meta["catalog_version"] = CATALOG_VERSION
    return meta


# ------------------------------------------------------------ builder (no DB)


def test_total_group_match_is_null_safe():
    sql = build_sql({"select": [{"agg": "sum", "column": "spend", "as": "s"}]}, "zorbs", TYPES,
                    totals=TOTALS, total_groups=GROUPS).sql
    assert '"yegi_total"."quarter" IS NOT DISTINCT FROM "zorbs"."quarter"' in sql
    assert '"yegi_total"."quarter" = "zorbs"."quarter"' not in sql


def test_where_parts_label_every_condition():
    b = build_sql({"select": ["gadget", "spend"],
                   "where": [{"column": "gadget", "op": "=", "param": "g"},
                             {"column": "units", "op": ">", "value": 0}]},
                  "zorbs", TYPES, totals=TOTALS, total_groups=GROUPS)
    assert b.from_sql == '"zorbs"'
    kinds = [p["kind"] for p in b.where_parts]
    assert kinds == ["param", "fixed", "total"]
    assert " AND ".join(p["sql"] for p in b.where_parts) in b.sql
    assert b.where_parts[2]["reads"] == "totals" and b.where_parts[2]["value"] == "Overall"
    parts = build_sql({"select": ["vendor", "spend"]}, "zorbs", TYPES, totals=TOTALS,
                      total_groups=GROUPS).where_parts
    assert parts[0]["kind"] == "total" and parts[0]["reads"] == "parts"
    listing = build_sql({"select": ["gadget"], "distinct": True}, "zorbs", TYPES).where_parts
    assert [p["kind"] for p in listing] == ["empty"] and listing[0]["columns"] == ["gadget"]


def test_count_sql_leaves_out_one_part():
    b = build_sql({"select": ["spend"], "where": [{"column": "units", "op": ">", "value": 0},
                                                  {"column": "quarter", "op": "is_null"}]},
                  "zorbs", TYPES)
    assert pv.count_sql(b) == ('SELECT COUNT(*) AS yegi_rows FROM "zorbs" WHERE "units" > 0 AND '
                               '"quarter" IS NULL')
    assert pv.count_sql(b, skip=0) == 'SELECT COUNT(*) AS yegi_rows FROM "zorbs" WHERE "quarter" IS NULL'
    assert pv.measured_parts(b) == [0, 1]


def test_rows_shown_only_for_one_row_or_a_short_list():
    assert pv.show_rows(1, {}) == "one row"
    assert pv.show_rows(1, {}, truncated=True) is None
    assert pv.show_rows(2, {}) is None
    assert pv.show_rows(2, {"g": ["a", "b"]}) is not None
    assert pv.show_rows(3, {"g": ["a", "b"]}) is None
    assert pv.show_rows(0, {"g": ["a", "b"]}) is None
    assert pv.show_rows(2, {"g": ["a"]}) is None          # a one-value list is no list


def test_condition_text_is_plain():
    assert pv.condition_text({"kind": "fixed", "cond": {"column": "units", "op": ">", "value": 0}}) == "units > 0"
    assert pv.condition_text({"kind": "fixed", "cond": {"column": "x", "op": "not_null"}}) == "x is not empty"
    t = pv.condition_text({"kind": "total", "column": "vendor", "value": "Overall", "reads": "totals"})
    assert "vendor = 'Overall'" in t and "published total" in t
    t = pv.condition_text({"kind": "total", "column": "vendor", "value": "Overall", "reads": "parts"})
    assert "not the total row 'Overall'" in t


def test_form_values_become_bound_params_and_totals_apply():
    meta = _meta()
    item, params = form_item({"table": "zorbs", "form": {
        "select": [{"agg": "sum", "column": "spend", "as": "s"}],
        "where": [{"column": "gadget", "op": "in", "value": ["G1", "G2"]},
                  {"column": "quarter", "op": "between", "value": [1, 4]},
                  {"column": "units", "op": ">", "value": 0}]}}, meta)
    assert params == {"f1": ["G1", "G2"], "f2_from": 1, "f2_to": 4}
    assert "CAST(:f1 AS text)" in item["sql"] and "BETWEEN CAST(:f2_from" in item["sql"]
    assert '"units" > 0' in item["sql"]                     # comparisons stay literal
    assert "\"vendor\" = 'Overall'" in item["sql"]          # the total-row rule applies
    assert item["label"] == FORM_LABEL


@pytest.mark.parametrize("form,needle", [
    ({"select": ["nope"]}, "nope"),
    ({"select": ["vendor"], "join": {"table": "x", "on": []}}, "unknown form key"),
    ({"select": ["vendor"], "from": "other"}, "unknown form key"),
    ("SELECT 1", "JSON object"),
    ({"select": ["vendor"], "where": [{"column": "gadget", "op": "=", "param": "g"}]}, "no value in params"),
    ({"select": ["vendor"], "where": [{"column": "quarter", "op": "between", "value": [1]}]}, "two values"),
])
def test_bad_forms_are_refused(form, needle):
    with pytest.raises(FormError, match=needle):
        form_item({"table": "zorbs", "form": form}, _meta())


def test_form_with_reshape_is_refused():
    with pytest.raises(FormError, match="reshape"):
        form_item({"table": "zorbs", "form": {"select": ["vendor"]}, "reshape": {"limit": 1}}, _meta())


def test_form_cap():
    plan: dict = {}
    calls = [{"table": "zorbs", "form": {"select": ["vendor"]}} for _ in range(3)]
    out = rs.cap_forms(calls + [{"table": "zorbs", "query_id": "annual_spend"}], plan)
    assert [c.get("_form_n") for c in out] == [1, 2, None] and len(plan["form_cut"]) == 1


def test_verdict_survives_a_change_in_program_added_conditions_only():
    meta = _meta()
    it = meta["metrics"][0]
    old_sql = it["sql"]
    it["verify_verdict"] = {"verdict": "ok", "sql_sha": sql_sha(old_sql)}
    # the stored SQL as the old compiler wrote it ("=" instead of IS NOT DISTINCT FROM)
    it["sql"] = old_sql.replace("IS NOT DISTINCT FROM", "=")
    it["added_conditions"] = [c.replace("IS NOT DISTINCT FROM", "=") for c in it["added_conditions"]]
    it["verify_verdict"]["sql_sha"] = sql_sha(it["sql"])
    assert finalize_item(meta, "metrics", it, TYPES) is None
    assert it["sql"] == old_sql and it["verify_verdict"]["sql_sha"] == sql_sha(old_sql)
    # a change of the query's own definition does not carry the verdict
    it["query"]["where"][1]["value"] = 5
    pinned = it["verify_verdict"]["sql_sha"]
    assert finalize_item(meta, "metrics", it, TYPES) is None
    assert it["verify_verdict"]["sql_sha"] == pinned != sql_sha(it["sql"])


# ------------------------------------------------------------ real database

pytestdb = pytest.mark.skipif(not _SAFE, reason="set ONTOLOGY_BUILD_TEST_DSN to a migrated *_test database")


@pytest.fixture
async def zorbs(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DSN)
    from sqlalchemy import text

    from backend.app.db.engine import dispose_engine, reset_engine_cache
    from backend.app.db.session import session_scope

    reset_engine_cache()
    async with session_scope() as s:
        await s.execute(text('DROP TABLE IF EXISTS graphrag."zorbs"'))
        await s.execute(text('CREATE TABLE graphrag."zorbs" (vendor text, gadget text, quarter integer, '
                             'units numeric, spend numeric)'))
        for r in ROWS:
            await s.execute(text('INSERT INTO graphrag."zorbs" VALUES (:v, :g, :q, :u, :s)'),
                            dict(zip("vgqus", r, strict=True)))
    meta = _meta()

    async def fake_cands(entity_ids, class_ids, qvec, **kw):
        return [{"id": NODE, "table": "zorbs", "meta": meta, "score": 2.0, "via": ["entity:1"]}]

    async def fake_metas(names):
        return {}

    async def fake_inventory():
        return {"zorbs": {"id": NODE, "iri": "https://x/o#TableMetadata_zorbs_1", "meta": meta}}

    monkeypatch.setattr(rs, "candidate_tables", fake_cands)
    monkeypatch.setattr(rs, "table_metas", fake_metas)
    monkeypatch.setattr(rs, "table_inventory", fake_inventory)
    yield meta
    async with session_scope() as s:
        await s.execute(text('DROP TABLE IF EXISTS graphrag."zorbs"'))
    await dispose_engine()


async def _go(router, question="What was the total annual spend?", **kw):
    return await rs.structured_evidence(question, router=router, entity_ids=[], class_ids=[], qvec=None, **kw)


def _results(ev: list[dict]) -> list[dict]:
    """Query results (not the no-match / value-check notes)."""
    return [e for e in ev if e.get("sql_source") in ("catalog", "form")]


def _payload(user: str, marker: str) -> list:
    tail = user.split(marker, 1)[1]
    start = tail.index("[")
    return json.JSONDecoder().raw_decode(tail[start:])[0]


@pytestdb
async def test_total_with_empty_group_key_is_not_counted_twice(zorbs):
    router = FakeRouter({"table_query_select": [{"needed": True, "calls": [
        {"table": "zorbs", "query_id": "annual_spend", "params": {}}]}]})
    ev, _plan = await _go(router)
    # G1 Overall 60 + G2 Overall 12; with "=" the NULL quarter never matched and
    # the parts were added as well (114)
    assert len(ev) == 1 and float(ev[0]["rows"][0][0]) == 72.0


@pytestdb
async def test_preview_shows_counts_then_final_calls_run(zorbs):
    router = FakeRouter({"table_query_select": [
        {"needed": False, "no_match": [{"part": "total", "reason": "doubt units > 0"}],
         "calls": [{"table": "zorbs", "query_id": "annual_spend", "params": {}}]},
        {"needed": True, "reason": "units > 0 leaves out nothing",
         "calls": [{"table": "zorbs", "query_id": "annual_spend", "params": {}}]}]})
    # a proposal marked not needed is still a proposal only when it has calls:
    # the model said needed=false here, so nothing is previewed
    ev, plan = await _go(router, preview=True)
    assert _results(ev) == []
    assert len(router.calls) == 1 and "preview" not in plan

    router = FakeRouter({"table_query_select": [
        {"needed": True, "no_match": [{"part": "total", "reason": "doubt units > 0"}],
         "calls": [{"table": "zorbs", "query_id": "annual_spend", "params": {}}]},
        {"needed": True, "reason": "units > 0 leaves out nothing",
         "calls": [{"table": "zorbs", "query_id": "annual_spend", "params": {}}]}]})
    ev, plan = await _go(router, preview=True)
    assert len(router.calls) == 2
    second = router.calls[1][1]
    assert "PREVIEW OF YOUR PROPOSED CALLS" in second and "PREVIEW OF" not in router.calls[0][1]
    entry = _payload(second, "PREVIEW OF YOUR PROPOSED CALLS")[0]
    assert entry["query_id"] == "annual_spend" and entry["rows_selected"] == 2
    left = {e["condition"]: e["rows"] for e in entry["left_out_by_condition"]}
    assert left["units > 0"] == 0              # V3 (units 0) is a part: the total rule drops it anyway
    assert left["quarter is empty"] == 1       # the quarterly Overall row
    assert [v for k, v in left.items() if k.startswith("vendor = 'Overall'")] == [4]
    assert entry["rows"] == [["72", "2"]] and entry["rows_shown_because"] == "one row"
    assert entry["result_rows"] == 1 and entry["columns"] == ["sum_spend", "rows_aggregated"]
    # the final reply replaces the proposal's no_match; its calls give the evidence
    assert "no_match" not in plan and plan["preview"]["final"][0]["query_id"] == "annual_spend"
    sql_ev = _results(ev)
    assert len(sql_ev) == 1 and float(sql_ev[0]["rows"][0][0]) == 72.0
    assert len(plan["calls"]) == 1 and plan["calls"][0]["call"] == 1


@pytestdb
async def test_preview_shows_rows_of_a_list_call_only_when_short(zorbs):
    router = FakeRouter({"table_query_select": [
        {"needed": True, "calls": [
            {"table": "zorbs", "query_id": "spend_by_gadget", "params": {"g": ["G1", "G2"]}},
            {"table": "zorbs", "query_id": "spend_by_vendor", "params": {"g": ["G1", "G2"]}}]},
        {"needed": True, "calls": [
            {"table": "zorbs", "query_id": "spend_by_gadget", "params": {"g": ["G1", "G2"]}}]}]})
    ev, plan = await _go(router, "Annual spend of G1 and G2?", preview=True)
    by_gadget, by_vendor = _payload(router.calls[1][1], "PREVIEW OF YOUR PROPOSED CALLS")
    assert sorted(by_gadget["rows"]) == [["G1", "60", "1"], ["G2", "12", "1"]]     # 2 rows for 2 values
    assert by_gadget["rows_selected"] == 2
    assert by_vendor["result_rows"] == 3 and isinstance(by_vendor["rows"], str)   # 3 rows > 2 values
    assert by_vendor["rows_selected"] == 5     # V1..V3 of G1, V1..V2 of G2: parts, never Overall
    assert {e["condition"].split(" (")[0]: e["rows"] for e in by_vendor["left_out_by_condition"]} == {
        "quarter is empty": 2, "vendor is not the total row 'Overall'": 2, "vendor is not empty": 0}
    assert [e["query_id"] for e in _results(ev)] == ["spend_by_gadget"]


@pytestdb
async def test_preview_reports_errors_and_unreadable_final_keeps_proposal(zorbs):
    router = FakeRouter({"table_query_select": [
        {"needed": True, "calls": [{"table": "zorbs", "query_id": "nope", "params": {}},
                                   {"table": "zorbs", "query_id": "annual_spend", "params": {}}]},
        "not json at all",
        {"needed": True, "calls": []}]})
    ev, plan = await _go(router, preview=True)
    entries = plan["preview"]["entries"]
    assert "not a stored query" in entries[0]["error"] and "rows_selected" in entries[1]
    assert "unreadable" in plan["preview"]["error"]
    # the proposal ran; its bad call is retried once like any failure
    assert [e["query_id"] for e in _results(ev)] == ["annual_spend"]
    assert plan["retried"] and len(router.calls) == 3


@pytestdb
async def test_form_runs_with_the_total_rule_and_is_labelled(zorbs):
    router = FakeRouter({"table_query_select": [{"needed": True, "calls": [
        {"table": "zorbs", "form": {"select": [{"agg": "sum", "column": "spend", "as": "s"}],
                                    "where": [{"column": "gadget", "op": "=", "value": "G2"},
                                              {"column": "quarter", "op": "is_null"}]}}]}]})
    ev, plan = await _go(router, "Annual spend of G2?")
    assert len(ev) == 1 and float(ev[0]["rows"][0][0]) == 12.0      # the Overall row, not 24
    assert ev[0]["sql_source"] == "form" and "not a verified stored query" in ev[0]["text"]
    assert plan["calls"][0]["source"] == "form" and plan["calls"][0]["params"] == {"f1": "G2"}


@pytestdb
async def test_form_value_absent_from_its_column_is_refused_and_retried(zorbs):
    router = FakeRouter({"table_query_select": [
        {"needed": True, "calls": [{"table": "zorbs", "form": {
            "select": [{"agg": "sum", "column": "spend", "as": "s"}],
            "where": [{"column": "gadget", "op": "=", "value": "G9"}]}}]},
        {"needed": True, "calls": []}]})
    ev, plan = await _go(router, "Spend of G9?")
    assert plan["retried"] and plan["calls"][0]["source"] == "form"
    assert plan["calls"][0].get("missing_values")
    assert "PREVIOUS ATTEMPT FAILED" in router.calls[1][1] and '"form"' in router.calls[1][1]
    assert _results(ev) == []


@pytestdb
async def test_preview_counts_a_form(zorbs):
    form = {"select": [{"agg": "sum", "column": "spend", "as": "s"}],
            "where": [{"column": "quarter", "op": "is_null"}, {"column": "units", "op": ">", "value": 0}]}
    router = FakeRouter({"table_query_select": [
        {"needed": True, "calls": [{"table": "zorbs", "form": form}]},
        {"needed": True, "calls": [{"table": "zorbs", "form": form}]}]})
    ev, plan = await _go(router, preview=True)
    entry = plan["preview"]["entries"][0]
    assert entry["form"] is True and entry["rows_selected"] == 2 and entry["rows"] == [["72", "2"]]
    assert float(_results(ev)[0]["rows"][0][0]) == 72.0


@pytestdb
async def test_no_counts_when_stored_sql_is_not_what_its_definition_compiles_to(zorbs):
    it = zorbs["metrics"][0]
    it["sql"] = it["sql"].replace('"units" > 0', '"units" >= 0')
    record_test(it, "passed")                         # selectable, but no longer its definition
    router = FakeRouter({"table_query_select": [
        {"needed": True, "calls": [{"table": "zorbs", "query_id": "annual_spend", "params": {}}]},
        {"needed": True, "calls": [{"table": "zorbs", "query_id": "annual_spend", "params": {}}]}]})
    _ev, plan = await _go(router, preview=True)
    entry = plan["preview"]["entries"][0]
    assert "rows_selected" not in entry and "left_out_by_condition" not in entry
    assert entry["result_rows"] == 1                  # the result itself is still reported


@pytestdb
async def test_only_rows_shown_in_the_preview_count_as_seen_values(zorbs, monkeypatch):
    seen_at: list[set[str]] = []
    real = rs.identifier_guard

    async def spy(sql, params, *, seen_values, **kw):
        seen_at.append(set(seen_values))
        return await real(sql, params, seen_values=seen_values, **kw)

    monkeypatch.setattr(rs, "identifier_guard", spy)
    router = FakeRouter({"table_query_select": [
        {"needed": True, "calls": [
            {"table": "zorbs", "query_id": "spend_by_gadget", "params": {"g": ["G1", "G2"]}},
            {"table": "zorbs", "query_id": "spend_by_vendor", "params": {"g": ["G1", "G2"]}}]},
        {"needed": True, "calls": [
            {"table": "zorbs", "query_id": "annual_spend", "params": {}}]}]})
    await _go(router, "Annual spend of G1 and G2?", preview=True)
    final = seen_at[-1]                               # the final round's first call
    assert {rs._norm_value("G1"), rs._norm_value("60")} <= final
    assert rs._norm_value("V3") not in final          # spend_by_vendor's rows were not shown
