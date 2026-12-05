"""Single rules of :mod:`structured.additivity`, on the generated world (no database)."""

from __future__ import annotations

import pytest

from backend.app.services.structured import retrieval_step as rs
from backend.app.services.structured.additivity import sum_refusal
from backend.app.services.structured.reshape import ReshapeError, reshape_sql
from backend.app.services.structured.sql_exec import SqlResult
from backend.tests.unit.test_structured_generic_invariants import sum_world


def world(hazard="clean"):
    w, q = sum_world(1, hazard)
    item = next(x for x in w.meta["queries"] if x["id"] == q["rowq"])
    return w, item


def why(w, item, section="queries", groups=(), **params):
    return sum_refusal(w.meta, section, item, params, w.value, list(groups))


def test_the_clean_row_query_may_be_summed():
    w, item = world()
    assert why(w, item) is None


def test_a_unit_column_alone_must_be_fixed_or_grouped():
    w, item = world("mixed_units")
    w.meta["measures"][0]["measure"]["qualifier_columns"] = []
    assert "different quantities" in why(w, item)
    assert why(w, item, groups=[w.ids["extra"]]) is None


def test_a_qualifier_alone_must_be_fixed_or_grouped():
    w, item = world()
    w.meta["measures"][0]["measure"]["qualifier_columns"] = [w.ids["extra"]]
    assert "different quantities" in why(w, item)
    assert why(w, item, groups=[w.ids["extra"]]) is None


def test_joins_and_one_row_per_group_are_refused():
    w, item = world()
    assert "joins" in why(w, item, section="lookups")
    assert "joins" in why(w, {**item, "query": {**item["query"], "join": [{"table": "x"}]}})
    assert "one row per group" in why(w, {**item, "query": {**item["query"], "distinct_on": [w.dims[0]]}})


@pytest.mark.parametrize("op", ["ilike", ">=", "not_in"])
def test_a_filter_that_may_keep_totals_with_their_parts_is_refused(op):
    w, item = world("published_totals")
    cond = {"column": w.dims[-1], "op": op, "value": ["other"] if op == "not_in" else "other"}
    assert "total rows" in why(w, {**item, "query": {**item["query"], "where": [cond]}})
    fine = {"column": w.dims[-1], "op": "not_in", "value": [w.ids["tmark"]]}
    assert why(w, {**item, "query": {**item["query"], "where": [fine]}}) is None


def test_a_measure_that_failed_its_tests_says_nothing():
    w, item = world()
    w.meta["measures"][0]["verification"]["status"] = "failed"
    assert "no measure" in why(w, item)


def test_a_sum_is_refused_when_nothing_checked_it():
    with pytest.raises(ReshapeError, match="may not be added up"):
        reshape_sql("SELECT v FROM t", {"aggregate": [{"fn": "sum", "column": "v"}]}, {"v": "numeric"}, max_rows=5)


def test_the_note_on_a_single_part_does_not_call_it_a_part():
    res = SqlResult(sql="s", params={}, columns=["v"], rows=[["5"]], row_count=1)
    rec = {"table": "t", "query_id": "q", "total_without_aggregate": True}
    for extra in ({}, {"listing": True}):
        assert rs.TOTAL_PARTS_NOTE in rs._evidence_text({**rec, **extra}, res, {}, 5000)
        one = rs._evidence_text({**rec, **extra, "single_part": True}, res, {}, 5000)
        assert rs.ONE_PART_NOTE in one and rs.TOTAL_PARTS_NOTE not in one


def test_a_column_that_identifies_rows_is_never_summed():
    w, item = world()
    w.meta["measures"][0]["measure"]["identity_columns"] = [*w.dims, w.value]
    assert "identifies rows" in why(w, item)


def test_a_list_naming_the_total_and_a_part_is_refused():
    w, item = world("published_totals")
    item = {**item, "query": {**item["query"], "where": [{"column": w.dims[-1], "op": "=", "param": "p"}]},
            "params": [{"name": "p", "type": "text", "column": w.dims[-1]}]}
    assert "added to its parts" in why(w, item, p=[w.ids["tmark"], "other"])
    assert why(w, item, p=w.ids["tmark"]) is None


# --- what counts as proof that a dimension lists parts that do not overlap ---

def only_proof(change=None, **query):
    """The clean world whose one proof per dimension is altered; the row query
    must then be refused for those dimensions."""
    w, item = world()
    for it in w.meta["metrics"]:
        if any(isinstance(s, dict) and s.get("agg") == "sum" for s in it["query"]["select"]):
            it["query"] = {**it["query"], **query}
            if change:
                change(w, it)
    return w, item


def test_a_top_n_list_proves_nothing():
    w, item = only_proof(limit=3)
    assert "nothing shows" in why(w, item)


def test_an_unverified_query_proves_nothing():
    w, item = only_proof(lambda w, it: it["verification"].update(status="failed"))
    assert "nothing shows" in why(w, item)


def test_another_calculation_proves_nothing():
    w, item = only_proof(lambda w, it: it["query"]["select"][-1].update(agg="max"))
    assert "nothing shows" in why(w, item)


def test_a_proof_for_one_value_of_a_column_needs_that_column_fixed():
    def need(w, it):
        it["query"]["where"] = [{"column": w.ids["extra"], "op": "=", "param": "e"}]
        it["params"] = [{"name": "e", "type": "text", "column": w.ids["extra"]}]

    w, item = only_proof(need)
    assert "nothing shows" in why(w, item)
    fixed = {**item, "query": {**item["query"], "where": [{"column": w.ids["extra"], "op": "=", "value": "e1"}]}}
    assert why(w, fixed) is None


def test_grouping_by_a_code_does_not_prove_its_name_collapses():
    w, item = world()
    code, name = w.dims[0], w.ids["extra"]
    w.meta["measures"][0]["measure"]["dimension_columns"] = [name]
    assert why(w, item) is None
    w.meta["analysis"]["dependencies"] = {d: [name] for d in w.dims}       # every grouping fixes the name
    assert name in why(w, item)
    assert code not in why(w, item)
