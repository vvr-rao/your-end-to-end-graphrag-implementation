"""Corpus-independent invariants of the stored-query step, on GENERATED tables.

Every table, column and value here is made up from a seed: the structure seed
decides the shape (how many dimensions, which rows exist, which aggregates the
catalog holds and what they can filter), the name seed only decides what things
are called. The generator holds the rows, so the true answer is known without
the code under test. Invariants:

* total: a call marked "total" is refused only in favour of stored queries
  that can apply every filter the call fills; following the refusal returns the
  true total, and is never itself refused;
* list: one absent value of a list never costs the rows of the values present,
  and the absent value is reported;
* retry: a retry may repeat, unchanged, a reference of the call it replaces;
* naming: the same structure under other names takes the same decisions.
"""

from __future__ import annotations

import itertools
import os
import random
import uuid
from dataclasses import dataclass, field

import pytest

from backend.app.services.structured import retrieval_step as rs
from backend.app.services.structured.metadata import CATALOG_VERSION, finalize_item, items, record_test
from backend.app.services.structured.refine import measure_item
from backend.tests.unit.test_structured_profiler import FakeRouter

DSN = os.environ.get("ONTOLOGY_BUILD_TEST_DSN", "")
_SAFE = DSN.split("?")[0].rsplit("/", 1)[-1].endswith("_test")
pytestmark = pytest.mark.skipif(not _SAFE, reason="set ONTOLOGY_BUILD_TEST_DSN to a migrated database named *_test")

STRUCTURES = range(30)


class Names:
    """Unique pronounceable-free names, so nothing can match on meaning."""

    def __init__(self, seed: int):
        self.r, self.seen = random.Random(f"names-{seed}"), set()

    def __call__(self) -> str:
        while True:
            w = "".join(self.r.choice("bcdfghjklmnpqrstvwxz") for _ in range(9))
            if w not in self.seen:
                self.seen.add(w)
                return w


@dataclass
class World:
    table: str
    registry: str
    dims: list[str]
    year: str
    value: str
    rows: list[tuple]                      # (dim values..., year, value)
    meta: dict
    reg_meta: dict
    reg_col: str
    absent: str                            # in the registry, not in the table
    ids: dict[str, str] = field(default_factory=dict)      # query id -> structural label

    def true_rows(self, pins: dict[str, object]) -> list[tuple]:
        cols = [*self.dims, self.year]
        return [r for r in self.rows if all(
            r[cols.index(c)] in (v if isinstance(v, list) else [v]) for c, v in pins.items())]

    def true_total(self, pins: dict[str, object]) -> int:
        return sum(r[-1] for r in self.true_rows(pins))


def make_world(structure: int, naming: int) -> World:
    r, nm = random.Random(f"structure-{structure}"), Names(naming)
    table, registry, year, value = nm(), nm(), nm(), nm()
    dims = [nm() for _ in range(r.randint(2, 4))]
    domain = {d: [nm() for _ in range(r.randint(3, 4))] for d in dims}
    absent = nm()
    rows = [(*combo, y, r.randint(1, 10_000))
            for combo in itertools.product(*domain.values()) for y in (2001, 2002) if r.random() < 0.8]
    types = {**dict.fromkeys(dims, "text"), year: "integer", value: "numeric"}
    meta = {"table_name": table, "description": "generated", "catalog_version": CATALOG_VERSION,
            "source": {"rel_path": f"{table}.csv"},
            "columns": [{"name": c, "type": t, "role": "measure" if c == value else
                         "time" if c == year else "dimension"} for c, t in types.items()],
            "metrics": [], "filters": [], "queries": [], "lookups": [], "measures": []}
    ids: dict[str, str] = {}
    measure = {"id": nm(), "label": "observations", "description": "one observation", "value_column": value,
               "entity_columns": list(dims), "identity_columns": list(dims), "period_columns": [year],
               "qualifier_columns": [], "item": None}
    mi = measure_item(measure, meta)
    ids[mi["id"]] = "measure"
    meta["measures"].append(mi)
    for k in range(r.randint(1, 4)):       # aggregates: any grouping, any filters
        groups = sorted(r.sample(range(len(dims)), r.randint(0, len(dims) - 1)))
        filters = sorted(r.sample(range(len(dims)), r.randint(0, len(dims))))
        where = [{"column": dims[i], "op": "=", "param": dims[i], "optional": True} for i in filters]
        kind = r.choice(["param", "fixed", "none"])
        if kind == "param":
            where.append({"column": year, "op": "=", "param": year, "optional": True})
        elif kind == "fixed":
            where.append({"column": year, "op": "=", "value": 2001})
        agg = {"id": nm(), "label": "total", "description": "sum",
               "query": {"select": [*(dims[i] for i in groups), {"agg": "sum", "column": value, "as": "total"}],
                         "where": where, **({"group_by": [dims[i] for i in groups]} if groups else {})},
               "params": []}
        ids[agg["id"]] = f"agg{k}"
        meta["metrics"].append(agg)
    reg_col = nm()
    reg_meta = {"table_name": registry, "description": "generated", "catalog_version": CATALOG_VERSION,
                "source": {"rel_path": f"{registry}.csv"}, "columns": [{"name": reg_col, "type": "text"}],
                "metrics": [], "filters": [], "lookups": [], "measures": [],
                "queries": [{"id": nm(), "label": "all", "params": [], "query": {"select": [reg_col]}}]}
    ids[reg_meta["queries"][0]["id"]] = "registry"
    all_types = {table: types, registry: {reg_col: "text"}}
    for m in (meta, reg_meta):
        for sec, it in items(m):
            assert finalize_item(m, sec, it, all_types) is None, it
            record_test(it, "passed")
    # some columns list their values (checked against the list), others are
    # checked by an exact lookup in the table: both paths must behave alike
    listed = {d for d in dims if r.random() < 0.5}
    for _sec, it in items(meta):
        for p in it["params"]:
            if p.get("column") in listed:
                p["allowed_values"] = list(domain[p["column"]])
    return World(table, registry, dims, year, value, rows, meta, reg_meta, reg_col, absent, ids)


@pytest.fixture
async def load(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DSN)
    from sqlalchemy import text

    from backend.app.db.engine import dispose_engine, reset_engine_cache
    from backend.app.db.session import session_scope

    reset_engine_cache()
    made: list[str] = []

    async def _load(w: World) -> None:
        async with session_scope() as s:
            cols = ", ".join(f'"{d}" text' for d in w.dims)
            for t in (w.table, w.registry):
                await s.execute(text(f'DROP TABLE IF EXISTS graphrag."{t}"'))
                made.append(t)
            await s.execute(text(f'CREATE TABLE graphrag."{w.table}" ({cols}, "{w.year}" integer, "{w.value}" numeric)'))
            binds = ", ".join(f":c{i}" for i in range(len(w.dims) + 2))
            await s.execute(text(f'INSERT INTO graphrag."{w.table}" VALUES ({binds})'),
                            [{f"c{i}": v for i, v in enumerate(row)} for row in w.rows])
            await s.execute(text(f'CREATE TABLE graphrag."{w.registry}" ("{w.reg_col}" text)'))
            names = [*sorted({row[0] for row in w.rows}), w.absent]
            await s.execute(text(f'INSERT INTO graphrag."{w.registry}" VALUES (:v)'), [{"v": v} for v in names])

        async def cands(*a, **k):
            return [{"id": uuid.uuid4(), "table": m["table_name"], "meta": m, "score": 1.0, "via": []}
                    for m in (w.meta, w.reg_meta)]

        async def metas(names):
            return {}

        async def inventory():
            return {}

        monkeypatch.setattr(rs, "candidate_tables", cands)
        monkeypatch.setattr(rs, "table_metas", metas)
        monkeypatch.setattr(rs, "table_inventory", inventory)

    yield _load
    async with session_scope() as s:
        for t in made:
            await s.execute(text(f'DROP TABLE IF EXISTS graphrag."{t}"'))
    await dispose_engine()


async def ask(*replies):
    router = FakeRouter({"table_query_select": [
        *({"needed": True, "calls": r} for r in replies), {"needed": True, "calls": []}]})
    return await rs.structured_evidence("generated question", router=router, entity_ids=[], class_ids=[],
                                        qvec=None, max_calls=8, listing_max_rows=5000, max_rows=5000,
                                        listing_char_cap=500_000, char_cap=500_000)


def measure_id(w: World) -> str:
    return w.meta["measures"][0]["id"]


def base_params(w: World, pins: dict) -> dict:
    out = {k: v for k, v in pins.items() if k != w.year}
    y = pins.get(w.year)
    return {**out, f"{w.year}_from": y or 2001, f"{w.year}_to": y or 2002}


def pick_pins(w: World, structure: int) -> dict:
    r = random.Random(f"pins-{structure}")
    row = r.choice(w.rows)
    chosen = sorted(r.sample(range(len(w.dims)), r.randint(1, len(w.dims) - 1)))
    return {**{w.dims[i]: row[i] for i in chosen}, w.year: row[len(w.dims)]}


def rows_of(ev: list[dict], query_id: str) -> list[dict]:
    return [dict(zip(e["columns"], row, strict=True)) for e in ev
            if e["kind"] == "sql_result" and e["query_id"] == query_id for row in e["rows"]]


def total_of(rows: list[dict], pins: dict, value_col: str) -> float:
    keep = [x for x in rows if all(str(x[c]) == str(v) for c, v in pins.items() if c in x)]
    return sum(float(x[value_col]) for x in keep if x[value_col] is not None)


async def total_case(w: World, structure: int) -> list:
    """Run the total call, then every program-named alternative as a retry.
    Returns the decisions (structural labels only)."""
    pins = pick_pins(w, structure)
    truth = w.true_total(pins)
    call = {"table": w.table, "query_id": measure_id(w), "scope": "total", "params": base_params(w, pins)}
    ev, plan = await ask([call])
    first = plan["calls"][0]
    if not first.get("selection_error"):
        assert first["error"] is None, first
        assert total_of(rows_of(ev, measure_id(w)), pins, w.value) == truth
        return ["ran"]
    alts = first["total_alternatives"]
    assert alts, first
    for alt in alts:
        it = next(it for _s, it in items(w.meta) if it["id"] == alt)
        params = {p["name"]: pins[p["column"]] for p in it["params"] if p["column"] in pins}
        ev, plan = await ask([call], [{"table": w.table, "query_id": alt, "scope": "total", "params": params,
                                       "retry_of": 1}])
        retry = plan["calls"][1]
        assert retry.get("error") is None, (w.ids[alt], retry["error"])
        assert total_of(rows_of(ev, alt), pins, "total") == truth, w.ids[alt]
    return ["refused", *sorted(w.ids[a] for a in alts)]


@pytest.mark.parametrize("structure", STRUCTURES)
async def test_a_refused_total_is_always_answerable_by_what_it_is_refused_for(load, structure):
    w = make_world(structure, structure)
    await load(w)
    await total_case(w, structure)


async def test_the_generated_cases_cover_both_outcomes(load):
    seen = set()
    for structure in STRUCTURES:
        w = make_world(structure, structure)
        await load(w)
        try:
            seen.add((await total_case(w, structure))[0])
        except AssertionError:             # reported by the test above
            seen.add("failed")
    assert {"ran", "refused"} <= seen


def list_call(w: World, value) -> dict:
    return {"table": w.table, "query_id": measure_id(w), "listing": True,
            "params": base_params(w, {w.dims[0]: value})}


def check_list(w: World, ev: list[dict], plan: dict, present: list[str]) -> None:
    got = rows_of(ev, measure_id(w))
    want = w.true_rows({w.dims[0]: present})
    assert len(got) == len(want) and sum(float(x[w.value]) for x in got) == sum(x[-1] for x in want)
    told = " ".join(e["text"] for e in ev if e.get("query_id") == "value_check")
    assert w.absent in told, "the absent value must be reported"


@pytest.mark.parametrize("structure", STRUCTURES)
async def test_one_absent_list_value_never_costs_the_others(load, structure):
    w = make_world(structure, structure)
    await load(w)
    present = sorted({row[0] for row in w.rows})[:2]
    ev, plan = await ask([list_call(w, [present[0], w.absent, present[1]])])
    check_list(w, ev, plan, present)
    # nothing left once the absent values go: still refused, never widened to every value
    ev, plan = await ask([list_call(w, [w.absent, w.absent + "q"])])
    assert plan["calls"][0]["error"] and not rows_of(ev, measure_id(w))


@pytest.mark.parametrize("structure", STRUCTURES)
async def test_a_looked_up_list_with_an_absent_value_still_answers(load, structure):
    w = make_world(structure, structure)
    await load(w)
    look = {"table": w.registry, "query_id": w.reg_meta["queries"][0]["id"], "params": {}}
    ref = {"from_call": 1, "column": w.reg_col, "as_list": True}
    ev, plan = await ask([look, list_call(w, ref)])
    check_list(w, ev, plan, sorted({row[0] for row in w.rows}))


@pytest.mark.parametrize("structure", STRUCTURES)
async def test_a_retry_may_repeat_the_reference_of_the_call_it_replaces(load, structure):
    w = make_world(structure, structure)
    await load(w)
    good = next(row[1] for row in w.rows)
    look = {"table": w.registry, "query_id": w.reg_meta["queries"][0]["id"], "params": {}}
    ref = {"from_call": 1, "column": w.reg_col, "as_list": True}

    def second(v):
        c = list_call(w, ref)
        return {**c, "params": {**c["params"], w.dims[1]: v}}

    ev, plan = await ask([look, second(w.absent + "z")], [{**second(good), "retry_of": 1}])
    retry = next(c for c in plan["calls"] if c.get("retry"))
    assert retry["error"] is None, retry["error"]
    got = rows_of(ev, measure_id(w))
    want = w.true_rows({w.dims[1]: good})
    assert sum(float(x[w.value]) for x in got) == sum(x[-1] for x in want)
    # a reference the failed call did NOT make is not borrowed from the first attempt
    other = {**second(good), "retry_of": 1}
    other["params"] = {**other["params"], w.dims[0]: {**ref, "column": "nonesuch"}}
    _ev, plan = await ask([look, second(w.absent + "z")], [other])
    assert next(c for c in plan["calls"] if c.get("retry"))["error"]


@pytest.mark.parametrize("structure", STRUCTURES)
async def test_renaming_everything_changes_no_decision(load, structure):
    seen = []
    for naming in (structure, structure + 10_000):
        w = make_world(structure, naming)
        await load(w)
        try:
            total = await total_case(w, structure)
        except AssertionError:
            total = ["failed"]
        # rows are sorted by generated order, not by name, so the same rows are picked
        firsts = list(dict.fromkeys(row[0] for row in w.rows))[:2]
        _ev, plan = await ask([list_call(w, [*firsts, w.absent])])
        seen.append((total, [(w.ids[c["query_id"]], bool(c.get("error")), c.get("row_count"))
                             for c in plan["calls"]]))
    assert seen[0] == seen[1]


# --- summing the rows of a stored query (reshape sum) --------------------------------
# A second generated world, with the hazards that make a sum wrong. For every
# hazard the generator knows whether the sum is meaningful and what it is.

TOTAL = "total_mark"
HAZARDS = ("clean", "published_totals", "rate", "stock", "mixed_units", "versions", "top_n", "no_definition",
           "distinct_rows", "item_column", "duplicate_rows", "not_a_sum", "hidden_aggregates", "unproven")


def sum_world(structure: int, hazard: str, naming: int | None = None) -> tuple[World, dict]:
    """A table with one additive quantity, broken in one way. Returns the world
    and {"rowq"/"agg"/"measure": query id}. The true rows exclude whatever the
    hazard adds (total rows, repeated versions)."""
    r, nm = random.Random(f"sum-{structure}"), Names(structure + 500 if naming is None else naming)
    table, year, value, extra = nm(), nm(), nm(), nm()
    dims = [nm() for _ in range(r.randint(2, 3))]
    domain = [[nm() for _ in range(r.randint(3, 4))] for _ in dims]
    tmark = nm()
    rows = [(*c, y, r.randint(1, 10_000)) for c in itertools.product(*domain) for y in (2001, 2002)
            if r.random() < 0.85]
    load_rows = [(*x, "e1") for x in rows]
    if hazard == "published_totals":       # a row per group holding the total of dims[-1]
        for key in sorted({(*x[:len(dims) - 1], x[len(dims)]) for x in rows}):
            parts = [x for x in rows if (*x[:len(dims) - 1], x[len(dims)]) == key]
            load_rows.append((*key[:-1], tmark, key[-1], sum(x[-1] for x in parts), "e1"))
    if hazard in ("mixed_units", "item_column"):
        load_rows = [(*x[:-1], r.choice(["e1", "e2"])) for x in load_rows]
    if hazard == "versions":
        load_rows += [(*x[:-1], "e2") for x in load_rows]
    if hazard == "hidden_aggregates":      # overlapping groups of dims[0] values listed beside them, unmarked
        for members in (domain[0], domain[0][:2]):
            label = nm()
            load_rows += [(label, *x[1:], "e2") for x in rows if x[0] in members]
    if hazard == "duplicate_rows":
        load_rows += load_rows[:3]
    types = {**dict.fromkeys(dims, "text"), year: "integer", value: "numeric", extra: "text"}
    roles = {year: "time", value: "measure"}
    meta = {"table_name": table, "description": "generated", "catalog_version": CATALOG_VERSION,
            "source": {"rel_path": f"{table}.csv"},
            "columns": [{"name": c, "type": t, "role": roles.get(c, "dimension"),
                         **({"roles": ["unit"]} if c == extra and hazard == "mixed_units" else {}),
                         **({"unit": f"varies: see {extra}"} if c == value and hazard == "mixed_units" else {})}
                        for c, t in types.items()],
            "metrics": [], "filters": [], "queries": [], "lookups": [], "measures": [],
            "value_domains": ({extra: {"values": ["e1", "e2"]}} if hazard == "mixed_units" else {}),
            "analysis": {"grain": [*dims, year], "grain_unique": hazard not in ("duplicate_rows", "versions"),
                         "dependencies": {},
                         "repeats": ({value: [{"column": extra, "with": [], "share_identical": 1.0}]}
                                     if hazard == "versions" else {}),
                         "total_rows": ([{"column": dims[-1], "value": tmark, "groups_by": [*dims[:-1], year],
                                          "groups_compared": 9, "share_equal": 1.0, "measure": value}]
                                        if hazard == "published_totals" else [])}}
    measure = {"id": nm(), "label": "observations", "description": "one", "value_column": value,
               "entity_columns": list(dims), "identity_columns": list(dims), "period_columns": [year],
               "qualifier_columns": [extra] if hazard in ("mixed_units",) else [],
               "item": ({"column": extra, "values": ["e1", "e2"], "family": True}
                        if hazard == "item_column" else None),
               "population": ({"exclude": [{"column": dims[-1], "op": "in", "value": [tmark]}]}
                              if hazard == "published_totals" else {}),
               "calculations": ["value", "count"] if hazard == "not_a_sum" else ["value", "sum"],
               "aggregation_across_entities": "weighted_average" if hazard == "rate" else "sum",
               "aggregation_across_time": "none" if hazard == "stock" else "sum"}
    mi = measure_item(measure, meta)
    if hazard != "no_definition":
        meta["measures"].append(mi)
    select = [*dims, year, value]
    rowq = {"id": nm(), "label": "rows", "params": [], "query": {
        "select": select, "where": [{"column": year, "op": "=", "param": year, "optional": True}],
        **({"order_by": [{"column": value, "dir": "desc"}], "limit": 3} if hazard == "top_n" else {}),
        **({"distinct": True, "select": [dims[0], value]} if hazard == "distinct_rows" else {})}}
    agg = {"id": nm(), "label": "by first", "params": [], "query": {
        "select": [dims[0], {"agg": "sum", "column": value, "as": "part"}], "group_by": [dims[0]],
        "where": [{"column": year, "op": "=", "param": year, "optional": True}],
        **({"order_by": [{"column": "part", "dir": "desc"}], "limit": 2} if hazard == "top_n" else {})}}
    # the verified sums that show which dimensions may be collapsed (over which rows)
    only = [{"column": extra, "op": "=", "value": "e1"}] if hazard == "hidden_aggregates" else []
    agg["query"]["where"] = agg["query"]["where"] + only
    proofs = [] if hazard == "unproven" else [
        {"id": nm(), "label": "by one", "params": [], "query": {
            "select": [d, {"agg": "sum", "column": value, "as": "part"}], "group_by": [d], "where": list(only)}}
        for d in dims]
    avg = {"id": nm(), "label": "avg by first", "params": [], "query": {
        "select": [dims[0], {"agg": "avg", "column": value, "as": "mean"}], "group_by": [dims[0]]}}
    nd = {"id": nm(), "label": "distinct count", "params": [], "query": {
        "select": [dims[0], {"agg": "count_distinct", "column": dims[1], "as": "kinds"}], "group_by": [dims[0]]}}
    meta["queries"].append(rowq)
    meta["metrics"] += [agg, avg, nd, *proofs]
    for sec, it in items(meta):
        assert finalize_item(meta, sec, it, {table: types}) is None, it
        record_test(it, "passed")
    w = World(table, nm(), [*dims], year, value, rows, meta,
              {"table_name": "none", "columns": [], "queries": []}, "none", nm())
    w.ids = {"load": load_rows, "extra": extra, "tmark": tmark}
    return w, {"rowq": rowq["id"], "agg": agg["id"], "avg": avg["id"], "nd": nd["id"], "measure": mi["id"]}


@pytest.fixture
async def load_sum(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DSN)
    from sqlalchemy import text

    from backend.app.db.engine import dispose_engine, reset_engine_cache
    from backend.app.db.session import session_scope

    reset_engine_cache()
    made = []

    async def _load(w: World) -> None:
        cols = [*w.dims, w.year, w.value, w.ids["extra"]]
        kinds = ["text"] * len(w.dims) + ["integer", "numeric", "text"]
        async with session_scope() as s:
            await s.execute(text(f'DROP TABLE IF EXISTS graphrag."{w.table}"'))
            made.append(w.table)
            await s.execute(text(f'CREATE TABLE graphrag."{w.table}" ('
                                 + ", ".join(f'"{c}" {k}' for c, k in zip(cols, kinds, strict=True)) + ")"))
            await s.execute(text(f'INSERT INTO graphrag."{w.table}" VALUES ('
                                 + ", ".join(f":c{i}" for i in range(len(cols))) + ")"),
                            [{f"c{i}": v for i, v in enumerate(x)} for x in w.ids["load"]])

    yield _load
    async with session_scope() as s:
        for t in made:
            await s.execute(text(f'DROP TABLE IF EXISTS graphrag."{t}"'))
    await dispose_engine()


async def run_sum(w: World, qid: str, column: str, *, group_by=(), **params):
    call = {"table": w.table, "query_id": qid, "params": params, "scope": "total",
            "reshape": {"aggregate": [{"fn": "sum", "column": column}],
                        **({"group_by": list(group_by)} if group_by else {})}}
    rec, res, err = await rs._execute(call, {w.table: {"meta": w.meta}}, max_rows=5000, timeout_ms=5000,
                                      all_tables={w.table})
    if err:
        return None, err
    idx = {c: i for i, c in enumerate(res.columns)}
    return [{c: row[i] for c, i in idx.items()} for row in res.rows], rec


def one_sum(out, column) -> float:
    return sum(float(x[f"sum_{column}"]) for x in out)


def true_sum(w: World, year=None) -> int:
    return sum(x[-1] for x in w.rows if year is None or x[len(w.dims)] == year)


SUMS = range(8)


@pytest.mark.parametrize("structure", SUMS)
@pytest.mark.parametrize("hazard", HAZARDS)
async def test_a_sum_is_the_true_total_or_is_refused(load_sum, structure, hazard):
    w, q = sum_world(structure, hazard)
    await load_sum(w)
    y = f"{w.year}"
    tries = {
        "rows, one year": (q["rowq"], w.value, {y: 2001}, 2001),
        "rows, all years": (q["rowq"], w.value, {}, None),
        "groups, one year": (q["agg"], "part", {y: 2001}, 2001),
        "groups, all years": (q["agg"], "part", {}, None),
    }
    if hazard not in ("no_definition", "duplicate_rows"):  # a measure with duplicates fails its own check
        extra = {w.ids["extra"]: "e1"} if hazard == "mixed_units" else {}
        tries["measure, one year"] = (q["measure"], w.value, {f"{y}_from": 2001, f"{y}_to": 2001, **extra}, 2001)
        tries["measure, all years"] = (q["measure"], w.value, {f"{y}_from": 2001, f"{y}_to": 2002, **extra}, None)
    got = {}
    for name, (qid, col, params, year) in tries.items():
        out, why = await run_sum(w, qid, col, **params)
        got[name] = out is not None
        if out is not None and hazard != "mixed_units":
            assert one_sum(out, col) == true_sum(w, year), (hazard, name)
        if out is None:
            assert "sum" in why, why
    if hazard in ("clean", "published_totals"):
        assert all(got.values()), got                  # never refused without a reason
    elif hazard == "stock":
        assert got["rows, one year"] and got["groups, one year"] and got["measure, one year"]
        assert not (got["rows, all years"] or got["groups, all years"] or got["measure, all years"])
    elif hazard == "mixed_units":                      # only where the unit is fixed to one value
        assert got["measure, one year"] and not got["rows, one year"] and not got["groups, one year"]
        out, _ = await run_sum(w, q["measure"], w.value, **tries["measure, one year"][2])
        assert one_sum(out, w.value) == sum(x[-2] for x in w.ids["load"] if x[-1] == "e1" and x[len(w.dims)] == 2001)
    elif hazard == "item_column":
        assert not any(got.values()), got
        out, why = await run_sum(w, q["measure"], w.value, **{f"{y}_from": 2001, f"{y}_to": 2001,
                                                              w.ids["extra"]: "e2"})
        assert out is not None, why
        assert one_sum(out, w.value) == sum(x[-2] for x in w.ids["load"] if x[-1] == "e2" and x[len(w.dims)] == 2001)
    elif hazard == "hidden_aggregates":    # only the query that leaves the aggregates out
        assert got["groups, one year"] and got["groups, all years"]
        assert not any(v for k, v in got.items() if not k.startswith("groups")), got
    elif hazard in ("unproven", "rate", "no_definition", "versions", "not_a_sum"):
        assert not any(got.values()), got
    elif hazard == "top_n":
        assert not got["rows, one year"] and not got["groups, one year"]
        assert got["measure, one year"]
    else:                                              # distinct_rows, duplicate_rows
        assert not got["rows, one year"]


@pytest.mark.parametrize("structure", SUMS)
async def test_averages_and_distinct_counts_are_never_summed(load_sum, structure):
    w, q = sum_world(structure, "clean")
    await load_sum(w)
    assert (await run_sum(w, q["avg"], "mean"))[0] is None
    assert (await run_sum(w, q["nd"], "kinds"))[0] is None
    assert (await run_sum(w, q["rowq"], w.dims[0]))[0] is None       # not a number
    assert (await run_sum(w, q["rowq"], "nonesuch"))[0] is None


@pytest.mark.parametrize("structure", SUMS)
async def test_a_total_and_its_parts_are_never_added_together(load_sum, structure):
    w, q = sum_world(structure, "published_totals")
    await load_sum(w)
    span = {f"{w.year}_from": 2001, f"{w.year}_to": 2002}
    part = next(x[len(w.dims) - 1] for x in w.rows)
    # the same table read through a query whose list parameter names the total and a part
    item = {"id": "mix", "label": "mix", "params": [], "query": {
        "select": [*w.dims, w.year, w.value],
        "where": [{"column": w.dims[-1], "op": "=", "param": "p", "optional": True}]}}
    w.meta["queries"].append(item)
    types = {c["name"]: c["type"] for c in w.meta["columns"]}
    assert finalize_item(w.meta, "queries", item, {w.table: types}) is None
    record_test(item, "passed")
    out, _why = await run_sum(w, "mix", w.value, p=[w.ids["tmark"], part])
    assert out is None
    out, why = await run_sum(w, "mix", w.value, p=w.ids["tmark"])
    assert out is not None and one_sum(out, w.value) == true_sum(w), why
    out, why = await run_sum(w, q["measure"], w.value, **span)
    assert out is not None and one_sum(out, w.value) == true_sum(w), why


@pytest.mark.parametrize("structure", SUMS)
async def test_a_grouped_sum_matches_every_group(load_sum, structure):
    w, q = sum_world(structure, "clean")
    await load_sum(w)
    d = w.dims[1]
    out, why = await run_sum(w, q["rowq"], w.value, group_by=[d])
    assert out is not None, why
    assert {x[d]: float(x[f"sum_{w.value}"]) for x in out} == {
        v: sum(x[-1] for x in w.rows if x[1] == v) for v in {x[1] for x in w.rows}}
    assert all(int(x[f"rows_summed_{w.value}"]) == sum(r[1] == x[d] for r in w.rows) for x in out)


@pytest.mark.parametrize("structure", SUMS)
@pytest.mark.parametrize("hazard", HAZARDS)
def test_renaming_everything_changes_no_sum_decision(structure, hazard):
    from backend.app.services.structured.additivity import sum_refusal

    def decisions(naming: int) -> list:
        w, q = sum_world(structure, hazard, naming)
        by_id = {it["id"]: (sec, it) for sec, it in items(w.meta)}
        out = []
        for kind, column in (("rowq", w.value), ("agg", "part"), ("avg", "mean"), ("nd", "kinds"), ("measure", w.value)):
            if q[kind] not in by_id:
                continue
            for params in ({}, {w.year: 2001}, {f"{w.year}_from": 2001, f"{w.year}_to": 2001}):
                for groups in ([], [w.dims[0]], [w.ids["extra"]]):
                    out.append((kind, sum_refusal(w.meta, *by_id[q[kind]], params, column, groups) is None))
        return out

    assert decisions(structure + 500) == decisions(structure + 90_000)
