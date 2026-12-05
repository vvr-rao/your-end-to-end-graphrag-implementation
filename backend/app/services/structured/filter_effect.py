"""How many rows a stored total's own fixed conditions leave out -- measured.

A stored sum often carries conditions written when it was made (`amount is
present`, `units > 0`). Reading the query, nobody can tell whether they change
the total. This counts it: the same query, same parameters, with and without
those conditions, COUNTing the summed column instead of adding it.

Conditions that SELECT what is summed are kept on both sides: every parameter,
every literal `=` / `in` / `between` / text match, and anything on a total-row
column. What remains is literal and excluding: not empty, >, >=, <, <=, !=,
not in. Compiled by the query builder like any stored query. No LLM.
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from backend.app.services.structured.metadata import column_types, compile_item, item_totals
from backend.app.services.structured.query_builder import QuerySpecError, merge_params
from backend.app.services.structured.sql_guard import SqlGuardError

_OPS = {"not_null": "is not empty", ">": ">", ">=": ">=", "<": "<", "<=": "<=", "!=": "is not", "<>": "is not",
        "not_in": "is not one of"}
MAX_GROUPS = 2000


def _column(raw: Any) -> str | None:
    if isinstance(raw, dict):
        return None if raw.get("fn") else str(raw.get("column") or "") or None
    return str(raw).split(".")[-1] if raw else None


def fixed_conditions(meta: dict, section: str, item: dict) -> list[dict]:
    """The literal, excluding conditions of a stored query."""
    totals = item_totals(meta, section, item).get(meta["table_name"]) or {}
    out = []
    for w in (item.get("query") or {}).get("where") or []:
        if not isinstance(w, dict) or w.get("param") not in (None, ""):
            continue
        col = _column(w.get("column"))
        if col and col not in totals and str(w.get("op") or "=").lower() in _OPS:
            out.append(w)
    return out


def condition_text(w: dict) -> str:
    op = str(w["op"]).lower()
    vals = w.get("value")
    tail = "" if op == "not_null" else " " + (", ".join(map(str, vals)) if isinstance(vals, list) else str(vals))
    return f"{_column(w['column'])} {_OPS[op]}{tail}"


def count_queries(meta: dict, section: str, item: dict) -> tuple[list[str], list[dict], list] | None:
    """(summed columns, the conditions measured, [kept, all] compiled counts),
    or None when the query is no single-table sum with such conditions, or its
    stored SQL is not what its definition compiles to."""
    spec = item.get("query")
    if not isinstance(spec, dict) or spec.get("join") or spec.get("from") or section == "lookups":
        return None
    sums = [s for s in spec.get("select") or [] if isinstance(s, dict) and str(s.get("agg") or "").lower() == "sum"]
    conds = fixed_conditions(meta, section, item)
    if not sums or not conds:
        return None
    types = {meta["table_name"]: column_types(meta)}
    plain = [s for s in spec["select"] if not (isinstance(s, dict) and s.get("agg"))]
    counts = [{"agg": "count", "column": s["column"], "as": f"n_{i}"} for i, s in enumerate(sums)]
    base = {k: v for k, v in spec.items() if k not in {"order_by", "limit", "select"}}
    out = []
    try:
        if compile_item(meta, section, item, types).sql != item.get("sql"):
            return None
        for where in (spec["where"], [w for w in spec["where"] if not any(w is c for c in conds)]):
            probe = {"id": item["id"], "query": {**base, "select": plain + counts, "where": where}}
            built = compile_item(meta, section, probe, types)
            out.append((built.sql, merge_params(built, item.get("params"))))
    except (QuerySpecError, SqlGuardError, KeyError, TypeError):
        return None
    return [str(_column(s["column"])) for s in sums], conds, out


async def measure(meta: dict, section: str, item: dict, params: dict,
                  run: Callable[[str, dict, list[dict]], Awaitable[Any]]) -> str | None:
    """The evidence sentence, or None when it does not apply or cannot be counted."""
    built = count_queries(meta, section, item)
    if built is None:
        return None
    cols, conds, queries = built
    totals: list[list[int]] = []
    for sql, declared in queries:
        res = await run(sql, params, declared)
        if res is None or res.error or res.truncated:
            return None
        at = [res.columns.index(f"n_{i}") for i in range(len(cols))]
        totals.append([sum(int(r[k] or 0) for r in res.rows) for k in at])
    kept, every = totals
    if any(k > a for k, a in zip(kept, every, strict=True)):
        return None
    what = "; ".join(f"{a - k} of the {a} rows that hold a value in {c}"
                     for c, k, a in zip(cols, kept, every, strict=True))
    return (f"Measured: this query's own fixed conditions ({'; '.join(condition_text(w) for w in conds)}) "
            f"leave out {what}, for the same parameters.")
