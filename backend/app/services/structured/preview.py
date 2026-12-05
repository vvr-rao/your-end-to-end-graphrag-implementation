"""Preview of a proposed table call, shown to the model before it commits.

The selection model first PROPOSES its calls. The program runs each one and
reports, per call:

* how many source rows it selects (rows that pass every condition of its
  WHERE, before grouping, DISTINCT or LIMIT) -- counted with COUNT(*);
* for each condition the call did not fill itself -- a fixed condition stored
  with the query (``units > 0``, ``value is not empty``), the program's
  total-row rule, the empty-key rule -- how many rows that condition alone
  leaves out (the count without it minus the count with it);
* the result rows ONLY when (i) the result is one row (a MIN / MAX / SUM /
  COUNT answer), or (ii) the call passes a list of values to a filter and the
  result has no more rows than the list has values. Otherwise only the row
  count and the column names.

The model then returns its final calls. Nothing here calls an LLM; counts are
read-only statements under the same timeout and table guard as every query.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from backend.app.services.structured.query_builder import Built

MAX_CONDITIONS = 6          # conditions measured per call
MAX_SHOWN_ROWS = 25         # rows a list call may show (also the list cap)

_OP_TEXT = {"=": "=", "!=": "is not", "<>": "is not", "<": "<", "<=": "<=", ">": ">", ">=": ">=",
            "in": "is one of", "not_in": "is not one of", "between": "between", "contains": "contains",
            "ilike": "matches", "is_null": "is empty", "not_null": "is not empty"}


def _col(raw: Any) -> str:
    if isinstance(raw, dict):
        fn = raw.get("fn")
        base = str(raw.get("column") or "")
        return f"{fn}({base})" if fn else base
    return str(raw).split(".")[-1]


def condition_text(part: dict) -> str:
    """Plain words for one WHERE part (see ``Built.where_parts``)."""
    kind = part.get("kind")
    if kind == "total":
        col, val = part.get("column"), part.get("value")
        if part.get("reads") == "parts":
            return (f"{col} is not the total row {val!r} (program rule: the query lists {col}, so it reads "
                    f"the parts, not the total)")
        return (f"{col} = {val!r}, the total row of each group (program rule: the query does not use {col}, so "
                f"it reads the published total instead of adding up its parts)")
    if kind == "empty":
        return f"{', '.join(part.get('columns') or [])} is not empty (program rule: an empty key is no value)"
    cond = part.get("cond") or {}
    op = str(cond.get("op") or "=").lower()
    words = _OP_TEXT.get(op, op)
    if op in {"is_null", "not_null"}:
        return f"{_col(cond.get('column'))} {words}"
    if cond.get("param") not in (None, ""):
        rhs = ", ".join(map(str, cond["param"])) if isinstance(cond["param"], list) else str(cond["param"])
        return f"{_col(cond.get('column'))} {words} :{rhs}"
    val = cond.get("value")
    rhs = ", ".join(map(str, val)) if isinstance(val, list) else str(val)
    return f"{_col(cond.get('column'))} {words} {rhs}"


def count_sql(built: Built, skip: int | None = None) -> str | None:
    """COUNT(*) over the call's FROM and WHERE, leaving out WHERE part ``skip``."""
    if not built.from_sql:
        return None
    parts = [p["sql"] for i, p in enumerate(built.where_parts) if i != skip]
    return (f"SELECT COUNT(*) AS yegi_rows FROM {built.from_sql}"
            + (" WHERE " + " AND ".join(parts) if parts else ""))


def measured_parts(built: Built) -> list[int]:
    """Indexes of the WHERE parts whose effect is reported: everything the call
    does not fill itself (fixed, total-row and empty-key conditions)."""
    return [i for i, p in enumerate(built.where_parts) if p.get("kind") != "param"][:MAX_CONDITIONS]


def list_sizes(params: dict | None) -> list[int]:
    return [len(v) for v in (params or {}).values() if isinstance(v, list) and len(v) > 1]


def show_rows(row_count: int, params: dict | None, *, truncated: bool = False) -> str | None:
    """Why the result rows may be shown (None = counts only)."""
    if truncated:
        return None
    if row_count == 1:
        return "one row"
    sizes = list_sizes(params)
    if sizes and 0 < row_count <= max(sizes) <= MAX_SHOWN_ROWS:
        return f"{row_count} row(s) for a list of {max(sizes)} value(s)"
    return None


async def measure(built: Built, params: dict, declared: list[dict],
                  run: Callable[[str, dict, list[dict]], Awaitable[Any]]) -> dict | None:
    """{"rows_selected": n, "left_out": [{"condition", "rows"}]} or None when
    the call cannot be counted (legacy SQL, an error, a timeout)."""
    from backend.app.services.structured.reshape import ReshapeError, listify

    sql = count_sql(built)
    if sql is None:
        return None

    async def count(stmt: str) -> int | None:
        bound = dict(params)
        try:
            stmt, dec, _ = listify(stmt, bound, declared)
        except ReshapeError:
            return None
        res = await run(stmt, bound, dec)
        if res is None or getattr(res, "error", None) or not res.rows:
            return None
        return int(res.rows[0][res.columns.index("yegi_rows")] or 0)

    selected = await count(sql)
    if selected is None:
        return None
    out: dict[str, Any] = {"rows_selected": selected, "left_out": []}
    for i in measured_parts(built):
        n = await count(count_sql(built, skip=i))
        if n is None:
            continue
        out["left_out"].append({"condition": condition_text(built.where_parts[i]),
                                "rows": max(n - selected, 0)})
    return out


def preview_entry(n: int, rec: dict, res: Any, counts: dict | None) -> dict:
    """What the model sees about proposed call ``n``."""
    e: dict[str, Any] = {"call": n, "table": rec.get("table")}
    if rec.get("query_id"):
        e["query_id"] = rec["query_id"]
    if rec.get("source") == "form":
        e["form"] = True
    if rec.get("params") is not None:
        e["params"] = rec.get("params")
    if rec.get("error"):
        e["error"] = rec["error"]
        for k in ("invalid_values", "missing_values", "unsupported_identifiers", "total_alternatives",
                  "value_combinations"):
            if rec.get(k):
                e[k] = rec[k]
        return e
    if res is None:
        return e
    e["result_rows"] = res.total_rows if res.total_rows is not None else res.row_count
    e["columns"] = list(res.columns)
    if counts:
        e["rows_selected"] = counts["rows_selected"]
        if counts["left_out"]:
            e["left_out_by_condition"] = counts["left_out"]
    why = show_rows(res.row_count, res.params, truncated=bool(res.truncated))
    if why:
        e["rows"] = [list(r) for r in res.rows[:MAX_SHOWN_ROWS]]
        e["rows_shown_because"] = why
    else:
        e["rows"] = "not shown (shown only for a one-row result, or a list call with no more rows than values)"
    for k in ("missing_values", "invalid_values", "substituted", "reshape_note", "empty_excluded"):
        if rec.get(k):
            e[k] = rec[k]
    return e
