"""Query FORM: a one-off query the selection model fills in when no stored
query answers a part of the question.

The model never writes SQL. It fills the same JSON shape a stored query is
kept in (select / where / group_by / order_by / limit), restricted to the ONE
table it names (no join, no other table). The program then:

* turns every value the form compares for equality or a match (=, in,
  between, contains, ilike) into a bound parameter, so the value checks
  (absent values, identifier guard) apply exactly as for a stored query;
  comparisons and exclusions (>, <, !=, not_in, empty tests) stay literal --
  the preview reports how many rows each leaves out;
* compiles it with the query builder, so the table's total-row rule applies
  (a published total is never added to its parts) and every aggregate returns
  rows_aggregated and its period span;
* runs it read-only under the same table guard and timeout.

Its result is marked as written for this question, not a verified stored query.
"""

from __future__ import annotations

from typing import Any

from backend.app.services.structured.metadata import column_types, compile_item
from backend.app.services.structured.query_builder import QuerySpecError, merge_params
from backend.app.services.structured.sql_guard import SqlGuardError

FORM_KEYS = {"select", "distinct", "where", "group_by", "order_by", "limit"}
MAX_FORM_CALLS = 2              # form calls per batch
_PARAM_OPS = {"=", "in", "between", "contains", "ilike"}
FORM_LABEL = "query form (written for this question; not a verified stored query)"


class FormError(ValueError):
    """The form cannot be used (unknown key, unknown column, bad shape)."""


def form_item(call: dict, meta: dict, n: int = 1) -> tuple[dict, dict[str, Any]]:
    """(item with compiled ``sql`` / ``params``, the call's parameter values)."""
    form = call.get("form")
    if not isinstance(form, dict):
        raise FormError("form must be a JSON object {select, where, group_by, order_by, limit}")
    unknown = set(form) - FORM_KEYS
    if unknown:
        raise FormError(f"unknown form key(s) {', '.join(sorted(unknown))} (a form reads only the table "
                        f"it names: {', '.join(sorted(FORM_KEYS))})")
    if call.get("reshape") not in (None, {}, []):
        raise FormError("a form aggregates, groups and orders itself; reshape is for stored queries")
    params: dict[str, Any] = dict(call.get("params") or {}) if isinstance(call.get("params"), dict) else {}
    where = []
    for i, cond in enumerate(form.get("where") or [], start=1):
        if not isinstance(cond, dict):
            raise FormError("each where entry must be an object {column, op, value}")
        cond = dict(cond)
        op = str(cond.get("op") or "=").lower()
        if cond.get("param") not in (None, ""):
            names = cond["param"] if isinstance(cond["param"], list) else [cond["param"]]
            absent = [p for p in names if p not in params]
            if absent:
                raise FormError(f"where param(s) {', '.join(map(str, absent))} have no value in params")
            if op == "in":
                cond["op"] = "="          # a list value becomes an IN (see reshape.listify)
            where.append(cond)
            continue
        if "value" not in cond or op not in _PARAM_OPS:
            where.append(cond)            # literal comparison / exclusion / empty test
            continue
        val = cond.pop("value")
        if op == "between":
            if not isinstance(val, list) or len(val) != 2:
                raise FormError(f"between on {cond.get('column')!r} needs two values [from, to]")
            names = [f"f{i}_from", f"f{i}_to"]
            params[names[0]], params[names[1]] = val
            where.append({**cond, "param": names})
            continue
        name = f"f{i}"
        params[name] = val
        where.append({**cond, "op": "=" if op == "in" else op, "param": name})
    spec = {k: form[k] for k in ("select", "distinct", "group_by", "order_by", "limit") if k in form}
    spec["where"] = where
    item = {"id": f"form_{n}", "label": FORM_LABEL, "query": spec, "params": []}
    try:
        built = compile_item(meta, "queries", item, {meta["table_name"]: column_types(meta)})
    except (QuerySpecError, SqlGuardError) as exc:
        raise FormError(str(exc)) from exc
    item.update({"sql": built.sql, "params": merge_params(built, None), "tables": sorted(built.tables),
                 "empty_excluded": list(built.empty_excluded),
                 "added_conditions": list(built.added_conditions)})
    return item, params
