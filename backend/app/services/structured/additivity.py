"""When the rows of a stored query may be added up (reshape ``sum``).

Refused unless the stored metadata gives a reason to allow it; everything is
read from measured structure and the verified definitions, never from names:

* the column is a plain column of the table, a stored ``sum`` or a row count
  -- never an average, minimum, maximum or distinct count;
* every measure defined on the column lists sum as a valid calculation and
  says it is summed across entities (and across time, when the summed rows span more than one period); a column no
  measure defines is not summed;
* the rows are all of the population: no top-N limit, no DISTINCT, no join;
* a column that makes the value a different quantity (unit, item, qualifier)
  is fixed to one value or grouped by;
* rows are not repeated: the table's grain is unique (or the query is a
  measure, whose own one-value-per-observation check passed) and no column
  across which the value was measured to repeat (a report or version) is open;
* a published total row is never added to its own parts;
* every dimension the sum collapses is PROVEN to list parts that do not
  overlap: a verified stored sum of the same column already collapses it under
  conditions this query also has, or its measured total rows equal the sum of
  their parts. A dimension can list groups beside their members (a region next
  to its countries) without any row saying so; nothing but such proof shows it
  does not.
"""

from __future__ import annotations

from typing import Any


def _base(col: Any) -> str:
    if isinstance(col, dict):
        col = col.get("column")
    return str(col).split(".")[-1]


def _pinned(desc: dict, params: dict) -> set[str]:
    """Columns the call restricts to ONE value."""
    given = {k: v for k, v in (params or {}).items() if v not in (None, "", [])}

    def one(v: Any) -> Any:
        if isinstance(v, list):
            return v[0] if len(v) == 1 else None
        return v

    out = {_base(f["column"]) for f in desc.get("fixed_conditions") or []
           if f.get("column") and (f.get("op") == "=" or (f.get("op") == "in" and one(f.get("value")) is not None))}
    spans: dict[str, list] = {}
    for e in desc.get("parameters") or []:
        if e.get("name") not in given or not e.get("column"):
            continue
        if e.get("op") in ("=", "in", None) and one(given[e["name"]]) is not None:
            out.add(_base(e["column"]))
        elif e.get("op") == "between":
            spans.setdefault(_base(e["column"]), []).append(given[e["name"]])
    out |= {c for c, v in spans.items() if len(v) == 2 and str(v[0]) == str(v[1])}
    return out


def _conditions(desc: dict) -> set[tuple[str, str, str]]:
    return {(_base(f["column"]), str(f.get("op")), str(f.get("value")))
            for f in desc.get("fixed_conditions") or [] if f.get("column")}


def _determined(meta: dict, cols: set[str]) -> set[str]:
    """``cols`` and the columns their values fix (a code fixes its name)."""
    an = (meta or {}).get("analysis") or {}
    out = set(cols)
    for key in ("dependencies", "near_dependencies"):
        for c in cols:
            out |= set((an.get(key) or {}).get(c) or [])
    return out


def collapsed_dimensions(meta: dict, item: dict, desc: dict, base: str, closed: set[str],
                         groups: list[str], defs: list[dict]) -> set[str]:
    """Non-period columns whose values the sum runs over."""
    from backend.app.services.structured.metadata import time_columns

    an = meta.get("analysis") or {}
    dims = {_base(c) for c in an.get("grain") or []} | {_base(g) for g in desc.get("grouping_columns") or [] if g}
    for m in defs:
        for key in ("identity_columns", "entity_columns", "dimension_columns", "subject_columns"):
            dims |= set(m.get(key) or [])
    kept = _determined(meta, closed | {_base(g) for g in groups})
    return dims - kept - set(time_columns(meta)) - {base}


def unproven_dimensions(meta: dict, section: str, item: dict, desc: dict, base: str, dims: set[str],
                        closed: set[str]) -> set[str]:
    """The ``dims`` nothing shows to list non-overlapping parts."""
    from backend.app.services.structured.metadata import describe_query, item_spec, items, selectable
    from backend.app.services.structured.table_facts import total_markers

    marked = set(total_markers(meta))
    left = set(dims) - marked
    mine = _conditions(desc)
    for sec, it in items(meta):
        if not left:
            break
        spec = item_spec(sec, it) or {}
        if sec == "lookups" or spec.get("join") or spec.get("from") or spec.get("limit") is not None \
                or spec.get("distinct") or spec.get("distinct_on") or not selectable(meta, it)[0]:
            continue
        if not any(isinstance(s, dict) and s.get("agg") == ("count" if base == "*" else "sum")
                   and (_base(s.get("column")) if s.get("column") else "*") == base
                   for s in spec.get("select") or []):
            continue
        d = describe_query(meta, sec, it)
        # its rows must include ours: each condition it has, ours has too
        # (how total rows are read is checked on its own)
        if any(c[0] not in marked and c not in mine for c in _conditions(d)):
            continue
        need = {_base(p["column"]) for p in d.get("parameters") or [] if p.get("column") and not p.get("optional")}
        if need - closed:
            continue
        left -= left - _determined(meta, {_base(g) for g in d.get("grouping_columns") or [] if g})
    return left


def sum_source(spec: dict, column: str) -> tuple[str | None, str | None]:
    """(base column, None) an output column holds additive values of ("*" for a
    row count), or (None, why not)."""
    for s in spec.get("select") or []:
        if isinstance(s, dict) and s.get("agg"):
            name = s.get("as") or f"{s['agg']}_{_base(s.get('column')) if s.get('column') else 'rows'}"
            if name != column:
                continue
            if s["agg"] == "sum":
                return _base(s.get("column")), None
            if s["agg"] == "count" and not s.get("column"):
                return "*", None
            return None, f"it is a {s['agg']}, and values of that kind do not add up"
        name = (s.get("as") if isinstance(s, dict) else None) or _base(s)
        if name == column:
            if isinstance(s, dict) and s.get("fn"):
                return None, "it is computed from a column"
            return _base(s), None
    return None, "it is not a column the stored query selects"


def sum_refusal(meta: dict, section: str, item: dict, params: dict, column: str,
                groups: list[str]) -> str | None:
    """Why the rows of this call may not be added up over ``column`` (within
    the ``groups``), or None when they may."""
    from backend.app.services.structured.metadata import describe_query, item_spec, time_columns
    from backend.app.services.structured.table_facts import total_markers
    from backend.app.services.structured.units import VARIES, base_column_unit

    spec = item_spec(section, item)
    if not spec:
        return "the stored query has no definition to check"
    if section == "lookups" or spec.get("join") or spec.get("from"):
        return "it joins tables (a joined row can repeat a value)"
    if spec.get("limit") is not None:
        return "it returns only the first rows of a ranking, not all of them"
    if spec.get("distinct"):
        return "it returns distinct rows (equal values are kept once)"
    base, why = sum_source(spec, column)
    if base is None:
        return why
    own = item.get("measure") if isinstance(item.get("measure"), dict) else None
    if spec.get("distinct_on") and not own:
        return "it keeps one row per group"
    desc = describe_query(meta, section, item)
    closed = _pinned(desc, params) | {_base(g) for g in groups}

    defs: list[dict] = []
    mixing: set[str] = set()
    times_open = [c for c in time_columns(meta) if c not in closed]
    if base != "*":
        if own and own.get("value_column") == base:
            defs = [own]
        else:
            defs = [it["measure"] for it in meta.get("measures") or []
                    if isinstance(it.get("measure"), dict) and it["measure"].get("value_column") == base
                    and (it.get("verification") or {}).get("status") != "failed"]
        if not defs:
            return f"no measure is defined on {base}, so nothing says its values can be added up"
        for m in defs:
            rule = m.get("aggregation_across_entities")
            if rule != "sum":
                return f"{base} is not added up across entities (rule: {rule or 'not stated'})"
            if "sum" not in (m.get("calculations") or []):
                return f"a sum is not among the valid calculations of the measure on {base}"
            if base in {*(m.get("identity_columns") or []), *(m.get("entity_columns") or [])}:
                return f"{base} identifies rows (its measure counts them), it is not an amount"
            rule = m.get("aggregation_across_time")
            if times_open and rule != "sum":
                return (f"{base} is not added up across time (rule: {rule or 'not stated'}); fix "
                        f"{', '.join(times_open)} to one value or group by it")
            mixing |= set(m.get("qualifier_columns") or [])
            if (m.get("item") or {}).get("column"):
                mixing.add(m["item"]["column"])
        unit = base_column_unit(meta, meta["table_name"], base, own)
        if unit.get("status") == VARIES:
            mixing.add(unit["unit_column"])
    open_mix = sorted(c for c in mixing if c not in closed)
    if open_mix:
        return (f"its rows can hold different quantities ({', '.join(open_mix)}); fix each to one value or "
                "group by it")

    an = meta.get("analysis") or {}
    if not own and an.get("grain_unique") is not True:
        return "the table's rows were not shown to be unique, so a value could be added twice"
    if not (own and (own.get("version_order") or own.get("version_column") or own.get("latest_by"))):
        names = [base] if base != "*" else []
        open_rep = sorted({f["column"] for b in names for f in (an.get("repeats") or {}).get(b) or []
                           if isinstance(f, dict) and f.get("column") and f["column"] not in closed})
        if open_rep:
            return (f"{base} was measured to repeat unchanged across {', '.join(open_rep)} (possibly a report or "
                    "version); fix it to one value or group by it")

    if not an.get("grain"):
        return "the columns that identify a row are not known, so a value could be added twice"
    dims = collapsed_dimensions(meta, item, desc, base, _pinned(desc, params), groups, defs)
    unproven = unproven_dimensions(meta, section, item, desc, base, dims, _pinned(desc, params))
    if unproven:
        return (f"nothing shows that the values of {', '.join(sorted(unproven))} are parts that do not overlap (it "
                "may list groups beside their members); fix it to one value, group by it, or use a stored sum")

    totals = total_markers(meta)
    given = {k: v for k, v in (params or {}).items() if v not in (None, "", [])}
    for col, marker in totals.items():
        uses = [(e.get("op"), given[e["name"]]) for e in desc.get("parameters") or []
                if e.get("column") and _base(e["column"]) == col and e.get("name") in given]
        uses += [(f.get("op"), f.get("value")) for f in desc.get("fixed_conditions") or []
                 if f.get("column") and _base(f["column"]) == col]
        for op, val in uses:
            vals = {str(v) for v in (val if isinstance(val, list) else [val])}
            if op in ("=", "in", None):
                if str(marker) in vals and len(vals) > 1:
                    return f"{col} = {marker!r} is the total of other rows; it must not be added to its parts"
            elif not (op in ("!=", "<>", "not_in") and str(marker) in vals):
                return f"its filter on {col} may read the total rows together with their parts"
    return None
