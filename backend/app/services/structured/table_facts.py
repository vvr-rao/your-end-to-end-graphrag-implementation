"""Facts about a loaded table that both the build and CHAT read: its periods,
total rows, keys and names. No build module is imported here."""
from __future__ import annotations

import re
from datetime import date
from typing import Any

from sqlalchemy import text as sql_text
from sqlalchemy.ext.asyncio import AsyncSession

PLACE_WORDS = {
    # word in a column's entity kind / class / name -> level (1 city .. 3 country)
    "city": 1, "town": 1, "municipality": 1, "locality": 1,
    "region": 2, "state": 2, "province": 2, "subdivision": 2, "county": 2,
    "administrativearea": 2,
    "country": 3, "nation": 3, "jurisdiction": 3,
}
_YEAR = r"(1[6-9]\d\d|20\d\d|21\d\d)"
_PATTERNS = [
    (re.compile(rf"^{_YEAR}$"), "year"),
    (re.compile(rf"^{_YEAR}\s*[-/ ]?\s*[Qq]([1-4])$"), "quarter"),
    (re.compile(rf"^[Qq]([1-4])\s*[-/ ]?\s*{_YEAR}$"), "quarter_rev"),
    (re.compile(rf"^{_YEAR}\s*[-/ ]?\s*M?(0?[1-9]|1[0-2])$"), "month"),
    (re.compile(rf"^{_YEAR}-(0[1-9]|1[0-2])-(\d\d)(?:[T ].*)?$"), "day"),
    (re.compile(rf"^{_YEAR}(0[1-9]|1[0-2])(\d\d)$"), "day"),
]


def period_of(value: Any) -> tuple[int, int | None, int | None] | None:
    """(year, quarter, month) of a period value, or None. Accepts dates,
    years (int or text) and common period spellings: 2024, 2024Q3, Q3 2024,
    2024M07, 2024-07, 2024-07-15."""
    if value is None:
        return None
    if isinstance(value, date):
        return value.year, (value.month - 1) // 3 + 1, value.month
    if isinstance(value, int | float) and not isinstance(value, bool):
        y = int(value)
        return (y, None, None) if 1600 <= y <= 2199 and y == value else None
    s = str(value).strip()
    for rx, kind in _PATTERNS:
        m = rx.match(s)
        if not m:
            continue
        if kind == "year":
            return int(m.group(1)), None, None
        if kind == "quarter":
            return int(m.group(1)), int(m.group(2)), None
        if kind == "quarter_rev":
            return int(m.group(2)), int(m.group(1)), None
        y, mo = int(m.group(1)), int(m.group(2))
        return y, (mo - 1) // 3 + 1, mo
    return None


def period_columns(meta: dict) -> list[str]:
    """Columns holding the period a VALUE covers: the measures' period
    columns, else time columns in the measured grain; never a column a
    measure definition confirmed as the version of a value. Empty before the
    table is analysed."""
    analysis = meta.get("analysis") or {}
    report = set(version_columns(meta, analysis))
    cols = []
    for it in meta.get("measures") or []:
        for c in (it.get("measure") or {}).get("period_columns") or []:
            if c not in cols and c not in report:
                cols.append(c)
    if not cols:
        timeish = {c["name"] for c in meta.get("columns") or [] if c.get("role") == "time"
                   or c.get("type") in {"date", "timestamp"}}
        cols = [c for c in analysis.get("grain") or [] if c in timeish and c not in report]
    return cols


def _words(s: str) -> list[str]:
    return [w for w in re.split(r"[^a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", s or "").lower()) if w]


def place_level(column: dict) -> int | None:
    """1 city / 2 region / 3 country, from the column's entity kind, class
    label or name; None for a column that does not hold places."""
    if column.get("type", "text") != "text" or column.get("role") in {"measure", "text"}:
        return None
    for source in (column.get("entity_kind"), column.get("class_label"), column.get("name")):
        joined = "".join(_words(source or ""))
        for w in [*_words(source or ""), joined]:
            if w in PLACE_WORDS:
                return PLACE_WORDS[w]
    return None


def total_groups(meta: dict | None) -> dict[str, list[str]]:
    """{column: the columns its total rows are grouped by} (from the analysis):
    a row's group HAS a total when a total row shares its values on them."""
    out: dict[str, list[str]] = {}
    for t in ((meta or {}).get("analysis") or {}).get("total_rows") or []:
        if isinstance(t, dict) and t.get("column") and t.get("groups_by"):
            out.setdefault(str(t["column"]), [str(g) for g in t["groups_by"]])
    return out


def total_markers(meta: dict | None) -> dict[str, str]:
    """{column: total value} from a table's analysis (empty when none)."""
    out: dict[str, str] = {}
    for t in ((meta or {}).get("analysis") or {}).get("total_rows") or []:
        if isinstance(t, dict) and t.get("column") and t.get("value") is not None:
            out.setdefault(str(t["column"]), str(t["value"]))
    return out


def version_columns(meta: dict, analysis: dict | None = None) -> list[str]:
    """Columns CONFIRMED to identify only the report/version of a value: the
    ``version_column`` a measure definition names (with a reason), plus the
    columns the analysis saw repeat together with it. Repeated values alone
    are evidence, never a confirmation (:func:`report_columns` lists those)."""
    an = analysis if analysis is not None else (meta.get("analysis") or {})
    out: list[str] = []
    for it in meta.get("measures") or []:
        m = it.get("measure") or {}
        v = m.get("version_column") or m.get("latest_by")
        if not v:
            continue
        moved = [v]
        for found in (an.get("repeats") or {}).values():
            for f in found:
                if f.get("column") == v:
                    moved += list(f.get("with") or [])
        for c in moved:
            if c not in out:
                out.append(c)
    return out


def summary_for_prompt(analysis: dict) -> dict:
    """The parts of the analysis the LLM and the selection model need."""
    out = {"grain": analysis.get("grain"), "grain_unique": analysis.get("grain_unique")}
    if analysis.get("row_keys"):
        out["row_keys"] = analysis["row_keys"]
    if analysis.get("repeats"):
        out["values_repeated_across"] = {
            m: [{"columns": [f["column"], *f.get("with", [])],
                 "share_of_groups_repeated": f.get("share_of_groups_repeated"),
                 "share_identical": f.get("share_identical")} for f in found]
            for m, found in analysis["repeats"].items()}
    if analysis.get("dependencies"):
        out["determines"] = analysis["dependencies"]
    if analysis.get("near_dependencies"):
        out["mostly_determines"] = analysis["near_dependencies"]
    if analysis.get("item_columns"):
        out["item_columns"] = analysis["item_columns"]
    if analysis.get("total_rows"):
        out["total_rows"] = [
            {"column": t["column"], "value": t["value"],
             "meaning": (f"rows with {t['column']} = {t['value']!r} hold the total of the other rows "
                         f"with the same {', '.join(t.get('groups_by') or [])}")}
            for t in analysis["total_rows"]]
    return out


def observation_key(m: dict) -> list[str]:
    """Columns that identify one observation of the measure: every identity
    column, the item column when the measure covers several item values, the
    period columns and the qualifiers. Deduplication uses exactly this key."""
    ident = m.get("identity_columns") or (m.get("entity_columns") or [])[:1]
    item = m.get("item") or {}
    item_col = [item["column"]] if item.get("column") and len(item.get("values") or []) > 1 else []
    return list(dict.fromkeys([*ident, *(m.get("param_columns") or []), *item_col,
                               *m.get("period_columns", []), *m.get("qualifier_columns", [])]))


PG_TYPES = {"boolean": "boolean", "integer": "bigint", "numeric": "numeric",
            "date": "date", "timestamp": "timestamptz", "text": "text"}

SCHEMA = "graphrag"


def q(ident: str) -> str:
    """Quote an identifier we generated (lower snake); refuse anything else."""
    if not ident or not all(ch.isalnum() or ch == "_" for ch in ident) or ident != ident.lower():
        raise ValueError(f"unsafe identifier {ident!r}")
    return f'"{ident}"'


async def registered_tables(session: AsyncSession, *, status: str | None = "ACTIVE") -> dict[str, dict]:
    """table_name -> {id, file_sha, rel_path, meta, status} for TableMetadata nodes."""
    where = "AND status = :st" if status else ""
    rows = await session.execute(sql_text(f"""
        SELECT id, status, extra_metadata FROM {SCHEMA}.intelligence_artifacts
         WHERE artifact_type = 'TableMetadata' {where}
         ORDER BY created_at
    """), {"st": status} if status else {})
    out: dict[str, dict] = {}
    for aid, st, meta in rows.all():
        meta = meta or {}
        out[meta.get("table_name", "")] = {
            "id": aid, "status": st, "meta": meta,
            "file_sha": (meta.get("source") or {}).get("file_sha"),
            "rel_path": (meta.get("source") or {}).get("rel_path"),
        }
    return out


ROLES = ("measures", "counts", "groups_by", "filters_by", "identifies", "qualifies")
_LEGACY_ROLES = {"qualifiers": "qualifies"}


def concept_class_refs(meta: dict) -> list[dict]:
    """Class links of the reconciled concepts: (kind, name, class_iri)."""
    kind_of = {"measures": "tableMetric", "counts": "tableMetric", "filters_by": "tableFilter",
               "groups_by": "tableColumn", "identifies": "tableColumn", "qualifies": "tableColumn"}
    out = []
    for key, e in (meta.get("concept_map") or {}).items():
        if e.get("iri"):
            have = [_LEGACY_ROLES.get(r, r) for r in e.get("roles") or []]
            role = next((r for r in ROLES if r in have), "groups_by")
            out.append({"kind": kind_of[role], "name": key, "class_iri": e["iri"],
                        "class_label": e.get("class_label"),
                        **({"class_link": e["class_link"]} if e.get("class_link") else {})})
    return out
