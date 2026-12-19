"""Find years, quarters, months and days in text. Used to enrich documents and to
read a question."""
from __future__ import annotations

import re
from datetime import date

_MONTHS_LONG = (
    "january february march april may june july august "
    "september october november december"
).split()
_MONTHS_SHORT = (
    "jan feb mar apr may jun jul aug sep oct nov dec"
).split()
_MONTH_TO_INT = {
    name: i + 1 for i, name in enumerate(_MONTHS_LONG)
}
_MONTH_TO_INT.update({name: i + 1 for i, name in enumerate(_MONTHS_SHORT)})

# Order matters: most specific first so a YYYY-MM-DD doesn't also fire
# as a YYYY-MM.
_RE_DAY_ISO = re.compile(r"\b(19[7-9]\d|20[0-3]\d)-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
_RE_DAY_NAMED = re.compile(
    r"\b(" + "|".join(_MONTHS_LONG + _MONTHS_SHORT) + r")\.?\s+"
    r"(\d{1,2})(?:st|nd|rd|th)?,?\s+"
    r"(19[7-9]\d|20[0-3]\d)\b",
    re.IGNORECASE,
)
_RE_MONTH_ISO = re.compile(r"\b(19[7-9]\d|20[0-3]\d)-(0[1-9]|1[0-2])\b")
_RE_MONTH_NAMED = re.compile(
    r"\b(" + "|".join(_MONTHS_LONG + _MONTHS_SHORT) + r")\.?\s+"
    r"(19[7-9]\d|20[0-3]\d)\b",
    re.IGNORECASE,
)
_RE_QUARTER = re.compile(
    r"\b(?:(Q[1-4])[\s-]?(?:FY)?(19[7-9]\d|20[0-3]\d)|"
    r"(19[7-9]\d|20[0-3]\d)[\s-]?(Q[1-4]))\b",
    re.IGNORECASE,
)
_RE_YEAR = re.compile(r"\b(19[7-9]\d|20[0-3]\d)\b")

# Fiscal-period forms that filings use and the patterns above miss. Measured
# on the LGES 1Q-2025 audit report: "1Q 2025", "1Q25" and "For the three-month
# periods ended March 31, 2025" name the reporting quarter, and none of them
# became a quarter (the last only became a day).
_YY = r"(19[7-9]\d|20[0-3]\d|\d{2})"
_RE_QUARTER_LEADING = re.compile(r"\b([1-4])Q[\s'\u2019-]?" + _YY + r"\b", re.IGNORECASE)
_RE_QUARTER_APOS = re.compile(r"\bQ([1-4])\s?['\u2019]" + _YY + r"\b", re.IGNORECASE)
_RE_FISCAL_YEAR = re.compile(r"\bFY[\s'\u2019-]?" + _YY + r"\b", re.IGNORECASE)
_RE_PERIOD_ENDED = re.compile(
    r"\b(?:three|3)[\s-]months?(?:[\s-]periods?)?\s+ended\s+"
    r"(" + "|".join(_MONTHS_LONG + _MONTHS_SHORT) + r")\.?\s+\d{1,2},?\s+"
    r"(19[7-9]\d|20[0-3]\d)\b"
    r"|\bquarters?\s+ended\s+"
    r"(" + "|".join(_MONTHS_LONG + _MONTHS_SHORT) + r")\.?\s+\d{1,2},?\s+"
    r"(19[7-9]\d|20[0-3]\d)\b",
    re.IGNORECASE,
)


def _full_year(token: str) -> int | None:
    """'2025' -> 2025, '25' -> 2025, '98' -> 1998; None outside 1970-2039."""
    y = int(token)
    if len(token) == 2:
        y += 2000 if y <= 39 else 1900
    return y if 1970 <= y <= 2039 else None


def extract_time_identifiers(text: str) -> set[str]:
    """Public alias: the canonical time_identifiers named in `text`.

    Retrieval parses a question's time terms with the SAME function that
    ingestion used on the chunk, so "Q3 2023" and "October 15, 2023" match
    the rows enrichment actually minted. The query path previously carried
    its own 4-digit-year regex and silently dropped everything finer.
    """
    return _extract_dates(text)


def _extract_dates(text: str) -> set[str]:
    """Return the set of canonical time_identifiers found in text."""
    found: set[str] = set()
    consumed_spans: list[tuple[int, int]] = []

    def _claim(span: tuple[int, int]) -> bool:
        for s, e in consumed_spans:
            if not (span[1] <= s or span[0] >= e):
                return False
        consumed_spans.append(span)
        return True

    # A period ending on a date names the quarter as well as the day. Not
    # claimed: the day regexes below still mint the end date itself.
    for m in _RE_PERIOD_ENDED.finditer(text):
        mo = _MONTH_TO_INT.get((m.group(1) or m.group(3) or "").lower())
        y = int(m.group(2) or m.group(4))
        if mo:
            found.add(f"Q{(mo - 1) // 3 + 1}_{y}")

    for rx in (_RE_QUARTER_LEADING, _RE_QUARTER_APOS):
        for m in rx.finditer(text):
            y = _full_year(m.group(2))
            if y is not None and _claim(m.span()):
                found.add(f"Q{int(m.group(1))}_{y}")

    for m in _RE_FISCAL_YEAR.finditer(text):
        y = _full_year(m.group(1))
        if y is not None and _claim(m.span()):
            found.add(f"YEAR_{y}")

    for m in _RE_DAY_ISO.finditer(text):
        if not _claim(m.span()):
            continue
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            date(y, mo, d)
            found.add(f"DAY_{y}_{mo:02d}_{d:02d}")
        except ValueError:
            pass

    for m in _RE_DAY_NAMED.finditer(text):
        if not _claim(m.span()):
            continue
        mo_name = m.group(1).lower()
        d = int(m.group(2))
        y = int(m.group(3))
        mo = _MONTH_TO_INT.get(mo_name)
        if not mo:
            continue
        try:
            date(y, mo, d)
            found.add(f"DAY_{y}_{mo:02d}_{d:02d}")
        except ValueError:
            pass

    for m in _RE_MONTH_ISO.finditer(text):
        if not _claim(m.span()):
            continue
        y, mo = int(m.group(1)), int(m.group(2))
        found.add(f"MONTH_{y}_{mo:02d}")

    for m in _RE_MONTH_NAMED.finditer(text):
        if not _claim(m.span()):
            continue
        mo_name = m.group(1).lower()
        y = int(m.group(2))
        mo = _MONTH_TO_INT.get(mo_name)
        if mo:
            found.add(f"MONTH_{y}_{mo:02d}")

    for m in _RE_QUARTER.finditer(text):
        if not _claim(m.span()):
            continue
        q_str = m.group(1) or m.group(4)
        y_str = m.group(2) or m.group(3)
        if not q_str or not y_str:
            continue
        q = int(q_str[1])
        y = int(y_str)
        found.add(f"Q{q}_{y}")

    for m in _RE_YEAR.finditer(text):
        if not _claim(m.span()):
            continue
        y = int(m.group(1))
        found.add(f"YEAR_{y}")

    return found
