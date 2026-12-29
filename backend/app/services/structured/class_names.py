"""Alternative names of classes, and the forms of a column name to look them up by.

A class's `skos:altLabel` annotations (e.g. a prebuilt ontology's statement
concepts: Revenue = "net sales", "turnover", ...) let a table column named
"Total net sales" or "Net income attributable to shareholders of the parent"
reach the right class without a model call. Free and deterministic.
"""
from __future__ import annotations

import re
from typing import Any

ALT_LABEL = "http://www.w3.org/2004/02/skos/core#altLabel"

_BRACKETED = re.compile(r"\((loss|losses|benefit|deficit|expense|income|net|gain)\)")
_NOISE = re.compile(r"\b(total|net of tax|for the (year|period)|consolidated|reported|amount|usd|in millions|"
                    r"in thousands)\b")
_ATTRIB = re.compile(r"\b(attributable|available) to (the )?(owners?|shareholders?|stockholders?|equity holders?|"
                     r"common stockholders?|common shareholders?|ordinary shareholders?|members)"
                     r"( of (the )?(parent|company|group))?\b")


def alt_labels(annotations: dict[str, Any] | None) -> list[str]:
    """The skos:altLabel values of a class's annotations (merged.json, or the
    database's extra_metadata->'annotations'), keyed by full URI."""
    values = (annotations or {}).get(ALT_LABEL) or []
    out = []
    for v in values if isinstance(values, list) else [values]:
        text = v.get("value") if isinstance(v, dict) else v
        if isinstance(text, str) and text.strip():
            out.append(text.strip())
    return out


def normalize(name: str) -> str:
    s = _BRACKETED.sub(" ", str(name).lower().replace("&", " and ").replace("_", " "))
    s = re.sub(r"[^a-z0-9()' ]+", " ", s)
    s = _NOISE.sub(" ", s)
    s = re.sub(r"[()']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def keys(name: str) -> list[str]:
    """The forms of a name to look up, most exact first: as written, without
    qualifiers such as "total" or "(loss)", and with "attributable to the
    shareholders of the parent" written one way."""
    n = normalize(name)
    out = [str(name).strip().lower(), n, _ATTRIB.sub("attributable to parent", n)]
    seen: list[str] = []
    for k in out:
        for form in (k, re.sub(r"[^a-z0-9]", "", k)):
            if form and form not in seen:
                seen.append(form)
    return seen


def index(entries: list[tuple[str, str, list[str]]]) -> dict[str, str]:
    """{lookup key: class IRI} over (iri, label, alternative names). Labels win
    over alternative names; an alternative name two classes share is left out."""
    out: dict[str, str] = {}
    for iri, label, _alts in entries:  # exact forms first: "Total Assets" never takes "Assets"' key
        for k in keys(label)[:2]:
            out.setdefault(k, iri)
    for iri, label, _alts in entries:
        for k in keys(label)[2:]:
            out.setdefault(k, iri)
    claimed: dict[str, set[str]] = {}
    for iri, _label, alts in entries:
        for alt in alts:
            for k in keys(alt):
                claimed.setdefault(k, set()).add(iri)
    for k, iris in claimed.items():
        if len(iris) == 1 and k not in out:
            out[k] = next(iter(iris))
    return out


def lookup(idx: dict[str, str], name: str | None) -> str | None:
    for k in keys(name or ""):
        if k in idx:
            return idx[k]
    return None
