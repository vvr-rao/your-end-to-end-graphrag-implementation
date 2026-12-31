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


EXACT, OTHER, MODEL, PERSON = "exact name", "other name", "model", "person"
UNRECORDED = "not recorded"  # metadata written before the method was kept


def match_index(entries: list[tuple[str, str, list[str]]],
                primary: dict[str, str] | None = None) -> dict[str, tuple[str, str, str]]:
    """{lookup key: (class IRI, "exact name" | "other name", the name it is)} over
    (iri, label, alternative names). Labels win over alternative names; an
    alternative name two classes share is left out. `primary`: {class: the main
    class of its equivalence group}; a name of any member reaches the main class,
    and a name two members of one group share is not ambiguous."""
    main = primary or {}
    out: dict[str, tuple[str, str, str]] = {}
    # A main class's own label first, then the labels of the classes equivalent to it.
    labelled = sorted(entries, key=lambda e: main.get(e[0], e[0]) != e[0])
    for forms in (slice(0, 2), slice(2, None)):  # exact forms first: a longer name never takes a shorter one's key
        for iri, label, _alts in labelled:
            for k in keys(label)[forms]:
                out.setdefault(k, (main.get(iri, iri), EXACT, label))
    claimed: dict[str, dict[str, str]] = {}
    for iri, _label, alts in entries:
        for alt in alts:
            for k in keys(alt):
                claimed.setdefault(k, {}).setdefault(main.get(iri, iri), alt)
    for k, by_class in claimed.items():
        if len(by_class) == 1 and k not in out:
            iri, alt = next(iter(by_class.items()))
            out[k] = (iri, OTHER, alt)
    return out


def index(entries: list[tuple[str, str, list[str]]], primary: dict[str, str] | None = None) -> dict[str, str]:
    """{lookup key: class IRI}: `match_index` without how each name matched."""
    return {k: v[0] for k, v in match_index(entries, primary).items()}


def lookup(idx: dict[str, Any], name: str | None) -> Any:
    """The entry of `index` (an IRI) or `match_index` (IRI, method, name) a name reaches."""
    for k in keys(name or ""):
        if k in idx:
            return idx[k]
    return None


def link(method: str, name: str | None, *, text: str | None = None,
         other: dict[str, Any] | None = None) -> dict[str, Any]:
    """How a class was chosen, kept in the table's metadata as `class_link`:
    the method, the class name that matched (or the model's own words), the text of
    the table it was matched to, and the different class another method gave."""
    return {"method": method, "name": name, **({"text": text} if text else {}),
            **({"alternative": other} if other else {})}


class ClassNames:
    """The classes of an ontology by name, and the main class of every equivalence
    group. `choose` is the one rule for a column's class: a person's choice, then
    the table's own name matched to a class name (curated), then the model's."""

    def __init__(self, entries: list[tuple[str, str, list[str]]], primary: dict[str, str] | None = None) -> None:
        self.labels = {iri: label for iri, label, _alts in entries}
        self.primary = {a: b for a, b in (primary or {}).items() if b in self.labels}
        self.by_name = match_index(entries, self.primary)

    def main(self, iri: str | None) -> str | None:
        """The main class of `iri`'s group; None for a class the ontology lacks."""
        return self.primary.get(iri, iri) if iri in self.labels else None

    def match(self, *names: str | None) -> tuple[str, str, str, str] | None:
        """(IRI, method, class name, the text that matched) of the first name found."""
        for n in names:
            if hit := lookup(self.by_name, n.strip()) if n else None:
                return (*hit, n)
        return None

    def choose(self, owner: dict[str, Any], *names: str | None) -> None:
        """Set `owner`'s class_iri, class_label and class_link in place."""
        was = owner.get("class_link") or {}
        if was.get("method") == PERSON:
            return
        current = self.main(owner.get("class_iri"))
        hit = self.match(*names)
        if hit:
            iri, method, name, text = hit
            other = was.get("alternative") if was.get("method") in (EXACT, OTHER) else None
            if current and current != iri:
                other = {"iri": current, "label": self.labels[current], "method": was.get("method") or UNRECORDED}
            if other and other.get("iri") == iri:
                other = None
            owner["class_link"] = link(method, name, text=text, other=other)
            owner["class_iri"], owner["class_label"] = iri, self.labels[iri]
        elif current:
            if current != owner["class_iri"] or not owner.get("class_label"):
                owner["class_label"] = self.labels[current]
            owner["class_iri"] = current
            if was.get("method") in (None, EXACT, OTHER):  # a name that no longer matches, or none recorded
                owner["class_link"] = link(UNRECORDED, owner.get("class_label"))
