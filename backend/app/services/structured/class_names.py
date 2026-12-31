"""Alternative names of classes, and the forms of a column name to look them up by.

A class's `skos:altLabel` annotations (e.g. Body weight = "mass of patient") let a
table column named "Total mass of patient" reach the right class without a model
call. What counts as a mere qualifier in one domain comes with that domain's
ontology (NameRules), not from here. Free and deterministic.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

ALT_LABEL = "http://www.w3.org/2004/02/skos/core#altLabel"

# How an ontology's own domain words its quantities (`NameRules`, as JSON), on any of its classes.
NAME_RULES = "https://veerla-ramrao.ai/ontology/graphrag#nameRules"

# Qualifiers of a quantity in any domain. A domain's own are data (NameRules).
_NOISE = re.compile(r"\b(total|for the (year|period)|reported|amount|in millions|in thousands)\b")


def _phrases(phrases: list[str]) -> re.Pattern[str] | None:
    longest = sorted((re.escape(p.strip().lower()) for p in phrases if p.strip()), key=lambda p: (-len(p), p))
    return re.compile(rf"(?<![a-z0-9])(?:{'|'.join(longest)})(?![a-z0-9])") if longest else None


class NameRules:
    """What an ontology says about names in its domain: `leave_out`, phrases that do
    not change which class a name means, and `one_wording`, [{write, for}] in order:
    different wordings of one thing, written one way. Plain phrases, no patterns."""

    def __init__(self, leave_out: list[str] = (), one_wording: list[dict[str, Any]] = ()) -> None:  # type: ignore[assignment]
        self.leave_out = _phrases(list(leave_out))
        self.one_wording = [(rx, str(w["write"])) for w in one_wording if (rx := _phrases(list(w["for"])))]

    @classmethod
    def of(cls, annotations: Iterable[dict[str, Any] | None]) -> NameRules:
        """The rules the classes of an ontology carry; one that cannot be read is left out."""
        leave_out: list[str] = []
        one_wording: list[dict[str, Any]] = []
        for text in sorted({t for a in annotations for t in _texts(a, NAME_RULES)}):
            try:
                rules = json.loads(text)
                out = [str(p) for p in rules.get("leave_out") or []]
                same = [{"write": str(w["write"]), "for": [str(p) for p in w["for"]]} for w in rules.get("one_wording") or []]
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            leave_out += out
            one_wording += same
        return cls(leave_out, one_wording)


NO_RULES = NameRules()


def _texts(annotations: dict[str, Any] | None, key: str) -> list[str]:
    values = (annotations or {}).get(key) or []
    out = []
    for v in values if isinstance(values, list) else [values]:
        text = v.get("value") if isinstance(v, dict) else v
        if isinstance(text, str) and text.strip():
            out.append(text.strip())
    return out


def alt_labels(annotations: dict[str, Any] | None) -> list[str]:
    """The skos:altLabel values of a class's annotations (merged.json, or the
    database's extra_metadata->'annotations'), keyed by full URI."""
    return _texts(annotations, ALT_LABEL)


def normalize(name: str, rules: NameRules = NO_RULES) -> str:
    s = re.sub(r"[^a-z0-9()' ]+", " ", str(name).lower().replace("&", " and "))
    if rules.leave_out:
        s = rules.leave_out.sub(" ", s)
    s = _NOISE.sub(" ", s)
    s = re.sub(r"[()']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def keys(name: str, rules: NameRules = NO_RULES) -> list[str]:
    """The forms of a name to look up, most exact first: as written, without
    qualifiers such as "total", and in the one wording the ontology's rules give."""
    n = same = normalize(name, rules)
    for phrases, write in rules.one_wording:
        same = phrases.sub(write, same)
    out = [str(name).strip().lower(), n, same]
    seen: list[str] = []
    for k in out:
        for form in (k, re.sub(r"[^a-z0-9]", "", k)):
            if form and form not in seen:
                seen.append(form)
    return seen


EXACT, OTHER, MODEL, PERSON = "exact name", "other name", "model", "person"
UNRECORDED = "not recorded"  # metadata written before the method was kept


def match_index(entries: list[tuple[str, str, list[str]]],
                primary: dict[str, str] | None = None,
                rules: NameRules = NO_RULES) -> dict[str, tuple[str, str, str]]:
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
            for k in keys(label, rules)[forms]:
                out.setdefault(k, (main.get(iri, iri), EXACT, label))
    claimed: dict[str, dict[str, str]] = {}
    for iri, _label, alts in entries:
        for alt in alts:
            for k in keys(alt, rules):
                claimed.setdefault(k, {}).setdefault(main.get(iri, iri), alt)
    for k, by_class in claimed.items():
        if len(by_class) == 1 and k not in out:
            iri, alt = next(iter(by_class.items()))
            out[k] = (iri, OTHER, alt)
    return out


def index(entries: list[tuple[str, str, list[str]]], primary: dict[str, str] | None = None,
          rules: NameRules = NO_RULES) -> dict[str, str]:
    """{lookup key: class IRI}: `match_index` without how each name matched."""
    return {k: v[0] for k, v in match_index(entries, primary, rules).items()}


def lookup(idx: dict[str, Any], name: str | None, rules: NameRules = NO_RULES) -> Any:
    """The entry of `index` (an IRI) or `match_index` (IRI, method, name) a name reaches."""
    for k in keys(name or "", rules):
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

    def __init__(self, entries: list[tuple[str, str, list[str]]], primary: dict[str, str] | None = None,
                 rules: NameRules = NO_RULES) -> None:
        self.rules = rules
        self.labels = {iri: label for iri, label, _alts in entries}
        self.primary = {a: b for a, b in (primary or {}).items() if b in self.labels}
        self.by_name = match_index(entries, self.primary, rules)

    def main(self, iri: str | None) -> str | None:
        """The main class of `iri`'s group; None for a class the ontology lacks."""
        return self.primary.get(iri, iri) if iri in self.labels else None

    def match(self, *names: str | None) -> tuple[str, str, str, str] | None:
        """(IRI, method, class name, the text that matched) of the first name found."""
        for n in names:
            if hit := lookup(self.by_name, n.strip(), self.rules) if n else None:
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
