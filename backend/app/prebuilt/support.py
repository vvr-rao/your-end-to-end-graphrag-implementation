"""Which classes of an expand-only run are generic enough for a prebuilt ontology.

Created classes whose labels differ only in spelling (US / UK, plural, possessive,
spacing: spelling.py) are one class: the US spelling is its label, the others are
its alternative names, and its companies are counted together, over every proposal
dedup merged into them. It is kept when the filings of at least
`build.min_companies` companies proposed it AND it is a finance or business
concept: it sits under a finance, reporting or business-entity parent
(`build.finance_parents`), filings report it as a US GAAP or IFRS concept
(ReportedConcepts), or its own name holds a finance word (`build.finance_names`).
Of those, the ones with wide support stay: `build.wide_support` companies or more,
or `min_companies` companies of one financial sector (`financial_sectors` in
corpus.yaml), so a concept only banks or only insurers report is not lost.
A class that repeats the core statement set or a class of the base is not kept a
second time. Labels that are not English, or that name a specific person, are
dropped (companies: the name check, copycheck.py). Nothing here calls a model.
"""
from __future__ import annotations

import fnmatch
import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from backend.app.prebuilt.catalog import Prebuilt
from backend.app.prebuilt.spelling import is_singular, spelling_key, spelling_words, us_label
from backend.app.prebuilt.statements import statement_iris
from backend.app.services.ontology_build_store import fold_key
from backend.app.services.source_class_relations import OWL_THING, VRR_PREFIX, superclass_iris

_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
_NON_LATIN = re.compile(r"[^\x00-\x7F\u00C0-\u024F\u2010-\u2019]")


@dataclass
class Source:
    company: str
    source: str  # EDGAR, HKEX, company site
    filing: str = ""
    year: Any = None
    standard: str = ""


@dataclass
class Verdict:
    iri: str
    label: str
    parent: str | None
    companies: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)  # EDGAR / HKEX / company site
    kept: bool = False
    reason: str = ""
    alternative_names: list[str] = field(default_factory=list)
    sectors: list[str] = field(default_factory=list)
    merged_into: str | None = None  # the class this one is another spelling, or a synonym, of


def source_of(name: str, corpus: dict[str, Any]) -> Source | None:
    """The company a corpus file belongs to; None when the file is excluded."""
    base = PurePosixPath(name.replace("\\", "/")).name
    if base in (corpus.get("exclude") or []):
        return None
    for f in corpus.get("files") or []:
        if f["file"] == base or fnmatch.fnmatch(base, f["file"]):
            return Source(f["company"], f["source"], f.get("filing", ""), f.get("year"), f.get("standard", ""))
    parts = PurePosixPath(name.replace("\\", "/")).parts
    for f in corpus.get("folders") or []:
        if f["folder"] in parts:
            return Source(f["company"], f["source"], f.get("filing", ""), f.get("year"), f.get("standard", ""))
    return Source(base, "unknown")  # not listed: its own company


def _renames(folder: Path) -> dict[str, str]:
    path = folder / "proposal_renames.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _final(label: str, renames: dict[str, str]) -> str:
    seen: set[str] = set()
    while (k := fold_key(label)) in renames and k not in seen:
        seen.add(k)
        label = renames[k]
    return label


def proposers(folder: Path, corpus: dict[str, Any]) -> dict[str, set[str]]:
    """{spelling_key(final label): companies} from the run's class proposals."""
    renames = _renames(folder)
    out: dict[str, set[str]] = defaultdict(set)
    audit = folder / "llm_audit.jsonl"
    with audit.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("task") != "class_proposal":
                continue
            src = source_of(str(rec.get("source") or ""), corpus)
            if src is None:
                continue
            payload = rec.get("payload") or {}
            for x in payload.get("MATCH NOT FOUND") or []:
                if isinstance(x, dict) and x.get("LABEL"):
                    out[spelling_key(_final(str(x["LABEL"]), renames))].add(src.company)
    return out


def _label(c: dict[str, Any]) -> str:
    return (c.get("labels") or [c.get("name") or ""])[0]


def _parents(c: dict[str, Any]) -> list[str]:
    """The addresses of a class's parents. merged.json stores each parent as a
    record ({"kind": "entity", "iri": ...}), not as a plain address."""
    return [i for i in superclass_iris(c) if i != OWL_THING]


def _parent(c: dict[str, Any]) -> str | None:
    return next(iter(_parents(c)), None)


class FinanceParents:
    """Whether a class sits under a finance, reporting or business-entity parent, by the manifest's
    `build.finance_parents`: `roots` (classes), `areas` (YEGI concept areas),
    `namespaces` (of the base's classes), `words` (in a parent's label), without the
    branches in `except` (FIBO's own Product, which a battery is)."""

    def __init__(self, spec: dict[str, Any], by_iri: dict[str, dict[str, Any]], created: set[str]) -> None:
        self.by_iri, self.created = by_iri, created
        self.roots, self.areas = set(spec.get("roots") or []), set(spec.get("areas") or [])
        self.namespaces = tuple(spec.get("namespaces") or [])
        self.excluded, self.words = set(spec.get("except") or []), {w.lower() for w in spec.get("words") or []}

    def _why(self, iri: str) -> bool:
        c = self.by_iri.get(iri) or {}
        if iri in self.roots or iri.rsplit("#", 1)[-1] in self.areas or self.words & {w.lower() for w in _WORD.findall(_label(c))}:
            return True
        # An expansion writes a new class into its parent's namespace: only the base's own count.
        if iri not in self.created and self.namespaces and iri.startswith(self.namespaces):
            return True
        values = [str(v) for key, vals in (c.get("annotations") or {}).items() if key.endswith("#inConceptArea")
                  for v in (vals if isinstance(vals, list) else [vals])]
        return any(a in v for a in self.areas for v in values)

    def of(self, iri: str) -> str | None:
        """The label of the nearest such parent, else None."""
        seen, level = {iri}, _parents(self.by_iri.get(iri) or {})
        found = None
        while level:
            above: list[str] = []
            for p in level:
                if p in self.excluded:
                    return None
                if p in seen:
                    continue
                seen.add(p)
                if found is None and self._why(p):
                    found = _label(self.by_iri.get(p) or {}) or p
                above += _parents(self.by_iri.get(p) or {})
            level = above
        return found


class ReportedConcepts:
    """Whether a label names something companies report under US GAAP or IFRS: the
    tag names of the SEC company facts (check_sources.definitions, taxonomies in
    `build.finance_taxonomies`). A label of two words or more matches when a tag
    has those words in a row ('related party'); a single word only when it is the
    whole tag, because words such as 'power' occur inside many. The tags are read
    to decide yes or no: neither a verdict nor a file keeps one."""

    def __init__(self, tags: Iterable[str] = ()) -> None:
        self._runs = {" ".join(["", *spelling_words(t), ""]) for t in tags}
        self._all = "|".join(sorted(self._runs))

    def __contains__(self, label: str) -> bool:
        words = spelling_words(label)
        run = " ".join(["", *words, ""])
        return bool(words) and (run in self._all if len(words) > 1 else run in self._runs)


def finance_word(label: str, names: Iterable[str]) -> str | None:
    """The first of `names` (words or phrases) that `label` holds as whole words:
    'lease' is in LeaseAgreement, not in Release; spelling and plurals do not matter."""
    run = " ".join(["", *spelling_words(label), ""])
    return next((n for n in names if " ".join(["", *spelling_words(n), ""]) in run), None)


def judge(folder: Path, p: Prebuilt, names: set[str] | None = None, reviewed: Path | None = None,
          reported: ReportedConcepts | None = None) -> list[Verdict]:
    """A verdict for every class the expansion created (stats.json created_classes).
    `reviewed`: the ontology folder after the expanded-ontology review, when the
    user changed it there (classes removed in the review are dropped)."""
    corpus = p.corpus()
    build = p.manifest.get("build") or {}
    need = int(build.get("min_companies", 2))
    wide = int(build.get("wide_support") or 0)
    financial = list(corpus.get("financial_sectors") or [])
    classes = json.loads(((reviewed or folder) / "merged.json").read_text(encoding="utf-8"))["classes_dict"]
    by_iri = {c.get("iri", k): c for k, c in classes.items()}
    created = json.loads((folder / "stats.json").read_text(encoding="utf-8")).get("created_classes") or []
    new = set(created)
    iris = statement_iris(p)
    statement_keys = {spelling_key(n): (c["label"], iris[c["id"]]) for c in p.statements().get("concepts") or []
                      for n in [c["label"], *(c.get("alternative_names") or [])]}
    base_keys: dict[str, tuple[str, str]] = {}
    for iri in sorted(by_iri, key=lambda i: (not i.startswith(VRR_PREFIX), i)):  # YEGI's own first
        if iri not in new and iri != OWL_THING:
            base_keys.setdefault(spelling_key(_label(by_iri[iri])), (_label(by_iri[iri]), iri))
    support = proposers(folder, corpus)
    listed = [*(corpus.get("files") or []), *(corpus.get("folders") or [])]
    source_kind = {f["company"]: f["source"] for f in listed}
    sector_of = {f["company"]: f["sector"] for f in listed if f.get("sector")}
    folded_names = {spelling_key(n) for n in names or set()}
    finance = FinanceParents(build.get("finance_parents") or {}, by_iri, new)
    out: list[Verdict] = []
    groups: dict[str, list[Verdict]] = defaultdict(list)
    for iri in created:
        c = by_iri.get(iri)
        if c is None:
            out.append(Verdict(iri, iri.rsplit("#", 1)[-1].rsplit("/", 1)[-1], None, reason="removed in the review"))
            continue
        v = Verdict(iri, _label(c), _parent(c))
        out.append(v)
        if _NON_LATIN.search(v.label):
            v.reason = "not English"
        else:
            groups[spelling_key(v.label)].append(v)
    for key, members in groups.items():
        # The class the group keeps: one already in US spelling, then a singular one.
        members.sort(key=lambda v: (us_label(v.label) != v.label, not is_singular(v.label), v.label))
        v = members[0]
        spellings = [m.label for m in members]
        v.label = us_label(v.label)
        v.alternative_names = [x for x in dict.fromkeys(spellings) if x != v.label]
        v.companies = sorted(support.get(key, set()))
        v.sources = sorted({source_kind.get(x, "unknown") for x in v.companies})
        v.sectors = sorted({sector_of[x] for x in v.companies if x in sector_of})
        for other in members[1:]:
            other.companies, other.merged_into = v.companies, v.iri
            other.reason = f"another spelling of '{v.label}'"
        if key in folded_names:
            v.reason = "names a specific person"
        elif key in statement_keys:  # its name becomes that concept's (it already is one)
            v.reason = f"already in the core statement set as '{statement_keys[key][0]}'"
            v.merged_into = statement_keys[key][1]
        elif key in base_keys:
            v.reason = f"already in the base as '{base_keys[key][0]}'"
            v.merged_into = base_keys[key][1]
        elif len(v.companies) < need:
            v.reason = (f"proposed from {len(v.companies)} company's filings (needs {need})" if v.companies
                        else "no proposal found for it in the filings")
        else:
            under = next(filter(None, (finance.of(m.iri) for m in members)), None)
            n = f"proposed from {len(v.companies)} companies' filings"
            if under:
                v.kept, v.reason = True, f"{n}, under the finance or business parent '{under}'"
            elif reported and any(x in reported for x in [v.label, *v.alternative_names]):
                v.kept, v.reason = True, f"{n}, reported in filings as a US GAAP or IFRS concept"
            elif word := next(filter(None, (finance_word(x, build.get("finance_names") or [])
                                            for x in [v.label, *v.alternative_names])), None):
                v.kept, v.reason = True, f"{n}, its own name says finance: '{word}'"
            else:
                v.reason = (f"not a finance or business concept: {len(v.companies)} companies proposed it, but neither its "
                            "parent, its name nor the US GAAP and IFRS concepts say so")
    for v in out:
        if v.kept and wide:
            _wide_enough(v, wide, need, financial, sector_of)
    reparent(out, by_iri)
    _corrected_parents(out, (build.get("corrections") or {}).get("parents") or {}, set(by_iri) - new)
    return out


def _wide_enough(v: Verdict, wide: int, need: int, financial: list[str], sector_of: dict[str, str]) -> None:
    """Keep a class with `wide` companies, or `need` companies of the same
    financial sector; drop it otherwise. The reason says which."""
    if len(v.companies) >= wide:
        v.reason += f"; wide support ({wide} companies or more)"
        return
    of = [s for s in financial if sum(sector_of.get(c) == s for c in v.companies) >= need]
    if of:
        v.reason += f"; {need} or more companies of a financial sector ({', '.join(of)})"
        return
    v.kept, v.reason = False, (f"a finance or business concept, but too few companies: {len(v.companies)} (needs {wide}, "
                               f"or {need} of one financial sector)")


def _corrected_parents(verdicts: list[Verdict], parents: dict[str, list[str]], base: set[str]) -> None:
    """The parents a person set in the review (`corrections.parents` in the
    manifest: a class of the base -> the labels that belong under it). They do not
    decide whether a class is kept."""
    of = {label: iri for iri, labels in parents.items() for label in labels}
    for v in verdicts:
        if v.kept and v.label in of:
            v.parent = of.pop(v.label)
            if v.parent not in base:
                raise ValueError(f"corrections.parents: {v.parent} (for {v.label}) is not a class of the base")
    if of:
        print(f"[prebuilt] corrections.parents: not among the kept classes: {', '.join(sorted(of))}")


def reparent(verdicts: list[Verdict], by_iri: dict[str, dict[str, Any]]) -> None:
    """A kept class under a dropped one moves up to the nearest class that stays;
    under one merged into another class, it moves to that class."""
    by_verdict = {v.iri: v for v in verdicts}
    for v in verdicts:
        seen = {v.iri}
        while v.kept and v.parent and (v.parent in seen or (up := by_verdict.get(v.parent)) and not up.kept):
            here = v.parent
            up = by_verdict.get(here)
            target = up.merged_into if up else None
            if here not in seen and target and target not in seen:
                v.parent = target
            else:
                above = [x for x in _parents(by_iri.get(here) or {}) if x not in seen and x != here]
                v.parent = above[0] if above else None
            seen.add(here)
    for v in verdicts:  # a merge can turn a parent into its own descendant: leave that class at the top
        chain, up = {v.iri}, v
        while v.kept and up and up.parent:
            if up.parent in chain:
                v.parent = None
                break
            chain.add(up.parent)
            up = by_verdict.get(up.parent)


def summary(verdicts: list[Verdict]) -> dict[str, Any]:
    reasons: dict[str, int] = defaultdict(int)
    for v in verdicts:
        key = re.sub(r"\(.*\)| '.*'|\d+", "#", v.reason) if not v.kept else "kept: " + re.sub(r" '.*'|\d+", "#", v.reason)
        reasons[key] += 1
    return {"created": len(verdicts), "kept": sum(v.kept for v in verdicts),
            "dropped": sum(not v.kept for v in verdicts), "reasons": dict(sorted(reasons.items()))}
