"""Which classes of an expand-only run are generic enough for a prebuilt ontology.

A class the expansion created is kept only when the filings of at least
`build.min_companies` different companies proposed it (counted over every
spelling that dedup merged into it). The core statement set is always in the
ontology (it is part of the base); a created class that repeats one of its
concepts or alternative names is not kept a second time.
Labels that are not English, or that name a specific company, person or place
(see copycheck.names), are dropped. Nothing here calls a model.
"""
from __future__ import annotations

import fnmatch
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from backend.app.prebuilt.catalog import Prebuilt
from backend.app.services.ontology_build_store import fold_key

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
    return fold_key(label)


def proposers(folder: Path, corpus: dict[str, Any]) -> dict[str, set[str]]:
    """{fold_key(final label): companies} from the run's class proposals."""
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
                    out[_final(str(x["LABEL"]), renames)].add(src.company)
    return out


def _label(c: dict[str, Any]) -> str:
    return (c.get("labels") or [c.get("name") or ""])[0]


def _parent(c: dict[str, Any]) -> str | None:
    sup = [s for s in c.get("superclasses") or [] if isinstance(s, str)]
    return sup[0] if sup else None


def judge(folder: Path, p: Prebuilt, names: set[str] | None = None, reviewed: Path | None = None) -> list[Verdict]:
    """A verdict for every class the expansion created (stats.json created_classes).
    `reviewed`: the ontology folder after the expanded-ontology review, when the
    user changed it there (classes removed in the review are dropped)."""
    corpus = p.corpus()
    build = p.manifest.get("build") or {}
    need = int(build.get("min_companies", 2))
    target = int(build.get("target_classes") or 0)
    classes = json.loads(((reviewed or folder) / "merged.json").read_text(encoding="utf-8"))["classes_dict"]
    by_iri = {c.get("iri", k): c for k, c in classes.items()}
    created = json.loads((folder / "stats.json").read_text(encoding="utf-8")).get("created_classes") or []
    statement_keys = {fold_key(n): c["label"] for c in p.statements().get("concepts") or []
                      for n in [c["label"], *(c.get("alternative_names") or [])]}
    support = proposers(folder, corpus)
    source_kind = {f["company"]: f["source"] for f in corpus.get("files") or []} | {
        f["company"]: f["source"] for f in corpus.get("folders") or []}
    folded_names = {fold_key(n) for n in names or set()}
    out: list[Verdict] = []
    for iri in created:
        c = by_iri.get(iri)
        if c is None:
            out.append(Verdict(iri, iri.rsplit("#", 1)[-1].rsplit("/", 1)[-1], None, reason="removed in the review"))
            continue
        label = _label(c)
        companies = sorted(support.get(fold_key(label), set()))
        v = Verdict(iri, label, _parent(c), companies, sorted({source_kind.get(x, "unknown") for x in companies}))
        if _NON_LATIN.search(label):
            v.reason = "not English"
        elif fold_key(label) in folded_names:
            v.reason = "names a specific company, person or place"
        elif fold_key(label) in statement_keys:  # its name becomes that concept's (it already is one)
            v.reason = f"already in the core statement set as '{statement_keys[fold_key(label)]}'"
        elif len(companies) >= need:
            v.kept, v.reason = True, f"proposed from {len(companies)} companies' filings"
        else:
            v.reason = (f"proposed from {len(companies)} company's filings (needs {need})" if companies
                        else "no proposal found for it in the filings")
        out.append(v)
    if target:
        _cap(out, target)
    _reparent(out, by_iri)
    return out


def _cap(verdicts: list[Verdict], target: int) -> None:
    """Over the target, the classes with the widest support stay (EDGAR and
    HKEX together first), the rest are dropped with that reason."""
    kept = [v for v in verdicts if v.kept]
    if len(kept) <= target:
        return
    kept.sort(key=lambda v: (-len(v.companies), -int({"EDGAR", "HKEX"} <= set(v.sources)), v.label.lower()))
    for v in kept[target:]:
        v.kept, v.reason = False, f"over the target of {target} classes (proposed from {len(v.companies)} companies)"


def _reparent(verdicts: list[Verdict], by_iri: dict[str, dict[str, Any]]) -> None:
    """A kept class under a dropped one moves up to the nearest class that stays."""
    dropped = {v.iri for v in verdicts if not v.kept}
    for v in verdicts:
        seen: set[str] = set()
        while v.kept and v.parent in dropped and v.parent not in seen:
            seen.add(v.parent)
            v.parent = _parent(by_iri.get(v.parent) or {})


def summary(verdicts: list[Verdict]) -> dict[str, Any]:
    reasons: dict[str, int] = defaultdict(int)
    for v in verdicts:
        key = re.sub(r"\(.*\)|\d+", "#", v.reason) if not v.kept else "kept: " + re.sub(r"\d+", "#", v.reason)
        reasons[key] += 1
    return {"created": len(verdicts), "kept": sum(v.kept for v in verdicts),
            "dropped": sum(not v.kept for v in verdicts), "reasons": dict(sorted(reasons.items()))}
