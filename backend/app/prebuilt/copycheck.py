"""The checks before a prebuilt ontology is saved: no copied text, no names.

A label or description fails when it shares a run of `WORDS` words with the
text of any corpus document or with a US GAAP / IFRS label or definition
(the SEC concepts files), or when the label is the name of a company or person
(GLEIF legal and other names, the company crosswalk, the corpus's companies,
and the people the run found in the documents). Free: no model calls.
Shingles are kept as 64-bit hashes, so memory stays small.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.app.services.ontology_build_store import fold_key

WORDS = 8
_WORD = re.compile(r"[a-z0-9]+")
csv.field_size_limit(1 << 30)


def _h(words: tuple[str, ...]) -> int:
    return int.from_bytes(hashlib.blake2b(" ".join(words).encode(), digest_size=8).digest(), "little")


def shingles(text: str, n: int = WORDS) -> Iterable[int]:
    words = _WORD.findall(text.lower())
    for i in range(len(words) - n + 1):
        yield _h(tuple(words[i:i + n]))


@dataclass
class Index:
    shingles: set[int] = field(default_factory=set)
    names: set[str] = field(default_factory=set)  # fold_key of every name
    texts: int = 0

    def add_text(self, text: str) -> None:
        self.shingles.update(shingles(text))
        self.texts += 1

    def add_name(self, name: str) -> None:
        if (k := fold_key(name)) and len(k) > 2:
            self.names.add(k)

    def copied(self, text: str) -> bool:
        return any(h in self.shingles for h in shingles(text))

    def a_name(self, label: str) -> bool:
        return fold_key(label) in self.names


def _paths(patterns: list[str], root: Path) -> list[Path]:
    """The files of the check sources, under `root` (the check-sources folder).
    One that matches nothing stops the build: the check would be weaker without
    saying so."""
    found: set[Path] = set()
    for pat in patterns:
        hits = sorted(root.glob(pat))
        if not hits:
            from backend.app.prebuilt.catalog import PrebuiltError

            raise PrebuiltError(f"the copy and name check needs {pat} in {root} (build.check_sources in the "
                                f"manifest); put those files there and run the step again")
        found.update(hits)
    return sorted(found)


def build_index(documents: list[Path], manifest: dict[str, Any], corpus: dict[str, Any],
                found_names: Iterable[str] = (), check_root: Path | None = None) -> Index:
    from backend.app.services.document_io import load_document

    idx = Index()
    for path in documents:
        try:
            idx.add_text(load_document(path, warn_unreadable=False).text)
        except Exception as exc:  # an unreadable file is reported by the build, not fatal here
            print(f"[copycheck] {path.name}: not read ({type(exc).__name__})")
    sources = (manifest.get("build") or {}).get("check_sources") or {}
    if sources and check_root is None:
        from backend.app.prebuilt.catalog import PrebuiltError

        raise PrebuiltError("the copy and name check needs its files: a check-sources folder in or above the "
                            "documents folder")
    for path in _paths(sources.get("definitions") or [], check_root):
        with path.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                for key in ("label", "description"):
                    if row.get(key):
                        idx.add_text(row[key])
    for spec in sources.get("names") or []:
        for path in _paths([spec["path"]], check_root):
            with path.open(encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    for col in spec["columns"]:
                        if row.get(col):
                            idx.add_name(row[col])
    for f in [*(corpus.get("files") or []), *(corpus.get("folders") or [])]:
        idx.add_name(f["company"])
    for name in found_names:
        idx.add_name(name)
    return idx


def reported_tags(manifest: dict[str, Any], check_root: Path | None) -> list[str]:
    """The tag names of the domain's taxonomies in the definitions files, for
    support.ReportedConcepts. They only decide; nothing of them is stored."""
    spec = manifest.get("build") or {}
    wanted = set(spec.get("domain_taxonomies") or [])
    patterns = (spec.get("check_sources") or {}).get("definitions") or []
    if not wanted or not patterns:
        return []
    if check_root is None:
        from backend.app.prebuilt.catalog import PrebuiltError

        raise PrebuiltError("the filter needs the definitions files (build.domain_taxonomies): a check-sources "
                            "folder in or above the documents folder")
    out: set[str] = set()
    for path in _paths(patterns, check_root):
        with path.open(encoding="utf-8", newline="") as fh:
            out.update(r["tag"] for r in csv.DictReader(fh) if r.get("taxonomy") in wanted and r.get("tag"))
    return sorted(out)


def person_names(merged_json: Path) -> list[str]:
    """The people the run found in the documents: its instances typed as a Person.
    Other instances are not names to refuse: the model also labels things with
    ordinary words ('par value', 'building', 'common stock')."""
    from backend.app.services.source_class_relations import _ref_iri, ancestors

    data = json.loads(merged_json.read_text(encoding="utf-8"))
    classes = {c.get("iri", k): c for k, c in data["classes_dict"].items()}

    def person(iri: str | None) -> bool:
        return bool(iri) and any(re.split(r"[#/]", x)[-1] == "Person" for x in (iri, *ancestors(classes, iri)))

    out: list[str] = []
    for inst in (data.get("instances_dict") or {}).values():
        if any(person(_ref_iri(t)) for t in inst.get("types") or []):
            out.extend(inst.get("labels") or [inst.get("name") or ""])
    return [x for x in out if x]


def problem(idx: Index, label: str, description: str) -> str | None:
    """Why a class may not be saved; None when it passes."""
    if idx.a_name(label):
        return "its label is the name of a company or person"
    if idx.copied(label):
        return f"its label shares {WORDS} words in a row with a source text"
    if description and idx.copied(description):
        return f"its description shares {WORDS} words in a row with a source text"
    return None
