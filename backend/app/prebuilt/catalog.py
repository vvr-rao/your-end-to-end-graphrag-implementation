"""Finding a prebuilt ontology and assembling its base files.

The base is built from pinned sources on first use and cached (keyed by the
manifest and its sources), so no generated ontology is committed or shipped.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from backend.app.core.config import REPO_ROOT

ROOT = REPO_ROOT / "prebuilt_ontologies"
ADDITIONS = "additions.owl"
# The licence of what YEGI adds to a prebuilt ontology: in every file it writes
# (dcterms:license, dcterms:rightsHolder, dcterms:creator, dcterms:rights), the
# manifest, NOTICE, New run and the README say exactly this.
AUTHOR = "Veerla Venkata Ram Rao"
CC_BY = "https://creativecommons.org/licenses/by/4.0/"
ADDITIONS_LICENCE = (  # the owner's words, used verbatim everywhere
    "YEGI Finance Ontology (c) 2026 Veerla Venkata Ram Rao. YEGI's additions and core ontologies are "
    "licensed under CC BY 4.0: you may share and adapt them, including commercially, with attribution to "
    '"Veerla Venkata Ram Rao, YEGI Finance Ontology", a link to the licence, and an indication of '
    "changes. Includes FIBO (c) EDM Council, Inc. and OMG Commons (c) Object Management Group, both under"
    " the MIT licence; their notices are in THIRD_PARTY_NOTICES. Built from public SEC EDGAR filings; "
    "contains no text from them.")
FIN_NS = "https://veerla-ramrao.ai/ontology/finance#"  # annotation properties shared by every domain


class PrebuiltError(Exception):
    pass


WORDING: dict[str, Any] = {
    "concept": "concept of the domain", "parent": "domain parent", "own_name": "its own name says so",
    "reported": "a concept of the domain's taxonomies", "taxonomies": "the domain's taxonomies",
    "sector": "sector of the domain", "documents": "documents", "documents_read": "documents",
    "documents_from": {}, "kept_concept": "concept of the domain"}


@dataclass
class Prebuilt:
    id: str
    folder: Path
    manifest: dict[str, Any] = field(repr=False)

    @property
    def title(self) -> str:
        return str(self.manifest.get("title") or self.id)

    @property
    def additions(self) -> Path | None:
        path = self.folder / ADDITIONS
        return path if path.is_file() else None

    @property
    def approved(self) -> dict[str, Any] | None:
        return self.manifest.get("approved") or None

    def path(self, relative: str) -> Path:
        return REPO_ROOT / relative

    def statements(self) -> dict[str, Any]:
        rel = (self.manifest.get("base") or {}).get("statements")
        return yaml.safe_load(self.path(rel).read_text(encoding="utf-8")) if rel else {"concepts": []}

    @property
    def wording(self) -> dict[str, Any]:
        """How the build's reasons and the ontology's description call this domain's
        concepts and documents: the manifest's `build.wording` over general words."""
        return {**WORDING, **((self.manifest.get("build") or {}).get("wording") or {})}

    def additions_links(self) -> dict[str, Any]:
        """Links of the approved additions, decided after their approval. They
        belong to one approved file: after a new approval they no longer apply
        (a build saves its own links in additions.owl)."""
        rel = self.manifest.get("additions_links")
        data = yaml.safe_load(self.path(rel).read_text(encoding="utf-8")) if rel else {}
        return data if data and data.get("additions_sha256") == (self.approved or {}).get("sha256") else {}

    def corpus(self) -> dict[str, Any]:
        rel = (self.manifest.get("build") or {}).get("corpus")
        path = self.path(rel) if rel else None
        return yaml.safe_load(path.read_text(encoding="utf-8")) if path and path.is_file() else {}


def available(root: Path | None = None) -> list[Prebuilt]:
    root = root or ROOT
    out = []
    for manifest in sorted(root.glob("*/manifest.yaml")):
        out.append(Prebuilt(manifest.parent.name, manifest.parent, yaml.safe_load(manifest.read_text(encoding="utf-8"))))
    return out


def load(domain: str, root: Path | None = None) -> Prebuilt:
    for p in available(root):
        if p.id == domain:
            return p
    names = ", ".join(p.id for p in available(root)) or "none"
    raise PrebuiltError(f"There is no prebuilt ontology {domain!r}. Available: {names}.")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def folder_sha256(folder: Path, pattern: str = "*") -> str:
    h = hashlib.sha256()
    for f in sorted(folder.glob(pattern)):
        if f.is_file():
            h.update(f.name.encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def verify_sources(p: Prebuilt) -> list[str]:
    """Problems with the pinned sources; empty when every checksum matches."""
    base, problems = p.manifest.get("base") or {}, []
    if fibo := base.get("fibo"):
        path = p.path(fibo["archive"])
        if not path.is_file():
            problems.append(f"{fibo['archive']} is missing")
        elif _sha256(path) != fibo["sha256"]:
            problems.append(f"{fibo['archive']} is not the pinned release (its checksum differs)")
    if commons := base.get("commons"):
        folder = p.path(commons["folder"])
        if not folder.is_dir():
            problems.append(f"{commons['folder']} is missing")
        elif folder_sha256(folder, "*.rdf") != commons["sha256"]:
            problems.append(f"{commons['folder']} is not the pinned copy (its checksum differs)")
    return problems


def fingerprint(p: Prebuilt) -> str:
    """Changes when anything the base is built from changes."""
    h = hashlib.sha256()
    h.update((p.folder / "manifest.yaml").read_bytes())
    for rel in filter(None, [(p.manifest.get("base") or {}).get("statements"), p.manifest.get("additions_links")]):
        h.update(p.path(rel).read_bytes())
    return h.hexdigest()[:16]


def _fibo_member(name: str, fibo: dict[str, Any]) -> bool:
    """Whether a file of the FIBO archive belongs to the selected modules."""
    if not name.endswith(".rdf"):
        return False
    parts = name.split("/")
    try:
        i = next(k for k, part in enumerate(parts) if part in fibo["include"])
    except StopIteration:
        return False
    rel = "/".join(parts[i:])
    if any(rel.startswith(folder.rstrip("/") + "/") for folder in fibo.get("exclude_folders") or []):
        return False
    stem = parts[-1]
    return not any(word in stem for word in fibo.get("exclude_files") or [])


def fibo_files(p: Prebuilt) -> list[str]:
    fibo = (p.manifest.get("base") or {}).get("fibo")
    if not fibo:
        return []
    with zipfile.ZipFile(p.path(fibo["archive"])) as z:
        return sorted(n for n in z.namelist() if _fibo_member(n, fibo))


def base_files(p: Prebuilt, cache: Path, *, additions: bool = True) -> list[Path]:
    """The files the merge reads: one archive with the selected FIBO modules and
    the Commons library (so their imports resolve inside it, without the web),
    the statement set, the core links and the class origins; then additions.owl
    when it exists. Built once per fingerprint."""
    from backend.app.prebuilt import statements as st

    if problems := verify_sources(p):
        raise PrebuiltError(f"The {p.title} cannot be built: " + "; ".join(problems) + ".")
    out = cache / f"{p.id}-{fingerprint(p)}"
    done = out / "done"
    if not done.is_file():
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        base = p.manifest.get("base") or {}
        archive = out / f"{p.id}-sources.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as dst:
            if fibo := base.get("fibo"):
                with zipfile.ZipFile(p.path(fibo["archive"])) as src:
                    for name in fibo_files(p):
                        dst.writestr(name, src.read(name))
            if commons := base.get("commons"):
                for f in sorted(p.path(commons["folder"]).glob("*.rdf")):
                    dst.write(f, f"commons/{f.name}")
        st.write_statements(p, out / f"{p.id}-statements.owl")
        st.write_links(p, out / f"{p.id}-links.owl")
        n = st.write_origins(p, archive, out / f"{p.id}-origins.owl")
        (out / "counts.json").write_text(json.dumps({"classes": n}), encoding="utf-8")
        done.write_text("ok", encoding="utf-8")
    files = [out / f"{p.id}-sources.zip", out / f"{p.id}-statements.owl", out / f"{p.id}-links.owl",
             out / f"{p.id}-origins.owl"]
    from backend.app.prebuilt.build import verify_approved

    if not additions:
        return files
    if problem := verify_approved(p):
        raise PrebuiltError(f"The {p.title} cannot be used: {problem}.")
    if p.additions:
        files.append(p.additions)
        if st.write_additions_links(p, out / f"{p.id}-additions-links.owl"):
            files.append(out / f"{p.id}-additions-links.owl")
    return files


def class_count(p: Prebuilt, cache: Path, *, additions: bool = True) -> int:
    """Classes of the base (sources, statement set, core ontologies) plus, when
    used, the approved additions. Counted when the base is built."""
    base_files(p, cache, additions=False)
    n = json.loads((cache / f"{p.id}-{fingerprint(p)}" / "counts.json").read_text(encoding="utf-8"))["classes"]
    return int(n) + (int((p.approved or {}).get("classes_added") or 0) if additions else 0)


CHECK_FOLDER = "check-sources"


def check_folder(documents: Path) -> Path | None:
    """The folder of the copy and name check's files: `check-sources` in the
    documents folder or the nearest folder above it. Inside the container it is
    under the read-only documents mount, next to the build's documents."""
    for folder in (documents, *documents.parents):
        if (folder / CHECK_FOLDER).is_dir():
            return folder / CHECK_FOLDER
    return None


def missing_check_files(p: Prebuilt, root: Path) -> list[str]:
    """The manifest's check patterns that match no file under `root`."""
    sources = (p.manifest.get("build") or {}).get("check_sources") or {}
    patterns = [*(sources.get("definitions") or []), *(s["path"] for s in sources.get("names") or [])]
    return [pat for pat in patterns if not list(root.glob(pat))]
