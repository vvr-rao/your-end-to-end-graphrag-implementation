"""The steps that turn an expand-only run into a prebuilt ontology's additions.

1. generalize: keep the generic classes (support.py); write kept.json / dropped.json.
2. describe:   write fresh descriptions for the kept classes (paid, describe.py).
3. check:      the copy and name check (copycheck.py); a failed class is
               described once more, then dropped; writes additions.owl with the
               ontology-level provenance, and the kept / dropped lists.
4. approve:    after the review in Protégé, copy additions.owl into the domain
               folder and fix its hash in the manifest.

Every step reads and writes one folder (`--output`), so it can be repeated.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml
from rdflib import OWL, RDF, RDFS, Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, XSD

from backend.app.core.files import atomic_write_json
from backend.app.prebuilt import copycheck, describe, support
from backend.app.prebuilt.catalog import ADDITIONS, FIN_NS, Prebuilt
from backend.app.prebuilt.statements import FILINGS, _declare_annotations

PROV = Namespace("http://www.w3.org/ns/prov#")
FIN = Namespace(FIN_NS)
CC_BY = "https://creativecommons.org/licenses/by/4.0/"
MIT = "https://opensource.org/licenses/MIT"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def generalize(p: Prebuilt, expanded: Path, out: Path, reviewed: Path | None = None) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    reviewed = reviewed or expanded
    names = copycheck.instance_names(reviewed / "merged.json")
    verdicts = support.judge(expanded, p, names=set(names), reviewed=reviewed)
    atomic_write_json(out / "verdicts.json", [asdict(v) for v in verdicts])
    s = support.summary(verdicts)
    atomic_write_json(out / "generalize.json", s | {"expanded": str(expanded), "reviewed": str(reviewed)})
    return s


def _labels(expanded: Path) -> dict[str, str]:
    classes = _read(expanded / "merged.json")["classes_dict"]
    return {c.get("iri", k): (c.get("labels") or [c.get("name") or k])[0] for k, c in classes.items()}


def _items(verdicts: list[dict[str, Any]], labels: dict[str, str]) -> list[dict[str, str]]:
    return [{"id": v["iri"], "label": v["label"], "parent": labels.get(v["parent"] or "", "")}
            for v in verdicts if v["kept"]]


async def describe_kept(router: Any, out: Path, concurrency: int = 1) -> dict[str, Any]:
    verdicts = _read(out / "verdicts.json")
    labels = _labels(Path(_read(out / "generalize.json")["reviewed"]))
    items = _items(verdicts, labels)
    done = _read(out / "descriptions.json") if (out / "descriptions.json").is_file() else {}
    todo = [x for x in items if x["id"] not in done]
    done |= await describe.write(router, todo, concurrency=concurrency)
    atomic_write_json(out / "descriptions.json", done)
    return {"kept": len(items), "described": sum(1 for x in items if x["id"] in done)}


async def check(p: Prebuilt, router: Any, out: Path, documents: list[Path], concurrency: int = 1) -> dict[str, Any]:
    gen = _read(out / "generalize.json")
    expanded = Path(gen["reviewed"])
    verdicts = _read(out / "verdicts.json")
    descriptions: dict[str, str] = _read(out / "descriptions.json")
    labels = _labels(expanded)
    idx = copycheck.build_index(documents, p.manifest, p.corpus(), copycheck.instance_names(expanded / "merged.json"))
    failed = {v["iri"]: why for v in verdicts if v["kept"]
              if (why := copycheck.problem(idx, v["label"], descriptions.get(v["iri"], "")))}
    # Once more for the ones whose description failed (a label that fails cannot be fixed by rewriting).
    again = [x for x in _items(verdicts, labels) if x["id"] in failed and "description" in failed[x["id"]]]
    if again:
        descriptions |= await describe.write(router, again, avoid={x["id"]: failed[x["id"]] for x in again},
                                             concurrency=concurrency)
        atomic_write_json(out / "descriptions.json", descriptions)
        for x in again:
            if not copycheck.problem(idx, x["label"], descriptions.get(x["id"], "")):
                failed.pop(x["id"])
    for v in verdicts:
        if not v["kept"]:
            continue
        if v["iri"] in failed:
            v["kept"], v["reason"] = False, f"failed the copy check: {failed[v['iri']]}"
        elif not descriptions.get(v["iri"]):
            v["kept"], v["reason"] = False, "no description could be written for it"
    # A kept class under one the check dropped moves up, as in generalize.
    classes = _read(expanded / "merged.json")["classes_dict"]
    objs = [support.Verdict(**v) for v in verdicts]
    support._reparent(objs, {c.get("iri", k): c for k, c in classes.items()})
    verdicts = [asdict(v) for v in objs]
    atomic_write_json(out / "verdicts.json", verdicts)
    write_additions(p, out, verdicts, descriptions, labels, gen, documents_read=idx.texts)
    kept = [v for v in verdicts if v["kept"]]
    _lists(out, verdicts, descriptions)
    return {"kept": len(kept), "dropped": len(verdicts) - len(kept), "copy_check_failed": len(failed),
            "texts_indexed": idx.texts, "names_indexed": len(idx.names)}


def _lists(out: Path, verdicts: list[dict[str, Any]], descriptions: dict[str, str]) -> None:
    kept = sorted((v for v in verdicts if v["kept"]), key=lambda v: v["label"].lower())
    dropped = sorted((v for v in verdicts if not v["kept"]), key=lambda v: (v["reason"], v["label"].lower()))
    lines = [f"# Kept classes ({len(kept)})", "", "| Class | Companies | Sources | Description |", "|---|---|---|---|"]
    lines += [f"| {v['label']} | {len(v['companies'])} | {', '.join(v['sources'])} | "
              f"{descriptions.get(v['iri'], '')} |" for v in kept]
    lines += ["", f"# Dropped classes ({len(dropped)})", "", "| Class | Why |", "|---|---|"]
    lines += [f"| {v['label']} | {v['reason']} |" for v in dropped]
    (out / "classes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def provenance(p: Prebuilt, gen: dict[str, Any], documents_read: int) -> dict[str, Any]:
    """What the ontology was built on: in the file, the manifest, GUIDED and the README."""
    corpus = p.corpus()
    files = corpus.get("files") or []
    base = p.manifest.get("base") or {}
    expanded = Path(gen["expanded"])
    manifest = _read(expanded / "manifest.json") if (expanded / "manifest.json").is_file() else {}
    models = sorted({str(m) for m in (manifest.get("models") or {}).values()}) if isinstance(
        manifest.get("models"), dict) else []
    years = sorted({str(f.get("year")) for f in [*files, *(corpus.get("folders") or [])] if f.get("year")})
    try:
        from importlib.metadata import version

        yegi = version("your-end-to-end-graphrag-implementation")
    except Exception:
        yegi = "unknown"
    return {
        "base": [base.get("fibo", {}).get("release"), base.get("commons", {}).get("release"),
                 "YEGI core ontologies", "YEGI core statement set"],
        "corpora": {
            "sources": sorted({f["source"] for f in files}),
            "filing_types": sorted({f["filing"] for f in [*files, *(corpus.get("folders") or [])]}),
            "companies": len({f["company"] for f in files}) + len(corpus.get("folders") or []),
            "filings": len(files), "years": years, "documents_read_by_the_check": documents_read,
        },
        "checks": (p.manifest.get("build") or {}).get("checks") or [],
        "method": (p.manifest.get("build") or {}).get("method"),
        "models": models,
        "yegi_version": yegi,
        "date": dt.date.today().isoformat(),
        "licences": [f"{x['name']}: {x['licence']}" for x in p.manifest.get("licences") or []],
    }


def write_additions(p: Prebuilt, out: Path, verdicts: list[dict[str, Any]], descriptions: dict[str, str],
                    labels: dict[str, str], gen: dict[str, Any], documents_read: int) -> Path:
    prov = provenance(p, gen, documents_read)
    atomic_write_json(out / "provenance.json", prov)
    g = Graph()
    g.bind("fin", FIN)
    g.bind("dcterms", DCTERMS)
    g.bind("prov", PROV)
    onto = URIRef(f"{FIN_NS.rstrip('#')}/{p.id}-additions")
    g.add((onto, RDF.type, OWL.Ontology))
    g.add((onto, DCTERMS.title, Literal(f"{p.title}: classes from the filings", lang="en")))
    c = prov["corpora"]
    g.add((onto, DCTERMS.description, Literal(
        f"Classes added to the base by YEGI from {c['filings']} financial filings of {c['companies']} companies "
        f"({', '.join(c['sources'])}; {', '.join(c['filing_types'])}; {', '.join(c['years'])}). Method: "
        f"{prov['method']}. A class is kept only when the filings of at least "
        f"{(p.manifest.get('build') or {}).get('min_companies', 2)} companies proposed it. Names and "
        "descriptions are written new; no text, figures or names from the filings are included. Checked "
        f"against: {'; '.join(prov['checks'])}. Models: {', '.join(prov['models']) or 'see the manifest'}. "
        f"YEGI {prov['yegi_version']}, {prov['date']}.", lang="en")))
    for b in filter(None, prov["base"]):
        g.add((onto, DCTERMS.source, Literal(b)))
    g.add((onto, PROV.wasDerivedFrom, Literal(f"{c['filings']} financial filings ({', '.join(c['sources'])})")))
    g.add((onto, DCTERMS.created, Literal(prov["date"], datatype=XSD.date)))
    g.add((onto, DCTERMS.license, URIRef(CC_BY)))
    g.add((onto, DCTERMS.rightsHolder, Literal("Veerla Venkata Ram Rao")))
    for line in prov["licences"]:
        g.add((onto, DCTERMS.rights, Literal(line)))
    _declare_annotations(g)
    for v in verdicts:
        if not v["kept"]:
            continue
        cls = URIRef(v["iri"])
        g.add((cls, RDF.type, OWL.Class))
        g.add((cls, RDFS.label, Literal(v["label"], lang="en")))
        g.add((cls, RDFS.comment, Literal(descriptions[v["iri"]], lang="en")))
        if v.get("parent"):
            g.add((cls, RDFS.subClassOf, URIRef(v["parent"])))
        g.add((cls, FIN.origin, Literal(FILINGS)))
        g.add((cls, FIN.supportingCompanies, Literal(len(v["companies"]), datatype=XSD.integer)))
    path = out / ADDITIONS
    g.serialize(destination=str(path), format="xml")
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def approve(p: Prebuilt, out: Path) -> dict[str, Any]:
    """Copy the reviewed additions.owl into the domain folder and fix its hash."""
    src = out / ADDITIONS
    if not src.is_file():
        raise FileNotFoundError(f"{src} does not exist: run the build's check step first.")
    dst = p.folder / ADDITIONS
    dst.write_bytes(src.read_bytes())
    prov = _read(out / "provenance.json") if (out / "provenance.json").is_file() else {}
    kept = sum(1 for v in _read(out / "verdicts.json") if v["kept"])
    path = p.folder / "manifest.yaml"
    text = path.read_text(encoding="utf-8")
    approved = {"sha256": sha256(dst), "date": dt.date.today().isoformat(), "classes_added": kept,
                "provenance": prov}
    head, _, _ = text.partition("\napproved:")
    block = yaml.safe_dump({"approved": approved}, sort_keys=False, allow_unicode=True, width=110)
    path.write_text(head.rstrip() + "\n" + block, encoding="utf-8")
    return approved


def verify_approved(p: Prebuilt) -> str | None:
    """A problem with the shipped additions, else None."""
    if not p.approved:
        return None if p.additions is None else f"{ADDITIONS} is there but not approved in the manifest"
    if p.additions is None:
        return f"the manifest approves {ADDITIONS}, but the file is missing"
    if sha256(p.additions) != p.approved.get("sha256"):
        return f"{ADDITIONS} was changed after it was approved (its checksum differs)"
    return None
