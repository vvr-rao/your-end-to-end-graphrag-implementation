"""The steps that turn an expand-only run into a prebuilt ontology's additions.

1. generalize: keep the generic classes (support.py); write verdicts.json and classes.md.
2. describe:   merge synonyms among the kept classes (one request), then write fresh
               descriptions for them (paid, describe.py).
3. check:      the copy and name check (copycheck.py); a failed class is
               described once more, then dropped; writes additions.owl with the
               ontology-level provenance and the links judged between the base's own
               classes, and the kept / dropped lists.
4. approve:    after the review (the run's page shows review.json), copy additions.owl into the domain
               folder and fix its hash in the manifest.

Every step reads and writes one folder (`--output`), so it can be repeated.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import itertools
import json
import re
import tomllib
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml
from rdflib import OWL, RDF, RDFS, SKOS, Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, XSD

from backend.app.core.files import atomic_write_json
from backend.app.helpers.ontology_parsing import GRAPHRAG_PRIMARY_CLASS
from backend.app.prebuilt import copycheck, describe, statements, support
from backend.app.prebuilt.catalog import ADDITIONS, FIN_NS, Prebuilt
from backend.app.prebuilt.statements import FILINGS, _declare_annotations
from backend.app.services import budget
from backend.app.services.source_class_relations import ancestors
from backend.app.services.structured.class_names import ALT_LABEL

PROV = Namespace("http://www.w3.org/ns/prov#")
FIN = Namespace(FIN_NS)
MIT = "https://opensource.org/licenses/MIT"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def generalize(p: Prebuilt, expanded: Path, out: Path, reviewed: Path | None = None,
               check_root: Path | None = None) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    reviewed = reviewed or expanded
    names = copycheck.person_names(reviewed / "merged.json")
    verdicts = support.judge(expanded, p, names=set(names), reviewed=reviewed,
                             reported=support.ReportedConcepts(copycheck.reported_tags(p.manifest, check_root)))
    atomic_write_json(out / "verdicts.json", [asdict(v) for v in verdicts])
    s = support.summary(verdicts)
    atomic_write_json(out / "generalize.json", s | {"expanded": str(expanded), "reviewed": str(reviewed)})
    rows = [asdict(v) for v in verdicts]
    _lists(out, rows, {}, _labels(reviewed, rows))
    gone = {v.iri for v in verdicts if not v.kept}
    return s | {"duplicates": duplicates_report(p, expanded, reviewed, out, gone)}


def _corrections(p: Prebuilt) -> dict[str, Any]:
    """What a person corrected in the review (manifest `build.corrections`)."""
    return (p.manifest.get("build") or {}).get("corrections") or {}


def judged_links(gen: dict[str, Any], core_links: Iterable[list[str]] = (),
                 not_links: Iterable[list[str]] = ()) -> list[dict[str, str]]:
    """The links the expand-only run judged between classes of the base (FIBO,
    Commons, core): equivalent, or narrower / broader. They are saved with the
    additions: a run that uses the ontology as it is judges nothing itself."""
    path = Path(gen["expanded"]) / "source_class_relations.json"
    rel = _read(path) if path.is_file() else {}
    known = _classes(Path(gen["reviewed"]))
    declared = {frozenset((x["a"], x["b"])) for x in rel.get("declared_equivalent") or []}
    declared |= {frozenset(x) for x in core_links}  # the manifest's own links win over the judge's
    out = [{"a": m["iri"], "relation": "equivalent", "b": g["primary"]} for g in rel.get("groups") or []
           for m in g["members"] if m["iri"] != g["primary"] and frozenset((m["iri"], g["primary"])) not in declared]
    out += [{"a": x["child"], "relation": "a kind of", "b": x["parent"]} for x in rel.get("subclass_added") or []
            if frozenset((x["child"], x["parent"])) not in declared]
    wrong = {frozenset(x) for x in not_links}  # refused by a person in the review
    return [x for x in out if x["a"] in known and x["b"] in known and frozenset((x["a"], x["b"])) not in wrong]


def _why_unlinked(p: Prebuilt, rel: dict[str, Any]) -> Any:
    """For a pair of classes, why the expand-only run did not link them."""
    judged = {frozenset((j.get("a"), j.get("b"))): j for j in rel.get("judged") or []}
    refused = {frozenset((r.get("child"), r.get("parent"))): r.get("reason") for r in rel.get("subclass_refused") or []}
    linked = {frozenset(x) for x in p.manifest.get("core_links") or []}

    def why(a: str, b: str) -> str:
        pair = frozenset((a, b))
        if pair in linked:
            return "linked in the manifest (core_links) since this run: the next build has the link"
        j = judged.get(pair)
        if j is None:
            return "not judged"
        said = {"a_subclass_of_b": "judged narrower / broader", "b_subclass_of_a": "judged narrower / broader"}.get(
            j["relation"], f"judged {j['relation']}")
        return (said + (f", refused: {refused[pair]}" if refused.get(pair) else "")
                + (f" ({j['reason']})" if j.get("reason") else "")).replace("|", "/")
    return why


def duplicates_report(p: Prebuilt, expanded: Path, reviewed: Path, out: Path,
                      dropped: set[str] = frozenset()) -> dict[str, Any]:  # type: ignore[assignment]
    """How look-alike classes across the source ontologies were handled, for the
    review: the pairs found and judged (from the expand-only run's
    source_class_relations.json), the primary of every group with a core statement
    set class, and the same-name classes in two source ontologies left unlinked,
    with the reason (without the classes the filter `dropped`).
    Writes duplicates.md; returns the counts."""
    from backend.app.prebuilt import statements as st
    from backend.app.services import source_class_relations as scr

    rel = _read(expanded / "source_class_relations.json") if (expanded / "source_class_relations.json").is_file() else {}
    classes = {c.get("iri", k): c for k, c in _read(reviewed / "merged.json")["classes_dict"].items()}
    origin = st.FIN["origin"]
    statement = set(st.statement_iris(p).values()) | {
        iri for iri, c in classes.items()
        if st.STATEMENT_SET in [str(x.get("value", x)) if isinstance(x, dict) else str(x)
                                for x in ((c.get("annotations") or {}).get(str(origin)) or [])]}
    relations: dict[str, int] = {}
    for j in rel.get("judged") or []:
        relations[j["relation"]] = relations.get(j["relation"], 0) + 1
    groups = rel.get("groups") or []
    with_statements = [g for g in groups if any(m["iri"] in statement for m in g["members"])]

    # Same name, two source ontologies, neither equivalent nor one under the other.
    src = scr.source_groups(classes)
    by_key: dict[str, list[str]] = {}
    for iri, c in classes.items():
        if iri != scr.OWL_THING and iri not in dropped and isinstance(c, dict):
            by_key.setdefault(scr.norm_key(scr.class_label(iri, c)), []).append(iri)
    anc: dict[str, set[str]] = {}
    left: list[tuple[str, str, str]] = []
    for key, members in sorted(by_key.items()):
        if not key or len(members) < 2 or len(members) > 12:
            continue
        for i, a in enumerate(sorted(members)):
            for b in sorted(members)[i + 1:]:
                if scr._same_source(src, a, b) or b in scr._equivalent_iris(classes[a]) or \
                        a in scr._equivalent_iris(classes[b]) or scr._related(classes, a, b, anc):
                    continue
                left.append((scr.class_label(a, classes[a]), a, b))

    cand = (rel.get("candidates") or {})
    counts = {"candidates_found": (rel.get("counts") or {}).get("candidates_found"),
              "dropped_by_cap": (rel.get("counts") or {}).get("dropped_by_cap"),
              "declared_equivalent": len(rel.get("declared_equivalent") or []), "judged": relations,
              "equivalence_groups": len(groups), "subclass_added": len(rel.get("subclass_added") or []),
              "subclass_refused": len(rel.get("subclass_refused") or []),
              "groups_with_statement_classes": len(with_statements), "unlinked_same_name": len(left)}
    lines = ["# Duplicate handling", "",
             f"Pairs found: {counts['candidates_found']} (same name {cand.get('same_name', '?')}, look-alike "
             f"{cand.get('embedding_found', '?')}); dropped by the {cand.get('max_pairs', '?')}-pair cap: "
             f"{counts['dropped_by_cap']}.",
             f"Declared equivalent by the sources: {counts['declared_equivalent']}. Judged: "
             + (", ".join(f"{k} {v}" for k, v in sorted(relations.items())) or "none") + ".",
             f"Equivalence groups: {len(groups)}. Subclass links added: {counts['subclass_added']}, refused: "
             f"{counts['subclass_refused']}.", "",
             f"## Groups with a core statement set class ({len(with_statements)})", "",
             "| Primary | Members |", "|---|---|"]
    for g in with_statements:
        lines.append(f"| {g['primary']} | " + "; ".join(f"{m['label']} ({m['iri']})" for m in g["members"]) + " |")
    lines += ["", f"## Same name, two source ontologies, not linked ({len(left)})", "",
              "| Label | Class | Class | Why |", "|---|---|---|---|"]
    why = _why_unlinked(p, rel)
    lines += [f"| {label} | {a} | {b} | {why(a, b)} |" for label, a, b in left]
    (out / "duplicates.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return counts


def _classes(folder: Path) -> dict[str, dict[str, Any]]:
    return {c.get("iri", k): c for k, c in _read(folder / "merged.json")["classes_dict"].items()}


def _labels(expanded: Path, verdicts: list[dict[str, Any]] = ()) -> dict[str, str]:  # type: ignore[assignment]
    """{iri: label}; a kept class has the label its verdict gave it (US spelling)."""
    return {i: (c.get("labels") or [c.get("name") or i])[0] for i, c in _classes(expanded).items()} | {
        v["iri"]: v["label"] for v in verdicts if v["kept"]}


def _items(verdicts: list[dict[str, Any]], labels: dict[str, str]) -> list[dict[str, str]]:
    return [{"id": v["iri"], "label": v["label"], "parent": labels.get(v["parent"] or "", "")}
            for v in verdicts if v["kept"]]


def merge_synonyms(verdicts: list[support.Verdict], groups: list[list[str]],
                   by_iri: dict[str, dict[str, Any]], apart: Iterable[list[str]] = ()) -> int:
    """Each group becomes one class: the most widely supported one, with the other
    names as its alternative names and everyone's companies. A class is never
    merged into its own ancestor or descendant, nor two labels of a pair in
    `apart`. Returns how many were merged."""
    different = {frozenset(x) for x in apart}
    by_id = {v.iri: v for v in verdicts}
    merged = 0
    for g in groups:
        members = sorted((v for i in g if (v := by_id.get(i)) and v.kept),
                         key=lambda v: (-len(v.sectors), -len(v.companies), len(v.label), v.label))
        for v in members[1:]:
            top = members[0]
            if v.iri in ancestors(by_iri, top.iri) or top.iri in ancestors(by_iri, v.iri) \
                    or any(frozenset((v.label, x)) in different for x in [top.label, *top.alternative_names]):
                continue
            top.alternative_names = [x for x in dict.fromkeys([*top.alternative_names, v.label, *v.alternative_names])
                                     if x != top.label]
            top.companies = sorted({*top.companies, *v.companies})
            top.sources, top.sectors = sorted({*top.sources, *v.sources}), sorted({*top.sectors, *v.sectors})
            v.kept, v.reason, v.merged_into = False, f"a synonym of '{top.label}'", top.iri
            merged += 1
    if merged:
        support.reparent(verdicts, by_iri)
    return merged


async def describe_kept(router: Any, out: Path, concurrency: int = 1, p: Prebuilt | None = None) -> dict[str, Any]:
    folder = Path(_read(out / "generalize.json")["reviewed"])
    objs = [support.Verdict(**v) for v in _read(out / "verdicts.json")]
    kept = {v.iri for v in objs if v.kept}
    path = out / "synonyms.json"
    saved = _read(path) if path.is_file() else {}
    if not kept <= set(saved.get("asked") or []):
        rows = [asdict(v) for v in objs]
        groups = await describe.synonyms(router, _items(rows, _labels(folder, rows)))
        if groups is None:
            print("[prebuilt] the synonym reply could not be read: no classes were merged as synonyms")
            groups = []
        saved = {"asked": sorted(kept), "groups": groups}
        atomic_write_json(path, saved)
    merged = merge_synonyms(objs, saved.get("groups") or [], _classes(folder),
                            (_corrections(p).get("not_synonyms") if p else None) or [])
    verdicts = [asdict(v) for v in objs]
    atomic_write_json(out / "verdicts.json", verdicts)
    items = _items(verdicts, _labels(folder, verdicts))
    # A description is reused only for the same name under the same parent.
    basis = {x["id"]: [x["label"], x["parent"]] for x in items}
    was = _read(out / "described_as.json") if (out / "described_as.json").is_file() else {}
    done = _read(out / "descriptions.json") if (out / "descriptions.json").is_file() else {}
    done = {i: text for i, text in done.items() if i in basis and was.get(i) == basis[i]}
    todo = [x for x in items if x["id"] not in done]
    done |= await describe.write(router, todo, concurrency=concurrency)
    atomic_write_json(out / "descriptions.json", done)
    atomic_write_json(out / "described_as.json", {i: basis[i] for i in done})
    related = await relate_to_base(router, out, folder, verdicts, done, concurrency)
    return {"kept": len(items), "described": sum(1 for x in items if x["id"] in done), "synonyms_merged": merged,
            "linked_to_base": len(related["links"])}


async def relate_to_base(router: Any, out: Path, folder: Path, verdicts: list[dict[str, Any]],
                         descriptions: dict[str, str], concurrency: int = 1) -> dict[str, Any]:
    """The kept classes, under their final names, parents and descriptions,
    against the base (base_links.py). Writes base_links.json."""
    from backend.app.prebuilt import base_links

    classes = _classes(folder)
    made = {v["iri"] for v in verdicts}
    kept = [v for v in verdicts if v["kept"]]
    view = {i: c for i, c in classes.items() if i not in made}
    for v in kept:
        c = classes.get(v["iri"]) or {}
        view[v["iri"]] = {**c, "iri": v["iri"], "labels": [v["label"]],
                          "compact_description": descriptions.get(v["iri"], ""),
                          "annotations": {ALT_LABEL: v.get("alternative_names") or []},
                          "superclasses": [{"iri": v["parent"]}] if v.get("parent") else []}
    found = await base_links.relate(router, view, [v["iri"] for v in kept], concurrency=concurrency)
    atomic_write_json(out / "base_links.json", found)
    return found


async def check(p: Prebuilt, router: Any, out: Path, documents: list[Path], concurrency: int = 1,
                check_root: Path | None = None) -> dict[str, Any]:
    gen = _read(out / "generalize.json")
    expanded = Path(gen["reviewed"])
    verdicts = _read(out / "verdicts.json")
    descriptions: dict[str, str] = _read(out / "descriptions.json")
    labels = _labels(expanded, verdicts)
    idx = copycheck.build_index(documents, p.manifest, p.corpus(), copycheck.person_names(expanded / "merged.json"),
                                 check_root)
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
        v["alternative_names"] = [x for x in v.get("alternative_names") or [] if not copycheck.problem(idx, x, "")]
    # A kept class under one the check dropped moves up, as in generalize.
    objs = [support.Verdict(**v) for v in verdicts]
    support.reparent(objs, _classes(expanded))
    verdicts = [asdict(v) for v in objs]
    atomic_write_json(out / "verdicts.json", verdicts)
    not_links = _corrections(p).get("not_links") or []
    links = judged_links(gen, p.manifest.get("core_links") or [], not_links)
    now = {v["iri"] for v in verdicts if v["kept"]}
    gone = {v["iri"] for v in verdicts} - now
    wrong = {frozenset(x) for x in not_links}
    found = _read(out / "base_links.json") if (out / "base_links.json").is_file() else {}
    links += [x for x in found.get("links") or []
              if x["a"] not in gone and x["b"] not in gone and frozenset((x["a"], x["b"])) not in wrong]
    models = models_and_uses(await budget.models_used())  # after the last request of the build
    path = write_additions(p, out, verdicts, descriptions, labels, gen, documents, links, models)
    base = (set(labels) | {v["parent"] for v in verdicts if v["parent"]}) - {v["iri"] for v in verdicts}
    _final_gate(idx, path, set(saved_iris(verdicts, base).values()), base, p)
    kept = [v for v in verdicts if v["kept"]]
    _lists(out, verdicts, descriptions, labels, links)
    return {"kept": len(kept), "dropped": len(verdicts) - len(kept), "copy_check_failed": len(failed),
            "texts_indexed": idx.texts, "names_indexed": len(idx.names)}


# Everything additions.owl may say about a class.
MAIN_CLASS = URIRef(GRAPHRAG_PRIMARY_CLASS)
_ALLOWED = {RDF.type, RDFS.label, RDFS.comment, RDFS.subClassOf, SKOS.altLabel, OWL.equivalentClass, FIN.origin,
            FIN.supportingCompanies, MAIN_CLASS}


def _final_gate(idx: copycheck.Index, path: Path, kept: set[str], base: set[str], p: Prebuilt) -> None:
    """Every text in the saved file passes the copy and name check, it holds
    only the kept classes (and links between classes of the `base`), and it
    names no company or file of the corpus (the ontology's own description lists
    the companies whose public documents it was built from, and no file). The expand-only run itself may have appended the
    model's description (read from the documents) to an existing class it matched
    loosely; that stays in the run's own merged.json: additions.owl is written
    only from the fresh descriptions, and the base is rebuilt from pinned
    sources. This gate makes sure of it."""
    g = Graph().parse(path)
    classes = {str(c) for c in g.subjects(RDF.type, OWL.Class)}
    if extra := classes - kept - base:
        raise RuntimeError(f"{path.name} holds classes that were not kept: {sorted(extra)[:5]}")
    if texts := {c for c in classes & base for q in _ALLOWED - {RDF.type, RDFS.subClassOf, OWL.equivalentClass}
                 if g.value(URIRef(c), q) is not None}:
        raise RuntimeError(f"{path.name} adds text to classes of the base: {sorted(texts)[:5]}")
    if other := {str(q) for c in classes for q in g.predicates(URIRef(c))} - {str(q) for q in _ALLOWED}:
        raise RuntimeError(f"{path.name} holds more about its classes than it may: {sorted(other)}")
    if things := set(g.subjects(RDF.type, OWL.NamedIndividual)):
        raise RuntimeError(f"{path.name} holds individuals: {sorted(map(str, things))[:5]}")
    files = p.corpus().get("files") or []
    headers = set(g.subjects(RDF.type, OWL.Ontology))

    def named(key: str, skip: set[Any]) -> set[str]:
        words = sorted({str(f[key]) for f in files if f.get(key)}, key=len, reverse=True)
        rx = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, words)) + r")(?!\w)")
        return {m.group(1) for s, q, o in g if isinstance(o, Literal) and not (s in skip and q == DCTERMS.description)
                and (m := rx.search(str(o)))} if words else set()

    if found := named("company", headers) | named("file", set()):
        raise RuntimeError(f"{path.name} names companies or files of the corpus: {sorted(found)}")
    for cls in classes:
        label = str(g.value(URIRef(cls), RDFS.label) or "")
        for alt in g.objects(URIRef(cls), SKOS.altLabel):
            if why := copycheck.problem(idx, str(alt), ""):
                raise RuntimeError(f"{path.name}: {alt} fails the copy check after the build: {why}")
        for text in g.objects(URIRef(cls), RDFS.comment):
            if why := copycheck.problem(idx, label, str(text)):
                raise RuntimeError(f"{path.name}: {label} fails the copy check after the build: {why}")


def _lists(out: Path, verdicts: list[dict[str, Any]], descriptions: dict[str, str], labels: dict[str, str],
           links: list[dict[str, str]] = ()) -> None:  # type: ignore[assignment]
    """classes.md to read, and review.json for the run's page."""
    kept = sorted((v for v in verdicts if v["kept"]), key=lambda v: v["label"].lower())
    dropped = sorted((v for v in verdicts if not v["kept"]), key=lambda v: (v["reason"], v["label"].lower()))
    lines = [f"# Kept classes ({len(kept)})", "", "| Class | Other names | Parent | Companies | Sectors | Why kept | Description |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {v['label']} | {', '.join(v.get('alternative_names') or [])} | {labels.get(v['parent'] or '', '')} | "
              f"{', '.join(v['companies'])} | {', '.join(v.get('sectors') or [])} | {v['reason']} | "
              f"{descriptions.get(v['iri'], '')} |" for v in kept]
    lines += ["", f"# Dropped classes ({len(dropped)})", "", "| Class | Why | Companies |", "|---|---|---|"]
    lines += [f"| {v['label']} | {v['reason']} | {', '.join(v['companies'])} |" for v in dropped]
    (out / "classes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    iris = saved_iris(verdicts, set(labels) - {v["iri"] for v in verdicts})
    atomic_write_json(out / "review.json", {
        "kept": [{"iri": iris[v["iri"]], "label": v["label"], "other_names": v.get("alternative_names") or [],
                  "parent": labels.get(v["parent"] or "", ""), "description": descriptions.get(v["iri"], ""),
                  "companies": v["companies"], "why": v["reason"]} for v in kept],
        "dropped": [{"iri": v["iri"], "label": v["label"], "why": v["reason"], "companies": v["companies"]}
                    for v in dropped],
        "links": [{"a": labels.get(x["a"], x["a"]), "a_iri": x["a"], "relation": x["relation"],
                   "b": labels.get(x["b"], x["b"]), "b_iri": x["b"]} for x in links]})


# What the build asks a model for, in the words of the ontology's description.
_SUMMARIES = "writing and checking summaries of the documents"
PROBE = "rate-limit probe"
USES = {
    "document_subject": "naming each document's subject",
    "evaluated_summary_chunk": _SUMMARIES, "summary_question_gen": _SUMMARIES, "summary_evaluate": _SUMMARIES,
    "summary_revise": _SUMMARIES,
    "chunk_classification": "matching passages to classes",
    "classification_audit": "checking those matches",
    "class_proposal": "proposing classes",
    "match_dedup": "merging duplicates",
    "concept_grouping": "grouping related concepts",
    "concept_head_judge": "choosing general parents",
    "endpoint_class_review": "reviewing classes made from relations",
    "source_class_relation_judge": "judging how two classes relate (the same, a kind of, or apart)",
    "class_definition_writer": "judging synonyms and writing descriptions",
    "embeddings": "embeddings",
    PROBE: "reading the rate limit before the build",
}


def models_and_uses(asked: dict[str, list[str]]) -> list[str]:
    """One text per model of the run's ledger: its name and what it was used for.
    A model that was only asked for its rate limit comes last and says so."""
    out = []
    for model, tasks in sorted(asked.items(), key=lambda x: (set(x[1]) == {PROBE}, x[0])):
        order = [*USES]
        named = sorted(set(tasks), key=lambda t: (order.index(t) if t in USES else len(order), t))
        if set(tasks) == {PROBE}:
            out.append(f"{model} (only {USES[PROBE]})")
        else:
            out.append(f"{model} ({', '.join(dict.fromkeys(USES.get(t, t.replace('_', ' ')) for t in named))})")
    return out


def yegi_version() -> str:
    """From pyproject.toml, which the images hold too (the app is not an
    installed package there, so its metadata does not have it)."""
    path = Path(__file__).resolve().parents[3] / "pyproject.toml"
    return str(tomllib.loads(path.read_text(encoding="utf-8"))["project"]["version"])


def provenance(p: Prebuilt, gen: dict[str, Any], documents: list[Path],
               models: list[str] | None = None) -> dict[str, Any]:
    """What the ontology was built on (the documents this build read, described
    by corpus.yaml): in the file, the manifest, GUIDED and the README."""
    corpus = p.corpus()
    names = {d.name for d in documents}
    parts = {part for d in documents for part in d.parts}
    files = [f for f in corpus.get("files") or [] if f["file"] in names]
    folders = [f for f in corpus.get("folders") or [] if f["folder"] in parts]
    in_folders = {f["folder"] for f in folders}
    unlisted = sum(1 for d in documents if d.name not in {f["file"] for f in files} and not in_folders & set(d.parts))
    corpus = {**corpus, "folders": folders}
    base = p.manifest.get("base") or {}
    expanded = Path(gen["expanded"])
    manifest = _read(expanded / "manifest.json") if (expanded / "manifest.json").is_file() else {}
    if not models and isinstance(manifest.get("models"), dict):  # built outside a run: no ledger
        models = sorted({str(m) for m in manifest["models"].values()})
    years = sorted({str(f.get("year")) for f in [*files, *(corpus.get("folders") or [])] if f.get("year")})
    return {
        "base": [base.get("fibo", {}).get("release"), base.get("commons", {}).get("release"),
                 "YEGI core ontologies", "YEGI core statement set"],
        "corpora": {
            "sources": sorted({f["source"] for f in files}),
            "filing_types": sorted({f["filing"] for f in [*files, *(corpus.get("folders") or [])]}),
            "companies": len({f["company"] for f in files}) + len(folders) + unlisted,
            "filings": len(documents), "years": years,
            "standards": sorted({str(f["standard"]) for f in files if f.get("standard")}),
            # Public facts about the documents, said in the ontology's description.
            "built_from": [f"{f['company']} {f['filing']} {f.get('year', '')} ({f.get('standard', 'standard not given')})"
                           for f in sorted(files, key=lambda f: (f["company"], str(f.get("year")), f["filing"]))],
        },
        "checks": (p.manifest.get("build") or {}).get("checks") or [],
        "method": f"{(p.manifest.get('build') or {}).get('method')}, "
                  + ("representative subset" if (expanded / "selection.json").is_file() else "every document"),
        "models": models or [],
        "yegi_version": yegi_version(),
        "date": dt.date.today().isoformat(),
        "licences": [f"{x['name']}: {x['licence']}" for x in p.manifest.get("licences") or []],
    }


def saved_iris(verdicts: list[dict[str, Any]], known: Iterable[str]) -> dict[str, str]:
    """{the expand-only run's IRI: the saved one} of every kept class. The run
    names a new class in its parent's namespace, which may be FIBO's or OMG's, or
    in the configured placeholder one. These classes are YEGI's: finance#<Name>."""
    taken, out = set(known), {}
    for v in sorted((v for v in verdicts if v["kept"]), key=lambda v: (v["label"], v["iri"])):
        name = "".join(w[:1].upper() + w[1:] for w in re.findall(r"[A-Za-z0-9]+", v["label"])) or "Class"
        iri = next(i for n in itertools.count(1) if (i := FIN_NS + name + (str(n) if n > 1 else "")) not in taken)
        taken.add(iri)
        out[v["iri"]] = iri
    return out


def write_additions(p: Prebuilt, out: Path, verdicts: list[dict[str, Any]], descriptions: dict[str, str],
                    labels: dict[str, str], gen: dict[str, Any], documents: list[Path],
                    links: list[dict[str, str]] = (), models: list[str] | None = None) -> Path:  # type: ignore[assignment]
    prov = provenance(p, gen, documents, models)
    said = p.wording
    docs = said["documents"]
    atomic_write_json(out / "provenance.json", prov)
    g = Graph()
    g.bind("fin", FIN)
    g.bind("dcterms", DCTERMS)
    g.bind("prov", PROV)
    onto = URIRef(f"{FIN_NS.rstrip('#')}/{p.id}-additions")
    g.add((onto, RDF.type, OWL.Ontology))
    g.add((onto, DCTERMS.title, Literal(f"{p.title}: classes from the {docs}", lang="en")))
    c = prov["corpora"]
    # One published source for every document: called by its name.
    published = said["documents_from"].get(c["sources"][0]) if len(c["sources"]) == 1 else None
    read = published if published and len(c["built_from"]) == c["filings"] else said["documents_read"]
    b = p.manifest.get("build") or {}
    wide = (f"; the companies are {b['wide_support']} or more, or at least {b.get('min_companies', 2)} of one {said['sector']}"
            if b.get("wide_support") else "")
    scope = " ".join((p.manifest.get("scope") or "").split())
    scope = f"{scope} " if scope else ""
    listed = f"{docs.capitalize()}: {'; '.join(c['built_from'])}. " if c["built_from"] else ""
    g.add((onto, DCTERMS.description, Literal(
        f"Classes added to the base by YEGI from {c['filings']} {read} of "
        f"{c['companies']} companies ({', '.join(c['sources'])}; {', '.join(c['filing_types'])}; {', '.join(c['years'])}; "
        f"{', '.join(c['standards'])}). {scope}{listed}Method: "
        f"{prov['method']}. A class is kept only when the {docs} of at least "
        f"{b.get('min_companies', 2)} companies proposed it and it is a {said['kept_concept']}"
        f"{wide}. Names and "
        f"descriptions are written new; the classes hold no text, figures or names from the {docs}. Checked "
        f"against: {'; '.join(prov['checks'])}. Models: {'; '.join(prov['models']) or 'see the manifest'}. "
        f"YEGI {prov['yegi_version']}, {prov['date']}.", lang="en")))
    for b in filter(None, prov["base"]):
        g.add((onto, DCTERMS.source, Literal(b)))
    g.add((onto, PROV.wasDerivedFrom, Literal(f"{c['filings']} {said['documents_read']} ({', '.join(c['sources'])})")))
    g.add((onto, DCTERMS.created, Literal(prov["date"], datatype=XSD.date)))
    statements.license_additions(g, onto)
    _declare_annotations(g)
    iris = saved_iris(verdicts, set(labels) - {v["iri"] for v in verdicts})
    for v in verdicts:
        if not v["kept"]:
            continue
        cls = URIRef(iris[v["iri"]])
        g.add((cls, RDF.type, OWL.Class))
        g.add((cls, RDFS.label, Literal(v["label"], lang="en")))
        g.add((cls, RDFS.comment, Literal(descriptions[v["iri"]], lang="en")))
        for alt in v.get("alternative_names") or []:
            g.add((cls, SKOS.altLabel, Literal(alt, lang="en")))
        if v.get("parent"):
            g.add((cls, RDFS.subClassOf, URIRef(iris.get(v["parent"], v["parent"]))))
        g.add((cls, FIN.origin, Literal(FILINGS)))
        g.add((cls, FIN.supportingCompanies, Literal(len(v["companies"]), datatype=XSD.integer)))
    for x in links:
        a, b = (URIRef(iris.get(x[k], x[k])) for k in ("a", "b"))
        g.add((a, OWL.equivalentClass if x["relation"] == "equivalent" else RDFS.subClassOf, b))
        if x["relation"] == "equivalent" and x["a"] in iris:
            g.add((a, MAIN_CLASS, b))  # the class that was there first stays the main one
    # Every class it mentions is declared, or the merge drops the link or cannot
    # read the file at all (owlready2: "metaclass conflict").
    for prop in (RDFS.subClassOf, OWL.equivalentClass):
        for a, b in list(g.subject_objects(prop)):
            g.add((a, RDF.type, OWL.Class))
            g.add((b, RDF.type, OWL.Class))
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
    import os

    if not os.access(p.folder, os.W_OK) or not os.access(p.folder / "manifest.yaml", os.W_OK):
        from backend.app.prebuilt.catalog import PrebuiltError

        raise PrebuiltError(
            f"{p.folder} cannot be written here, so nothing was saved (the reviewed file stays in {out}). In the "
            "containers it is your working copy's prebuilt_ontologies folder; on Linux the containers' user (10001) "
            "needs it: `docker compose run --rm --user root --entrypoint chown ingestion -R 10001 "
            "/app/prebuilt_ontologies`, then run this step again.")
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
