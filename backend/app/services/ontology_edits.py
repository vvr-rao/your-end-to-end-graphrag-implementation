"""Edits to an ontology folder: find the ones made in merged.owl, apply them.

merged.json is the source of truth and is never rebuilt from an OWL file (OWL
has no place for several of its fields). Each folder keeps an untouched copy of
the OWL it exported. When merged.owl differs from that copy, the two are
compared as ontology statements and only the user's changes are applied, to a
copy of merged.json in a NEW folder.

Supported: add, delete or move a class; change a label, comment or description;
change a parent; change a class's address. Anything else stops with its name,
and nothing is applied.

The functions in "Edits" are shared: the OWL comparison and the review screen
change an ontology only through them.
"""
from __future__ import annotations

import copy
import gzip
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rdflib import OWL, RDF, RDFS, XSD, BNode, Graph, Literal, URIRef

from backend.app.services import folder_io, ontology_export, versioning

THING = str(OWL.Thing)
KINDS = ("classes_dict", "object_properties_dict", "data_properties_dict", "instances_dict")
TEXT_FIELDS = {"label": ("labels",), "comment": ("comments", "descriptions")}


class OntologyEditError(ValueError):
    """The edits cannot be applied. Nothing was changed."""


class OntologyEditsFound(RuntimeError):
    """merged.owl was edited after it was exported; the user has to confirm."""


# --------------------------------------------------------------------------- #
# Edits (all change `data` in place)
# --------------------------------------------------------------------------- #

def _local(iri: str) -> str:
    return iri.rstrip("/#").rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def _ref(iri: str, data: dict[str, Any]) -> dict[str, Any]:
    rec = (data.get("classes_dict") or {}).get(iri) or {}
    return {"kind": "entity", "name": rec.get("name") or _local(iri), "iri": iri, "python_name": None,
            "type": "ThingClass"}


def _class(data: dict[str, Any], iri: str) -> dict[str, Any]:
    rec = (data.get("classes_dict") or {}).get(iri)
    if rec is None:
        raise OntologyEditError(f"{iri} is not a class in this ontology")
    return rec


def _parents(rec: dict[str, Any]) -> list[str]:
    return [p["iri"] for p in rec.get("superclasses") or [] if isinstance(p, dict) and p.get("iri")]


def named_parents(rec: dict[str, Any]) -> list[str]:
    return [p for p in _parents(rec) if p != THING]


def _mentions(value: Any, iri: str) -> bool:
    if isinstance(value, str):
        return value == iri
    if isinstance(value, dict):
        return any(_mentions(v, iri) for v in value.values())
    return isinstance(value, list) and any(_mentions(v, iri) for v in value)


def _forget(rec: dict[str, Any], iri: str) -> None:
    """Remove what this record says about `iri`."""
    for key, value in list(rec.items()):
        if isinstance(value, list):
            rec[key] = [v for v in value if not _mentions(v, iri)]
        elif key in ("annotations", "prop_assertions") and isinstance(value, dict):
            for k, v in list(value.items()):
                kept = [x for x in v if not _mentions(x, iri)] if isinstance(v, list) else v
                if kept or not v:
                    value[k] = kept
                else:
                    del value[k]
        elif key != "iri" and _mentions(value, iri):
            if isinstance(value, dict):
                rec[key] = None
            else:
                del rec[key]


def delete_class(data: dict[str, Any], iri: str) -> None:
    """Remove a class and everything that names it."""
    _class(data, iri)
    del data["classes_dict"][iri]
    for kind in KINDS:
        for rec in (data.get(kind) or {}).values():
            _forget(rec, iri)


def reject_class(data: dict[str, Any], iri: str, *, move_children_to: str | None = None) -> None:
    """Delete a class and move its children to its parent. With several parents
    the caller has to say which one."""
    parents = named_parents(_class(data, iri))
    if move_children_to is None and len(parents) > 1:
        raise OntologyEditError(f"{iri} has several parents; choose one for its children: {', '.join(parents)}")
    target = move_children_to or (parents[0] if parents else None)
    children = [c for c, rec in data["classes_dict"].items() if iri in _parents(rec) and c != iri]
    for child in children:
        keep = [p for p in named_parents(data["classes_dict"][child]) if p != iri]
        set_parents(data, child, list(dict.fromkeys([*keep, *([target] if target else [])])))
    delete_class(data, iri)


def set_parents(data: dict[str, Any], iri: str, parents: list[str]) -> None:
    rec = _class(data, iri)
    for p in parents:
        if p not in data["classes_dict"]:
            raise OntologyEditError(f"{iri}: the new parent {p} is not a class in this ontology")
        seen, todo = set(), [p]
        while todo:
            at = todo.pop()
            if at == iri:
                raise OntologyEditError(f"{iri} cannot be placed under {p}, which is below it")
            if at not in seen:
                seen.add(at)
                todo.extend(_parents(data["classes_dict"].get(at) or {}))
    old = {r["iri"]: r for r in rec.get("superclasses") or [] if isinstance(r, dict) and r.get("iri")}
    had_thing_too = THING in old and len(old) > 1
    want = [*([THING] if had_thing_too or not parents else []), *parents]
    order = [i for i in old if i in want] + [p for p in want if p not in old]
    rec["superclasses"] = [old.get(i) or _ref(i, data) for i in order]
    _drop_raw(rec, RDFS.subClassOf, {str(i) for i in old if i not in want})


def _drop_raw(rec: dict[str, Any], predicate: URIRef, values: set[str]) -> None:
    """raw_axiom_triples repeat what the fields say; drop the outdated ones."""
    def gone(t: Any) -> bool:
        obj = t.get("object") if isinstance(t, dict) else None
        if isinstance(obj, dict):
            obj = obj.get("iri") or obj.get("value")
        return isinstance(t, dict) and t.get("predicate") == str(predicate) and _clean(obj) in values

    if rec.get("raw_axiom_triples"):
        rec["raw_axiom_triples"] = [t for t in rec["raw_axiom_triples"] if not gone(t)]


def _clean(text: Any) -> str:
    """A text as it appears after an export and a read."""
    return ontology_export._xml_safe(str(text)).replace("\r\n", "\n").replace("\r", "\n").strip()


def set_text(data: dict[str, Any], iri: str, kind: str, remove: list[str], add: list[str]) -> None:
    """Change labels (`kind` "label") or comments and descriptions ("comment").
    A new text takes the place of the one it replaces, in the same field. The
    short description is dropped, so that it is written again."""
    rec = _class(data, iri)
    gone = {_clean(t) for t in remove}
    placed = False
    for field_name in TEXT_FIELDS[kind]:
        values = rec.get(field_name) or []
        values = values if isinstance(values, list) else [values]
        at = [i for i, v in enumerate(values) if _clean(v) in gone]
        if at:
            kept = [v for v in values[:at[0]]] + list(add) + [v for v in values[at[0]:] if _clean(v) not in gone]
            rec[field_name] = kept
            placed = True
    if not placed and add:
        first = TEXT_FIELDS[kind][0]
        rec[first] = [*(rec.get(first) or []), *add]
    if kind == "label":
        if rec.get("name") and _clean(rec["name"]) in gone:
            # The internal name is exported as a label too.
            if not rec.get("labels"):
                raise OntologyEditError(f"{iri} would be left without a label")
            rec["name"] = rec["labels"][0]
        predicate = RDFS.label
    else:
        predicate = RDFS.comment
    _drop_raw(rec, predicate, gone)
    rec.pop("compact_description", None)


def add_class(data: dict[str, Any], iri: str, *, labels: list[str], comments: list[str], parents: list[str]) -> None:
    if iri in data["classes_dict"]:
        raise OntologyEditError(f"{iri} already exists")
    data["classes_dict"][iri] = {
        "name": labels[0] if labels else _local(iri), "iri": iri, "namespace": iri[: len(iri) - len(_local(iri))],
        "labels": list(labels), "comments": list(comments), "descriptions": [], "annotations": {},
        "superclasses": [], "restrictions_and_class_constructs": [], "equivalent_to": [],
        "equivalent_constructs": [], "disjoints": [], "python_type": "ThingClass", "direct_instances": [],
        "raw_axiom_triples": [], "sources": ["added by the user"],
    }
    set_parents(data, iri, parents)


def change_address(data: dict[str, Any], old: str, new: str) -> None:
    """Give a class another address and update everything that names it."""
    _class(data, old)
    if new in data["classes_dict"]:
        raise OntologyEditError(f"{new} already exists")

    def swap(v: Any) -> Any:
        if isinstance(v, str):
            return new if v == old else v
        if isinstance(v, list):
            return [swap(x) for x in v]
        if isinstance(v, dict):
            return {k: swap(x) for k, x in v.items()}
        return v

    for kind in KINDS:
        records = data.get(kind) or {}
        for key in list(records):
            if _mentions(records[key], old):
                records[key] = swap(records[key])
    data["classes_dict"] = {(new if k == old else k): v for k, v in data["classes_dict"].items()}
    data["classes_dict"][new]["namespace"] = new[: len(new) - len(_local(new))]


# --------------------------------------------------------------------------- #
# Comparing two OWL files
# --------------------------------------------------------------------------- #

_DECLARATIONS = {str(t) for t in (OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty, OWL.AnnotationProperty,
                                  OWL.NamedIndividual, OWL.Ontology, RDFS.Datatype, RDFS.Class, RDF.Property)}
# The order of the two sides means nothing; Protégé keeps one direction.
_SYMMETRIC = {str(p) for p in (OWL.equivalentClass, OWL.disjointWith, OWL.equivalentProperty, OWL.inverseOf,
                               OWL.propertyDisjointWith, OWL.sameAs, OWL.differentFrom)}
_BUILT_IN = tuple(str(n) for n in (OWL, RDFS, RDF, XSD))
TYPE, LABEL, COMMENT, SUBCLASS = str(RDF.type), str(RDFS.label), str(RDFS.comment), str(RDFS.subClassOf)

Statement = tuple[str, str, Any]


def _node(g: Graph, n: Any, seen: tuple = ()) -> Any:
    """An address, a ("text", …) pair, or the content of an unnamed node: the
    ids of unnamed nodes change with every save."""
    if isinstance(n, Literal):
        datatype = None if n.datatype in (None, XSD.string, RDF.PlainLiteral) else str(n.datatype)
        return ("text", _clean(n), n.language or "", datatype or "")
    if isinstance(n, BNode):
        if n in seen:
            return ("unnamed", "loop")
        return ("unnamed", *sorted(((str(p), _node(g, o, (*seen, n))) for p, o in g.predicate_objects(n)), key=repr))
    return str(n)


def statements(g: Graph) -> set[Statement]:
    out: set[Statement] = set()
    for s, p, o in g:
        if isinstance(s, BNode) and any(True for _ in g.subjects(None, s)):
            continue  # part of the statement that points at it
        sub, obj, pred = _node(g, s), _node(g, o), str(p)
        if pred == SUBCLASS and obj == THING:
            continue  # the same as having no parent
        if pred == TYPE and isinstance(sub, str) and sub.startswith(_BUILT_IN):
            continue  # a declaration of owl:Thing, rdfs:label and the like
        if pred in _SYMMETRIC and isinstance(obj, str) and isinstance(sub, str) and obj < sub:
            sub, obj = obj, sub
        out.add((sub, pred, obj))
    return out


@dataclass
class OntologyChanges:
    addresses: dict[str, str] = field(default_factory=dict)         # old -> new
    added: list[str] = field(default_factory=list)
    deleted: dict[str, list[str]] = field(default_factory=dict)     # class -> what goes with it
    texts: dict[tuple[str, str], tuple[list[str], list[str]]] = field(default_factory=dict)
    parents: dict[str, tuple[list[str], list[str]]] = field(default_factory=dict)  # removed, added
    unsupported: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.addresses or self.added or self.deleted or self.texts or self.parents or self.unsupported)

    def lines(self) -> list[str]:
        new = set(self.added)
        out = [f"change address: {o} -> {n} (a delete and an add; entities of the old class need a decision "
               f"when the ontology is loaded)" for o, n in self.addresses.items()]
        for c in self.added:
            under = ", ".join(self.parents.get(c, ([], []))[1]) or "no parent"
            labels = self.texts.get((c, "label"), ([], []))[1]
            out.append(f"add class: {' / '.join(labels) or _local(c)} <{c}> under {under}")
        for c, effects in self.deleted.items():
            out.append(f"delete class: <{c}>")
            out.extend(f"    also removed: {e}" for e in effects)
        for (c, kind), (gone, come) in self.texts.items():
            if c not in new:
                out.append(f"change {kind}: <{c}> {_quote(gone)} -> {_quote(come)}")
        for c, (gone, come) in self.parents.items():
            if c not in new:
                out.append(f"change parent: <{c}> {', '.join(gone) or 'none'} -> {', '.join(come) or 'none'}")
        return out


def _quote(texts: list[str]) -> str:
    return " / ".join(repr(t if len(t) < 80 else t[:77] + "...") for t in texts) or "nothing"


def _show(st: Statement) -> str:
    def one(x: Any) -> str:
        if isinstance(x, str):
            return _local(x) or x
        return repr(x[1])[:80] if x[0] == "text" else "an unnamed rule"
    return f"{one(st[0])} {one(st[1])} {one(st[2])}"


def _uses(x: Any, iri: str) -> bool:
    """A statement, or a part of one, names `iri`."""
    if isinstance(x, tuple):
        return bool(x) and x[0] != "text" and any(_uses(y, iri) for y in x)
    return x == iri


def _swap(st: Statement, old: str, new: str) -> Statement:
    s, p, o = (new if x == old else x for x in st)
    if p in _SYMMETRIC and isinstance(o, str) and isinstance(s, str) and o < s:
        s, o = o, s
    return (s, p, o)


def compare(exported: Graph, edited: Graph) -> OntologyChanges:
    """What the user changed between the OWL we exported and the one in the folder."""
    old, new = statements(exported), statements(edited)
    ch = OntologyChanges()

    def classes(sts: set[Statement]) -> set[str]:
        return {s for s, p, o in sts if p == TYPE and o == str(OWL.Class) and isinstance(s, str)}

    def labels(sts: set[Statement], iri: str) -> set:
        return {o for s, p, o in sts if s == iri and p == LABEL}

    was, now = classes(old), classes(new)
    mentioned = {x for st in old for x in st if isinstance(x, str)}
    come = {st for st in new - old
            # Protégé declares everything a file mentions.
            if not (st[1] == TYPE and st[2] in _DECLARATIONS and st[0] in mentioned)}
    fresh = {c for c in now - was if any(st[0] == c for st in come)}

    # A class that went and one that came with the same label: an address change.
    for gone in sorted(was - now):
        same = [c for c in fresh if labels(old, gone) and labels(old, gone) == labels(new, c)]
        if len(same) == 1:
            ch.addresses[gone] = same[0]
            fresh.discard(same[0])
            was = (was - {gone}) | {same[0]}
            old = {_swap(st, gone, same[0]) if _uses(st, gone) else st for st in old}
    if ch.addresses:
        mentioned |= set(ch.addresses.values())
        come = {st for st in new - old if not (st[1] == TYPE and st[2] in _DECLARATIONS and st[0] in mentioned)}
    went = old - new

    for c in sorted(was - now):
        ch.deleted[c] = [_show(st) for st in sorted(went, key=repr) if _uses(st, c) and st[0] != c]
        went = {st for st in went if not _uses(st, c)}
        if any(_uses(st, c) for st in new):
            ch.unsupported.append(f"{c} was deleted but is still used")
    ch.added = sorted(fresh)
    kept = (was & now) | fresh

    for side, sts in (("went", went), ("come", come)):
        for st in sorted(sts, key=repr):
            s, p, o = st
            if s in kept and p in (LABEL, COMMENT) and isinstance(o, tuple) and o[0] == "text":
                pair = ch.texts.setdefault((s, "label" if p == LABEL else "comment"), ([], []))
                pair[side == "come"].append(o[1])
            elif s in kept and p == SUBCLASS and isinstance(o, str):
                ch.parents.setdefault(s, ([], []))[side == "come"].append(o)
            elif s in fresh and p == TYPE and o == str(OWL.Class):
                continue
            else:
                ch.unsupported.append(f"{'removed' if side == 'went' else 'added'}: {_show(st)}")
    # Only the language or type of a text changed.
    ch.texts = {k: v for k, v in ch.texts.items() if sorted(v[0]) != sorted(v[1])}
    return ch


def apply_changes(data: dict[str, Any], ch: OntologyChanges) -> dict[str, Any]:
    """`data` with the changes; the input is not modified."""
    if ch.unsupported:
        raise OntologyEditError(
            "merged.owl holds changes YEGI cannot apply. Only these are supported: add, delete or move a class, "
            "change a label, comment or parent. Nothing was applied. Undo the following in Protégé, or add them to "
            "a source ontology and merge again:\n  " + "\n  ".join(ch.unsupported[:30])
            + (f"\n  ... and {len(ch.unsupported) - 30} more" if len(ch.unsupported) > 30 else ""))
    out = copy.deepcopy(data)
    for old, new in ch.addresses.items():
        change_address(out, old, new)
    for iri in ch.deleted:
        delete_class(out, iri)
    new_classes = set(ch.added)
    for iri in ch.added:
        add_class(out, iri, labels=ch.texts.get((iri, "label"), ([], []))[1],
                  comments=ch.texts.get((iri, "comment"), ([], []))[1], parents=[])
    for (iri, kind), (gone, come) in ch.texts.items():
        if iri not in new_classes:
            set_text(out, iri, kind, gone, come)
    for iri, (gone, come) in ch.parents.items():
        keep = [p for p in named_parents(_class(out, iri)) if p not in gone]
        set_parents(out, iri, list(dict.fromkeys([*keep, *come])))
    return out


# --------------------------------------------------------------------------- #
# Folders
# --------------------------------------------------------------------------- #

def _parse(path: Path) -> Graph:
    g = Graph()
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as fh:
                g.parse(fh, format="xml")
        else:
            g.parse(str(path), format="xml")
    except Exception as exc:
        raise OntologyEditError(f"{path} cannot be read ({type(exc).__name__}: {exc}). In Protégé, save it as "
                                f"RDF/XML.") from exc
    return g


def find_edits(folder: Path) -> OntologyChanges:
    """The user's changes in `folder`/merged.owl. Empty when there are none, also
    after Protégé only saved the file again."""
    owl = folder / folder_io.MERGED_OWL
    record = folder_io.read_export_record(folder)
    if not owl.exists():
        return OntologyChanges()
    if record and versioning.sha256_of_file(owl) == record.get(folder_io.MERGED_OWL):
        return OntologyChanges()
    copy_path = folder / folder_io.EXPORTED_OWL
    if record and copy_path.exists():
        if versioning.sha256_of_file(copy_path) != record.get(folder_io.EXPORTED_OWL):
            raise OntologyEditError(f"{copy_path} was changed. It is YEGI's reference copy; restore it.")
        changes = compare(_parse(copy_path), _parse(owl))
        if changes and versioning.sha256_of_file(folder / folder_io.MERGED_JSON) != record.get(folder_io.MERGED_JSON):
            raise OntologyEditError(f"Both merged.json and merged.owl in {folder} were changed after the export. "
                                    f"Keep one: restore the other from the original folder.")
        return changes
    # Written before the untouched copy existed: export merged.json again.
    with tempfile.TemporaryDirectory(prefix="yegi_export_") as tmp:
        again = ontology_export.write_owl(folder_io.read_merged_json(folder), Path(tmp) / folder_io.MERGED_OWL)
        return compare(_parse(again), _parse(owl))


def require_no_edits(folder: Path) -> None:
    """Stop a step that would otherwise read the ontology without the user's edits."""
    changes = find_edits(folder)
    if not changes:
        return
    lines = changes.lines() + [f"not supported: {u}" for u in changes.unsupported]
    shown = "\n  ".join(lines[:20]) + (f"\n  ... and {len(lines) - 20} more" if len(lines) > 20 else "")
    raise OntologyEditsFound(
        f"{folder / folder_io.MERGED_OWL} was edited after YEGI exported it:\n  {shown}\n"
        f"Review and apply these changes with\n  uv run python -m backend.app.cli apply-ontology-edits "
        f"--input \"{folder}\"\nthen use the new folder it prints. {folder.name} itself is not changed.")


def apply_edits(folder: Path, output_root: Path, changes: OntologyChanges) -> Path:
    """The confirmed changes, in a new version folder."""
    data = apply_changes(folder_io.read_merged_json(folder), changes)
    out = versioning.new_version_dir(output_root, "edited")
    folder_io.save_ontology(out, data)
    versioning.write_manifest(out, operation="edited", parent_version=folder, extra={"changes": changes.lines()})
    versioning.write_stats(out, {"counts": folder_io.count_entities(data)})
    versioning.ensure_audit_log(out)
    return out
