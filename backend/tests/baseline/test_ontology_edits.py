"""Edits made to merged.owl: which are found, how they are applied, and what
happens to the database when a class is gone. Synthetic ontology only."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import rdflib
from rdflib import OWL, RDF, RDFS, XSD, Literal, URIRef

from backend.app.services import folder_io, ontology_edits, versioning
from backend.app.services.ontology_edits import OntologyEditError
from backend.tests.baseline.support import DATA

ZIP = DATA / "trials_ontology.zip"
GEN = "https://example.org/yegi-test/trials/general.owl#"
DECLARED = {OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty, OWL.AnnotationProperty, OWL.NamedIndividual}


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    from backend.app.services.pipeline import run_merge

    return run_merge(input_ontologies=[ZIP], output_root=tmp_path)


def _json(folder: Path) -> dict:
    return json.loads((folder / "merged.json").read_text(encoding="utf-8"))


def _edit(folder: Path, change) -> None:
    g = rdflib.Graph()
    g.parse(str(folder / "merged.owl"), format="xml")
    change(g)
    g.serialize(str(folder / "merged.owl"), format="xml")


def _apply(folder: Path) -> dict:
    return _json(ontology_edits.apply_edits(folder, folder.parent, ontology_edits.find_edits(folder)))


def _by_label(data: dict, label: str) -> str:
    return next(i for i, r in data["classes_dict"].items() if label in r["labels"])


def _children(data: dict, iri: str) -> list[str]:
    return [c for c, r in data["classes_dict"].items() if any(p["iri"] == iri for p in r["superclasses"])]


def _saved_again(g: rdflib.Graph) -> None:
    """What an OWL editor may do on a save without any edit by the user."""
    declared = {s for s, o in g.subject_objects(RDF.type) if o in DECLARED}
    mentioned = {x for t in g for x in t if isinstance(x, URIRef)} - declared
    for iri in mentioned - {OWL.Ontology}:
        if (None, RDFS.subClassOf, iri) in g or (iri, RDFS.subClassOf, None) in g:
            g.add((iri, RDF.type, OWL.Class))
        elif (None, iri, None) in g and not str(iri).startswith((str(OWL), str(RDFS), str(RDF))):
            g.add((iri, RDF.type, OWL.AnnotationProperty))
    for s, p, o in list(g):
        if isinstance(o, Literal) and o.datatype is None and not o.language:
            g.remove((s, p, o))
            g.add((s, p, Literal(str(o), datatype=XSD.string)))
        if p in (OWL.equivalentClass, OWL.disjointWith, OWL.inverseOf) and (o, p, s) in g:
            g.remove((s, p, o))
        if p == RDFS.subClassOf and o == OWL.Thing:
            g.remove((s, p, o))


# --- nothing to apply ---------------------------------------------------------

def test_untouched_folder_has_no_edits_and_needs_no_comparison(folder, monkeypatch) -> None:
    monkeypatch.setattr(ontology_edits, "_parse", lambda p: pytest.fail("read the OWL files"))
    assert not ontology_edits.find_edits(folder)
    assert folder_io.load_version_folder(folder) == _json(folder)


def test_a_save_without_edits_is_not_an_edit(folder, tmp_path, capsys) -> None:
    from backend.app.cli.main import main

    data = _json(folder)
    a, b = list(data["classes_dict"])[:2]
    data["classes_dict"][a]["equivalent_to"] = [{"iri": b, "name": "b"}]
    data["classes_dict"][b]["equivalent_to"] = [{"iri": a, "name": "a"}]
    data["classes_dict"][b]["superclasses"] = [{"iri": "https://example.org/not-loaded#Top", "name": "Top"}]
    folder_io.save_ontology(folder, data)
    _edit(folder, _saved_again)
    assert ontology_edits.find_edits(folder) == ontology_edits.OntologyChanges()
    assert folder_io.load_version_folder(folder) == _json(folder)
    assert main(["apply-ontology-edits", "--input", str(folder), "--yes"]) == 0
    assert "No edits" in capsys.readouterr().out and not list(tmp_path.glob("v*-edited"))


# --- supported edits ----------------------------------------------------------

def test_each_supported_edit_changes_only_what_it_names(folder) -> None:
    before = _json(folder)
    person = GEN + "TRL0002"
    other = next(i for i, r in before["classes_dict"].items()
                 if i != person and person not in _children(before, i) and i not in _children(before, person))

    def change(g):
        for old in list(g.objects(URIRef(person), RDFS.label)):
            g.remove((URIRef(person), RDFS.label, old))
        g.add((URIRef(person), RDFS.label, Literal("Human")))
        g.add((URIRef(other), RDFS.comment, Literal("Checked by hand.")))

    _edit(folder, change)
    changes = ontology_edits.find_edits(folder)
    assert len(changes.lines()) == 2 and not changes.unsupported
    after = _apply(folder)
    assert after["classes_dict"][person]["labels"] == ["Human"]
    assert "Checked by hand." in after["classes_dict"][other]["comments"]
    for d in (before, after):
        for iri in (person, other):
            for f in ("labels", "name", "comments", "raw_axiom_triples"):
                d["classes_dict"][iri].pop(f)
    assert before == after


def test_the_result_exports_to_the_file_the_user_saved(folder) -> None:
    """Add, move, rename, describe and delete at once; then nothing is left to apply."""
    data = _json(folder)
    person, archive = GEN + "TRL0002", GEN + "TRL0007"
    moved = next(i for i in data["classes_dict"] if i not in (person, archive)
                 and person not in _children(data, i) and archive not in [p["iri"] for p in
                                                                          data["classes_dict"][i]["superclasses"]])
    new = URIRef(GEN + "Reviewer")

    def change(g):
        g.remove((URIRef(archive), None, None))
        g.remove((None, None, URIRef(archive)))
        g.remove((URIRef(moved), RDFS.subClassOf, None))
        g.add((URIRef(moved), RDFS.subClassOf, new))
        g.add((new, RDF.type, OWL.Class))
        g.add((new, RDFS.label, Literal("Reviewer")))
        g.add((new, RDFS.comment, Literal("Reads the protocol.")))
        g.add((new, RDFS.subClassOf, URIRef(person)))

    _edit(folder, change)
    out = ontology_edits.apply_edits(folder, folder.parent, ontology_edits.find_edits(folder))
    (out / "merged.owl").write_bytes((folder / "merged.owl").read_bytes())
    left = ontology_edits.find_edits(out)
    # Only the note saying who added the class differs.
    assert left.unsupported == ["removed: Reviewer sources 'added by the user'"] and not left.lines()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["parent_version"] == str(folder.resolve()) and manifest["source_ontologies"]


def test_deleting_a_class_lists_what_goes_with_it(folder) -> None:
    before = _json(folder)
    used = {d["iri"] for p in before["object_properties_dict"].values() for d in p["domain"] if d.get("iri")}
    iri = next(c for c in used if _children(before, c) and c in before["classes_dict"])
    kids = _children(before, iri)

    def change(g):
        g.remove((URIRef(iri), None, None))
        g.remove((None, None, URIRef(iri)))

    _edit(folder, change)
    changes = ontology_edits.find_edits(folder)
    assert list(changes.deleted) == [iri] and not changes.unsupported and not changes.parents
    assert sum("subClassOf" in e for e in changes.deleted[iri]) == len(kids)
    assert any("domain" in e for e in changes.deleted[iri])
    after = _apply(folder)
    assert iri not in json.dumps(after).replace(iri + "_", "")
    assert set(before["classes_dict"]) - set(after["classes_dict"]) == {iri}


def test_changing_an_address_keeps_everything_known_about_the_class(folder) -> None:
    data = _json(folder)
    old, new = GEN + "TRL0002", GEN + "Human"
    data["classes_dict"][old]["compact_description"] = "A human."
    folder_io.save_ontology(folder, data)

    def change(g):
        for s, p, o in list(g):
            if URIRef(old) in (s, o):
                g.remove((s, p, o))
                g.add((URIRef(new) if str(s) == old else s, p, URIRef(new) if str(o) == old else o))

    _edit(folder, change)
    changes = ontology_edits.find_edits(folder)
    assert changes.addresses == {old: new} and len(changes.lines()) == 1
    after = _apply(folder)
    assert after["classes_dict"][new]["compact_description"] == "A human."
    assert _children(after, new) == _children(data, old)
    assert f'"{old}"' not in json.dumps(after)


def test_changed_text_drops_only_that_short_description(folder) -> None:
    data = _json(folder)
    a, b = list(data["classes_dict"])[:2]
    for c in (a, b):
        data["classes_dict"][c]["compact_description"] = "Short."
    data["classes_dict"][a]["descriptions"] = ["First text.", "Second text."]
    folder_io.save_ontology(folder, data)

    def change(g):
        g.remove((URIRef(a), RDFS.comment, Literal("First text.")))
        g.add((URIRef(a), RDFS.comment, Literal("Better text.")))

    _edit(folder, change)
    after = _apply(folder)["classes_dict"]
    assert after[a]["descriptions"] == ["Better text.", "Second text."]
    assert "compact_description" not in after[a] and after[b]["compact_description"] == "Short."


def test_a_folder_from_before_the_untouched_copy_still_shows_edits(folder) -> None:
    for f in (folder_io.EXPORTED_OWL, folder_io.EXPORT_RECORD):
        (folder / f).unlink()
    assert not ontology_edits.find_edits(folder)
    _edit(folder, lambda g: g.remove((URIRef(GEN + "TRL0007"), None, None)))
    assert list(ontology_edits.find_edits(folder).deleted) == [GEN + "TRL0007"]


# --- everything else stops ----------------------------------------------------

def _restriction(g, data):
    rule = rdflib.BNode()
    g.add((rule, RDF.type, OWL.Restriction))
    g.add((rule, OWL.onProperty, URIRef(next(iter(data["object_properties_dict"])))))
    g.add((rule, OWL.someValuesFrom, URIRef(GEN + "TRL0002")))
    g.add((URIRef(GEN + "TRL0007"), RDFS.subClassOf, rule))


UNSUPPORTED = {
    "a rule": _restriction,
    "a new property": lambda g, d: g.add((URIRef(GEN + "sees"), RDF.type, OWL.ObjectProperty)),
    "a deleted property": lambda g, d: g.remove((URIRef(next(iter(d["object_properties_dict"]))), None, None)),
    "a property label": lambda g, d: g.add(
        (URIRef(next(iter(d["object_properties_dict"]))), RDFS.label, Literal("x"))),
    "an instance": lambda g, d: g.add((URIRef(GEN + "Ann"), RDF.type, URIRef(GEN + "TRL0002"))),
    "an equivalent class": lambda g, d: g.add(
        (URIRef(GEN + "TRL0002"), OWL.equivalentClass, URIRef(GEN + "TRL0007"))),
    "an import": lambda g, d: g.add(
        (URIRef("https://veerla-ramrao.ai/ontology/merged"), OWL.imports, URIRef("https://example.org/o"))),
    "another annotation": lambda g, d: g.add((URIRef(GEN + "TRL0002"), RDFS.seeAlso, Literal("note"))),
}


@pytest.mark.parametrize("what", UNSUPPORTED)
def test_an_unsupported_change_stops_everything_and_is_named(folder, capsys, tmp_path, what) -> None:
    from backend.app.cli.main import main

    before = {f.name: f.read_bytes() for f in folder.iterdir() if f.name != "merged.owl"}

    def change(g):
        UNSUPPORTED[what](g, _json(folder))
        g.remove((URIRef(GEN + "TRL0002"), RDFS.label, None))
        g.add((URIRef(GEN + "TRL0002"), RDFS.label, Literal("Human")))

    _edit(folder, change)
    assert ontology_edits.find_edits(folder).unsupported
    assert main(["apply-ontology-edits", "--input", str(folder), "--yes"]) == 1
    assert "Nothing was applied" in capsys.readouterr().err
    assert not list(tmp_path.glob("v*-edited"))
    assert {f.name: f.read_bytes() for f in folder.iterdir() if f.name != "merged.owl"} == before


def test_impossible_parents_are_refused(folder) -> None:
    data = _json(folder)
    parent = next(i for i in data["classes_dict"] if _children(data, i))
    child = _children(data, parent)[0]
    with pytest.raises(OntologyEditError, match="below it"):
        ontology_edits.set_parents(data, parent, [child])
    with pytest.raises(OntologyEditError, match="not a class"):
        ontology_edits.set_parents(data, child, ["https://example.org/nowhere"])
    with pytest.raises(OntologyEditError, match="below it"):
        ontology_edits.set_parents(data, parent, [parent])


def test_both_files_changed_asks_which_one(folder) -> None:
    data = _json(folder)
    data["classes_dict"].popitem()
    folder_io.write_merged_json(folder, data)
    assert folder_io.load_version_folder(folder) == data  # merged.json alone is the truth
    _edit(folder, lambda g: g.remove((URIRef(GEN + "TRL0007"), None, None)))
    with pytest.raises(OntologyEditError, match="Both"):
        folder_io.load_version_folder(folder)


def test_rejecting_a_class_moves_its_children_up(folder) -> None:
    """The edit the review screen will offer."""
    data = _json(folder)
    top = next(i for i in data["classes_dict"] if _children(data, i))
    mid = _children(data, top)[0]
    kid = next(i for i in data["classes_dict"] if i not in (top, mid) and i not in _children(data, top)
               and not _children(data, i))
    ontology_edits.set_parents(data, mid, [top])
    ontology_edits.set_parents(data, kid, [mid])
    other = copy.deepcopy(data)
    ontology_edits.reject_class(data, mid)
    assert ontology_edits.named_parents(data["classes_dict"][kid]) == [top] and mid not in data["classes_dict"]
    ontology_edits.set_parents(other, mid, [top, next(i for i in other["classes_dict"]
                                                      if i not in (top, mid, kid) and not _children(other, i))])
    with pytest.raises(OntologyEditError, match="several parents"):
        ontology_edits.reject_class(other, mid)


# --- source ontologies --------------------------------------------------------

def test_every_build_names_its_source_ontologies(folder) -> None:
    sources = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["source_ontologies"]
    assert len(sources) > 1 and all(s["name"].startswith("trials_ontology.zip::") and len(s["sha256"]) == 64
                                    for s in sources)
    child = folder.parent / "child"
    child.mkdir()
    versioning.write_manifest(child, operation="prune-expand", parent_version=folder)
    assert versioning.source_ontologies(child) == sources


# --- classes that left the ontology, in the database --------------------------

async def _rows(db, sql: str, **kw):
    from sqlalchemy import text

    async with db() as s:
        return [tuple(r) for r in (await s.execute(text(sql), kw)).all()]


async def _load(folder: Path, **choices):
    from backend.app.services.db_ontology_import import import_ontology_folder

    return await import_ontology_folder(folder, removed_class_choices=choices.get("choices"))


async def _entity(db, name: str, iri: str) -> None:
    from sqlalchemy import text

    async with db() as s:
        await s.execute(text(
            "INSERT INTO graphrag.entities (entity_identifier, name, normalized_name, class_id, iri, extra_metadata) "
            "SELECT :e, :n, lower(:n), id, :e, '{}' FROM graphrag.ontology_classes WHERE iri = :c"),
            {"e": f"urn:e:{name}", "n": name, "c": iri})
        await s.execute(text(
            "INSERT INTO graphrag.graph_relationships (source_node_type, source_node_id, target_node_type, "
            "target_node_id, predicate_iri, relationship_type, relationship_source, graph_version, extra_metadata) "
            "SELECT 'entity', e.id, 'ontology_class', e.class_id, 'rdf:type', 'type', 'DOCUMENT_EXTRACTION', 1, '{}' "
            "FROM graphrag.entities e WHERE e.entity_identifier = :e"), {"e": f"urn:e:{name}"})


def _without(folder: Path, *iris: str) -> dict:
    data = _json(folder)
    for i in iris:
        ontology_edits.delete_class(data, i)
    return data


def _family(data: dict) -> tuple[str, str]:
    """A class without children and its only parent."""
    for iri, rec in data["classes_dict"].items():
        parents = ontology_edits.named_parents(rec)
        if len(parents) == 1 and parents[0] in data["classes_dict"] and not _children(data, iri):
            return iri, parents[0]
    raise AssertionError("no such class")


async def _snapshot(db) -> list:
    return [await _rows(db, f"SELECT md5(string_agg(t::text, '|' ORDER BY t::text)) FROM graphrag.{t} t")
            for t in ("ontology_classes", "ontology_object_properties", "ontology_instances", "entities",
                      "graph_relationships")]


async def test_a_used_class_needs_a_decision_and_can_move_to_its_parent(db, scripted, folder) -> None:
    from backend.app.services.ontology_removals import RemovedClassesInUse

    iri, parent = _family(_json(folder))
    await _load(folder)
    await _entity(db, "Ann", iri)
    folder_io.save_ontology(folder, _without(folder, iri))
    before = await _snapshot(db)
    with pytest.raises(RemovedClassesInUse, match="database is unchanged") as stop:
        await _load(folder)
    assert f"{iri}=keep" in str(stop.value) and f"{iri}={parent}" in str(stop.value)
    with pytest.raises(RemovedClassesInUse, match="not possible"):
        await _load(folder, choices={iri: "https://example.org/elsewhere"})
    assert await _snapshot(db) == before
    done = await _load(folder, choices={iri: "parent"})
    assert (done.classes_removed, done.entities_moved) == (1, 1)
    assert await _rows(db, "SELECT e.entity_identifier, c.iri FROM graphrag.entities e JOIN "
                           "graphrag.ontology_classes c ON c.id = e.class_id") == [("urn:e:Ann", parent)]
    assert await _rows(db, "SELECT c.iri FROM graphrag.graph_relationships r JOIN graphrag.ontology_classes c "
                           "ON c.id = r.target_node_id WHERE r.predicate_iri = 'rdf:type'") == [(parent,)]


async def test_a_kept_class_returns_to_the_ontology_in_a_new_folder(db, scripted, folder) -> None:
    iri, _parent = _family(_json(folder))
    full = _json(folder)
    await _load(folder)
    await _entity(db, "Ann", iri)
    folder_io.save_ontology(folder, _without(folder, iri))
    await _load(folder, choices={"all": "keep"})
    (kept,) = folder.parent.glob("v*-edited")
    assert _json(kept)["classes_dict"][iri] == full["classes_dict"][iri]
    assert iri not in _json(folder)["classes_dict"]
    assert await _rows(db, "SELECT count(*) FROM graphrag.ontology_classes WHERE iri = :i", i=iri) == [(1,)]


async def test_a_table_link_counts_as_use_and_a_missing_parent_is_skipped(db, scripted, folder) -> None:
    from sqlalchemy import text

    from backend.app.services.ontology_removals import RemovedClassesInUse

    data = _json(folder)
    grand, parent, iri = (GEN + n for n in ("Grand", "Parent", "Leaf"))
    for c, p in ((grand, []), (parent, [grand]), (iri, [parent])):
        ontology_edits.add_class(data, c, labels=[c[-5:]], comments=[], parents=p)
    folder_io.save_ontology(folder, data)
    await _load(folder)
    async with db() as s:
        await s.execute(text(
            "INSERT INTO graphrag.graph_relationships (source_node_type, source_node_id, target_node_type, "
            "target_node_id, predicate_iri, relationship_type, relationship_source, graph_version, extra_metadata) "
            "SELECT 'intelligence_artifact', gen_random_uuid(), 'ontology_class', id, 'about', t, "
            "'DOCUMENT_EXTRACTION', 1, '{}' FROM graphrag.ontology_classes, unnest(ARRAY['tableColumn','tableMetric']) t "
            "WHERE iri = :i"), {"i": iri})
    folder_io.save_ontology(folder, _without(folder, iri, parent))
    with pytest.raises(RemovedClassesInUse) as stop:
        await _load(folder)
    assert f"{iri}={grand}" in str(stop.value) and f"<{parent}>" not in str(stop.value)
    await _load(folder, choices={iri: grand})
    assert await _rows(db, "SELECT c.iri, r.relationship_type FROM graphrag.graph_relationships r JOIN "
                           "graphrag.ontology_classes c ON c.id = r.target_node_id WHERE predicate_iri = 'about' "
                           "ORDER BY 2") == [(grand, "tableColumn"), (grand, "tableMetric")]


async def test_a_class_named_in_the_settings_cannot_be_removed(db, scripted, folder, monkeypatch) -> None:
    from backend.app.services import ontology_removals

    iri, _ = _family(_json(folder))
    await _load(folder)
    label = _json(folder)["classes_dict"][iri]["labels"][0]
    monkeypatch.setattr(ontology_removals, "_required_by_settings",
                        lambda: {ontology_removals._norm(label): "extraction.concept_class_roots"})
    folder_io.save_ontology(folder, _without(folder, iri))
    with pytest.raises(ontology_removals.RemovedClassesInUse, match="extraction.concept_class_roots"):
        await _load(folder, choices={"all": "parent"})


async def test_an_edited_class_reaches_the_database(db, scripted, folder) -> None:
    iri, parent = _family(_json(folder))
    await _load(folder)
    data = _json(folder)
    ontology_edits.set_text(data, iri, "label", data["classes_dict"][iri]["labels"], ["Renamed"])
    ontology_edits.set_parents(data, iri, [])
    folder_io.save_ontology(folder, data)
    done = await _load(folder)
    assert done.classes_embedded == 1  # only the one whose text changed
    assert await _rows(db, "SELECT label FROM graphrag.ontology_classes WHERE iri = :i", i=iri) == [("Renamed",)]
    assert await _rows(db, "SELECT 1 FROM graphrag.graph_relationships r JOIN graphrag.ontology_classes c "
                           "ON c.id = r.source_node_id WHERE c.iri = :i", i=iri) == []
    assert (await _load(folder)).classes_embedded == 0


async def test_a_load_that_fails_changes_nothing(db, scripted, folder, monkeypatch) -> None:
    from backend.app.services import db_ontology_import

    iri, _ = _family(_json(folder))
    await _load(folder)
    before = await _snapshot(db)
    data = _without(folder, iri)
    ontology_edits.add_class(data, GEN + "Extra", labels=["Extra"], comments=[], parents=[])
    folder_io.save_ontology(folder, data)

    class Killed(BaseException):
        pass

    async def killed(*_a):
        raise Killed

    monkeypatch.setattr(db_ontology_import, "_apply_primary_classes", killed)
    with pytest.raises(Killed):
        await _load(folder)
    assert await _snapshot(db) == before
