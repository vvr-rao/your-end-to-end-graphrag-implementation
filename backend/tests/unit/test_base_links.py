"""New classes against the classes that were there before them (prebuilt/base_links.py)."""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from backend.app.prebuilt import base_links
from backend.app.services import source_class_relations as scr

B, N = "https://ex.org/base#", "https://ex.org/new#"


def _c(iri: str, label: str, desc: str = "", parent: str | None = None, alts=(), **more) -> dict:
    return {"iri": iri, "name": label, "labels": [label], "compact_description": desc,
            "superclasses": [{"iri": parent}] if parent else [], "sources": [iri.split("#")[0]],
            "annotations": {"http://www.w3.org/2004/02/skos/core#altLabel": list(alts)}, **more}


def _classes(*recs: dict) -> dict:
    return {r["iri"]: r for r in recs}


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAPHRAG_CACHE_ROOT", str(tmp_path / "cache"))


class Embed:
    model = "none"


class Judge:
    def __init__(self, said: dict[tuple[str, str], str]) -> None:
        self.said, self.users = said, []

    def task_spec(self, name):
        return {"model": "judge", "enabled": True, "pairs_per_call": 2}

    async def chat(self, task, *, system, user):
        self.users.append(user)
        out = []
        for i, a, b in re.findall(r'^(\d+)\. A="([^"]*)".*?\n   B="([^"]*)"', user, re.M):
            out.append({"id": int(i), "relation": self.said.get((a, b), "unrelated"), "reason": "stub",
                        "common_parent": "Pay" if self.said.get((a, b)) == "siblings" else None})
        return SimpleNamespace(text=json.dumps({"decisions": out}))


def _vectors(monkeypatch, near: dict[str, list[float]]):
    async def fake(_embedder, texts):
        return [near[t.split(":")[0].split(" (")[0]] for t in texts]

    monkeypatch.setattr("backend.app.services.semantic_grouping._embed_compact", fake)


async def test_a_new_class_meets_its_nearest_base_classes_with_both_descriptions(monkeypatch):
    classes = _classes(_c(B + "Car", "Car", "A road vehicle with four wheels."), _c(B + "Tree", "Tree", "A tall plant."),
                       _c(N + "Automobile", "Automobile", "A road vehicle for a few people."))
    _vectors(monkeypatch, {"car": [1, 0], "tree": [0, 1], "automobile": [0.7, 0.3]})
    judge = Judge({("Automobile", "Car"): "equivalent", ("Car", "Automobile"): "equivalent"})
    got = await base_links.relate(judge, classes, [N + "Automobile"], embedder=Embed(), log=lambda *_: None)
    assert [(x["a"], x["relation"], x["b"]) for x in got["links"]] == [(N + "Automobile", "equivalent", B + "Car")]
    assert got["judged"] == 1  # the tree is not near enough to ask about
    assert "four wheels" in judge.users[0] and "a few people" in judge.users[0]


def test_word_order_and_other_names_are_candidates_without_embeddings():
    classes = _classes(_c(B + "1", "Certificate of birth"), _c(B + "2", "Doctor", alts=["medical practitioner"]),
                       _c(N + "1", "BirthCertificate"), _c(N + "2", "MedicalPractitioner"), _c(N + "3", "River"))
    pairs = base_links.candidates(classes, [N + "1", N + "2", N + "3"])
    assert [(a, b) for a, b, _ in pairs] == [(N + "1", B + "1"), (N + "2", B + "2")]


def test_a_class_already_under_the_other_is_not_asked_and_a_group_is_asked_once():
    classes = _classes(_c(B + "Main", "Physician"), _c(B + "Second", "Doctor", primary_class_iri=B + "Main"),
                       _c(N + "Doctor", "Doctor"), _c(N + "Physician", "Physician", parent=B + "Main"))
    pairs = base_links.candidates(classes, [N + "Doctor", N + "Physician"])
    assert [(a, b) for a, b, _ in pairs] == [(N + "Doctor", B + "Main")]


def _judged(classes: dict, *rows: tuple[str, str, float, str]) -> dict:
    return base_links.decide(classes, [(a, b, s, {"relation": r, "reason": "", "common_parent": "Pay"})
                                       for a, b, s, r in rows], (B + "Core",))


def test_only_equivalent_and_a_kind_of_link():
    classes = _classes(_c(B + "x", "X"), _c(B + "y", "Y"), _c(N + "n", "N"), _c(N + "m", "M"))
    got = _judged(classes, (N + "n", B + "x", .9, "siblings"), (N + "n", B + "y", .8, "related"),
                  (N + "m", B + "x", .7, "a_subclass_of_b"), (N + "m", B + "y", .6, "b_subclass_of_a"))
    assert [(x["a"], x["relation"], x["b"]) for x in got["links"]] == [
        (N + "m", "a kind of", B + "x"), (B + "y", "a kind of", N + "m")]
    assert [x["relation"] for x in got["apart"]] == ["siblings", "related"]


def test_a_new_class_never_joins_two_base_classes_and_a_protected_one_gains_no_parent():
    classes = _classes(_c(B + "x", "X"), _c(B + "y", "Y"), _c(B + "Core", "Core"), _c(N + "n", "N"), _c(N + "m", "M"))
    got = _judged(classes, (N + "n", B + "x", .7, "equivalent"), (N + "n", B + "y", .9, "equivalent"),
                  (N + "m", B + "Core", .9, "b_subclass_of_a"))
    assert [(x["a"], x["b"]) for x in got["links"]] == [(N + "n", B + "y")]
    assert sorted(x["not_linked"] for x in got["apart"]) == ["already the same as Y", "protected class: no new parent"]


# ---------------------------------------------- the real judge's answers, recorded


def _recorded() -> dict:
    from pathlib import Path

    return json.loads((Path(__file__).parents[1] / "fixtures" / "class_relation_answers.json").read_text("utf-8"))


def test_the_recorded_answers_are_to_the_rule_in_use():
    """A changed rule needs its example answers asked again (cents), not assumed."""
    import hashlib

    from backend.app.services.prompts import source_class_relation_judge

    assert _recorded()["rule_sha256"] == hashlib.sha256(source_class_relation_judge([])[0].encode()).hexdigest()


async def test_the_general_rule_decides_the_examples_of_several_domains():
    """What the judge really answered, taken through `confirm`: one rule, with no
    special case for any of the domains."""
    pairs = _recorded()["pairs"]
    said = {(p["a"]["label"], p["b"]["label"]): p["answer"] for p in pairs}
    swapped = {(p["b"]["label"], p["a"]["label"]): p["swapped"]["relation"] for p in pairs}
    classes = {x["label"]: _c(x["label"], x["label"], x["description"]) for p in pairs for x in (p["a"], p["b"])}
    judge = Judge(swapped)
    done = await base_links.confirm(judge, judge.task_spec(""), classes, said, (), log=lambda *_: None)
    got = {k: v["relation"] for k, v in done.items()}
    # one covers more than the other
    assert got["FinancialExpense", "Interest expense"] == got["FinancingCost", "Interest expense"] == "b_subclass_of_a"
    assert got["Bicycle", "Vehicle"] == "a_subclass_of_b" and got["Tree", "Oak"] == "b_subclass_of_a"
    # side by side, or connected without being a kind of
    assert got["Violin", "Cello"] == "siblings" and got["CashEquivalent", "Cash"] == "related"
    assert got["Engine", "Car"] == got["Vaccination", "Immunity"] == "related"
    assert got["River", "Copyright"] == "unrelated"
    # the base defines Wages as all pay to employees, so a salary is one kind of it
    assert got["Salary", "Wages"] == "a_subclass_of_b"
    # never the same class; the second one is not even linked
    assert got["FinancialStatementSegment", "OperatingSegment"] == "b_subclass_of_a"
    assert got["ReportableSegment", "OperatingSegment"] == "unconfirmed"
    assert got["TaxProvision", "IncomeTax"] == "unconfirmed"  # same one way round, related the other


async def test_a_link_needs_the_same_answer_with_the_classes_swapped():
    classes = _classes(_c("a", "A"), _c("b", "B"), _c("c", "C"))
    said = {("a", "b"): {"relation": "a_subclass_of_b", "reason": "r"}, ("a", "c"): {"relation": "equivalent", "reason": "r"},
            ("b", "c"): {"relation": "related", "reason": "r"}}
    judge = Judge({("B", "A"): "b_subclass_of_a", ("C", "A"): "related"})
    got = await base_links.confirm(judge, judge.task_spec(""), classes, said, (), log=lambda *_: None)
    assert [v["relation"] for v in got.values()] == ["a_subclass_of_b", "unconfirmed", "related"]


# ------------------------------------------------------------ the shipped links


def test_the_shipped_links_belong_to_the_approved_file_and_change_nothing_in_it(tmp_path):
    from rdflib import OWL, RDF, RDFS, Graph, URIRef

    from backend.app.prebuilt import build, catalog, statements

    p = catalog.load("finance")
    assert build.verify_approved(p) is None
    links = p.additions_links()
    added = {str(s) for s in Graph().parse(p.additions).subjects(RDF.type, OWL.Class)}
    path = tmp_path / "l.owl"
    assert statements.write_additions_links(p, path)
    g = Graph().parse(path)
    assert len(set(g.subject_objects(RDFS.subClassOf))) == len(links["a_kind_of"])
    for x in links["equivalent"]:
        assert x["class"] in added and (URIRef(x["class"]), OWL.equivalentClass, URIRef(x["main_class"])) in g
    assert all(x["reason"] for x in [*links["equivalent"], *links["a_kind_of"]])
    text = json.dumps(links)
    assert not [f["company"] for f in p.corpus()["files"] if re.search(rf"\b{re.escape(f['company'])}\b", text)]


def test_links_of_another_approved_file_are_not_used(tmp_path):
    import copy
    import dataclasses

    from backend.app.prebuilt import catalog, statements

    p = catalog.load("finance")
    other = copy.deepcopy(p.manifest)
    other["approved"]["sha256"] = "0" * 64
    q = dataclasses.replace(p, manifest=other)
    assert q.additions_links() == {} and not statements.write_additions_links(q, tmp_path / "l.owl")
