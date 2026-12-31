"""Source-class relation pass: duplicates ACROSS source ontologies.

Covers primary tiering (veerla-ramrao > core > domain), declared
owl:equivalentClass without an LLM, the judge path + its disk cache,
subclass guards (cycle / disjoint), report-only mode, and the Stage 1/2/4
consumers (label index, Stage-2 view folding, OWL round-trip).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.services import source_class_relations as scr

FOAF_PERSON = "http://xmlns.com/foaf/0.1/Person"
TRIAL_PERSON = "https://example.org/yegi-test/trials/general.owl#TRL400076"
FOAF_ORG = "http://xmlns.com/foaf/0.1/Organization"
ORG_ORG = "http://www.w3.org/ns/org#Organization"
VIAO_EVENT = "https://veerla-ramrao.ai/ontology/intelligence-artifact#Event"
DC_EVENT = "https://veerla-ramrao.ai/ontology/domain-concepts#Event"
TRIAL_EVENT = "https://example.org/yegi-test/trials/general.owl#TRL400004"
TRIAL_AGENT = "https://example.org/yegi-test/trials/general.owl#TRL400064"
TRIAL_PATIENT = "https://example.org/yegi-test/trials/general.owl#Patient"


def _cls(iri, name, sources, *, desc="", supers=(), eq=(), label=None, disjoint=()):
    ns = iri.rsplit("#", 1)[0] + "#" if "#" in iri else iri.rsplit("/", 1)[0] + "/"
    rec = {
        "name": name, "iri": iri, "namespace": ns,
        "labels": [label] if label else [], "comments": [desc] if desc else [],
        "superclasses": [{"kind": "entity", "iri": s, "name": s.rsplit("#", 1)[-1]} for s in supers],
        "equivalent_to": [{"kind": "entity", "iri": e, "name": e.rsplit("/", 1)[-1]} for e in eq],
        "sources": list(sources),
    }
    if disjoint:
        rec["annotations"] = {scr.OWL_DISJOINT: list(disjoint)}
    return rec


def _onto() -> dict:
    c = {
        FOAF_PERSON: _cls(FOAF_PERSON, "Person", ["foaf.rdf"]),
        TRIAL_PERSON: _cls(TRIAL_PERSON, "TRL400076", ["trials.zip::general.owl"], label="Person",
                          desc="A human being", supers=[TRIAL_AGENT]),
        TRIAL_AGENT: _cls(TRIAL_AGENT, "TRL400064", ["trials.zip::general.owl"], label="Agent"),
        FOAF_ORG: _cls(FOAF_ORG, "Organization", ["foaf.rdf"]),
        ORG_ORG: _cls(ORG_ORG, "Organization", ["org.ttl"], eq=[FOAF_ORG]),
        VIAO_EVENT: _cls(VIAO_EVENT, "Event", ["viao_intelligence_artifact_ontology_v2.owl"]),
        DC_EVENT: _cls(DC_EVENT, "Event", ["domain_concepts.owl"]),
        TRIAL_EVENT: _cls(TRIAL_EVENT, "TRL400004", ["trials.zip::general.owl"], label="Event"),
        TRIAL_PATIENT: _cls(TRIAL_PATIENT, "Patient", ["trials.zip::general.owl"]),
    }
    return {"classes_dict": c, "object_properties_dict": {}, "data_properties_dict": {},
            "instances_dict": {}}


class FakeRouter:
    """Judge stub: answers from a {frozenset(labels-or-iris): relation} table."""

    def __init__(self, answers: dict[tuple[str, str], str], model: str = "judge-x",
                 task: bool = True) -> None:
        self.answers = answers
        self.calls = 0
        self.model = model
        self.task = task

    def task_spec(self, name):
        if not self.task or name != scr.TASK:
            raise KeyError(name)
        return {"model": self.model, "enabled": True, "pairs_per_call": 50}

    async def chat(self, task, *, system, user):
        self.calls += 1
        import re

        decisions = []
        for m in re.finditer(r'^(\d+)\. A="([^"]*)" \[from ([^;]*);.*?\n   B="([^"]*)" \[from ([^;]*);',
                             user, re.M):
            i, al, asrc, bl, bsrc = m.groups()
            flip = {"a_subclass_of_b": "b_subclass_of_a", "b_subclass_of_a": "a_subclass_of_b"}
            if (asrc, bsrc) in self.answers:
                rel = self.answers[(asrc, bsrc)]
            elif (bsrc, asrc) in self.answers:
                rel = self.answers[(bsrc, asrc)]
                rel = flip.get(rel, rel)
            else:
                rel = "unrelated"
            decisions.append({"id": int(i), "relation": rel, "reason": "stub"})
        return SimpleNamespace(text=json.dumps({"decisions": decisions}))


class NoEmbed:
    model = "none"


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("GRAPHRAG_CACHE_ROOT", str(tmp_path / "cache"))


async def _run(onto, router, **kw):
    async def _no_emb(*a, **k):
        return []
    import backend.app.services.source_class_relations as m
    orig = m.embedding_candidates
    m.embedding_candidates = _no_emb
    try:
        return await scr.run_source_class_relations(onto, router, embedder=NoEmbed(),
                                                    log=lambda *_: None, **kw)
    finally:
        m.embedding_candidates = orig


# ------------------------------------------------------------- primary order


def test_primary_tiering_vrr_then_core_order_then_domain():
    o = _onto()["classes_dict"]
    usage: dict = {}
    key = lambda i: scr.primary_sort_key(i, o[i], scr.DEFAULT_CORE_PRIORITY, usage)  # noqa: E731
    assert min([TRIAL_PERSON, FOAF_PERSON], key=key) == FOAF_PERSON          # core > domain
    assert min([ORG_ORG, FOAF_ORG], key=key) == FOAF_ORG                    # foaf before org
    assert min([TRIAL_EVENT, DC_EVENT, VIAO_EVENT], key=key) == VIAO_EVENT   # vrr first, viao file first
    assert min([TRIAL_EVENT, DC_EVENT], key=key) == DC_EVENT


def test_domain_tie_broken_by_usage_then_iri():
    a = _cls("http://a.example/X#Thing1", "Gene", ["a.owl"])
    b = _cls("http://b.example/Y#Thing2", "Gene", ["b.owl"])
    usage = {b["iri"]: 3}
    assert min([a["iri"], b["iri"]], key=lambda i: scr.primary_sort_key(
        i, {a["iri"]: a, b["iri"]: b}[i], scr.DEFAULT_CORE_PRIORITY, usage)) == b["iri"]
    assert min([a["iri"], b["iri"]], key=lambda i: scr.primary_sort_key(
        i, {a["iri"]: a, b["iri"]: b}[i], scr.DEFAULT_CORE_PRIORITY, {})) == a["iri"]


def _deprecated(rec, value="true"):
    rec.setdefault("annotations", {})[scr.OWL_DEPRECATED] = [value]
    return rec


def test_deprecated_class_is_never_primary_while_a_live_member_exists():
    # FIBO keeps retired names as stubs: owl:deprecated + equivalentClass to
    # the replacement. The stub must lose even when every other key favours it.
    live = _cls("https://spec.edmcouncil.org/fibo/ontology/FBC/FI/Underlier", "Underlier", ["fibo.rdf"])
    stub = _deprecated(_cls("http://xmlns.com/foaf/0.1/OldUnderlier", "OldUnderlier", ["foaf.rdf"]))
    vrr = _deprecated(_cls(scr.VRR_PREFIX + "x#Underlier", "Underlier", []))
    recs = {r["iri"]: r for r in (live, stub, vrr)}
    usage = {stub["iri"]: 50, vrr["iri"]: 50}          # stubs win core tier, vrr tier and usage
    key = lambda i: scr.primary_sort_key(i, recs[i], scr.DEFAULT_CORE_PRIORITY, usage)  # noqa: E731
    assert min(recs, key=key) == live["iri"]
    # Every member deprecated: one of them still has to be the primary.
    assert min([stub["iri"], vrr["iri"]], key=key) == vrr["iri"]
    # Values other than true do not count as deprecated.
    assert not scr.is_deprecated(_deprecated(_cls("http://a/X", "X", []), "false"))
    assert scr.is_deprecated(_deprecated(_cls("http://a/Y", "Y", []), "True"))


def test_group_of_deprecated_stubs_folds_into_the_live_class():
    onto = _onto()
    c = onto["classes_dict"]
    _deprecated(c[FOAF_PERSON])                          # core-tier copy is now a stub
    scr.apply_relations(onto, equivalent=[(TRIAL_PERSON, FOAF_PERSON)], subclass=[],
                        core_priority=scr.DEFAULT_CORE_PRIORITY)
    assert c[FOAF_PERSON][scr.PRIMARY_KEY] == TRIAL_PERSON
    assert c[TRIAL_PERSON][scr.PRIMARY_KEY] == TRIAL_PERSON


# ------------------------------------------------------------- candidates


def test_label_candidates_cross_namespace_only_and_skip_related():
    o = _onto()["classes_dict"]
    pairs = set(scr.label_candidates(o))
    assert tuple(sorted((FOAF_PERSON, TRIAL_PERSON))) in pairs
    assert tuple(sorted((VIAO_EVENT, DC_EVENT))) in pairs
    # Trial Person sits under Trial Agent: never a same-name pair, and same namespace anyway
    assert not any(TRIAL_AGENT in p for p in pairs)


@pytest.mark.asyncio
async def test_embedding_candidates_use_vectors_and_cache(tmp_path):
    o = _onto()["classes_dict"]
    iris = sorted(o)

    class Emb:
        model = "fake-emb"
        calls = 0

        async def embed(self, texts):
            Emb.calls += 1
            out = []
            for t in texts:
                v = np.zeros(4, dtype=np.float32)
                v[0 if ("patient" in t or "human" in t) else (1 + hash(t) % 3)] = 1.0
                out.append(v.tolist())
            return out

    pairs = await scr.embedding_candidates(o, embedder=Emb(), threshold=0.99, max_pairs=10,
                                           log=lambda *_: None)
    assert (TRIAL_PATIENT, TRIAL_PERSON) not in [(a, b) for a, b, _ in pairs]  # same namespace
    assert all(scr.namespace_of(a, o[a]) != scr.namespace_of(b, o[b]) for a, b, _ in pairs)
    n = Emb.calls
    await scr.embedding_candidates(o, embedder=Emb(), threshold=0.99, max_pairs=10, log=lambda *_: None)
    assert Emb.calls == n, "second run must reuse the cached vectors"
    assert iris  # silence unused


# ------------------------------------------------------------- whole pass


@pytest.mark.asyncio
async def test_declared_equivalence_needs_no_judge():
    onto = _onto()
    router = FakeRouter({}, task=False)
    rep = await _run(onto, router)
    assert router.calls == 0
    c = onto["classes_dict"]
    assert c[FOAF_ORG][scr.PRIMARY_KEY] == FOAF_ORG
    assert c[ORG_ORG][scr.PRIMARY_KEY] == FOAF_ORG
    assert ORG_ORG in scr._equivalent_iris(c[FOAF_ORG]), "made reciprocal"
    assert rep["counts"]["equivalence_groups"] == 1
    assert scr.PRIMARY_KEY not in c[FOAF_PERSON]  # not judged without the task


@pytest.mark.asyncio
async def test_judged_equivalent_subclass_and_different():
    onto = _onto()
    router = FakeRouter({
        ("foaf.rdf", "trials.zip::general.owl"): "equivalent",                 # Person pair (foaf=A)
        ("domain_concepts.owl", "viao_intelligence_artifact_ontology_v2.owl"): "unrelated",
        ("trials.zip::general.owl", "domain_concepts.owl"): "a_subclass_of_b",  # Trial Event under DC Event
        ("trials.zip::general.owl", "viao_intelligence_artifact_ontology_v2.owl"): "related",
    })
    rep = await _run(onto, router)
    c = onto["classes_dict"]
    assert c[TRIAL_PERSON][scr.PRIMARY_KEY] == FOAF_PERSON
    assert c[FOAF_PERSON][scr.PRIMARY_KEY] == FOAF_PERSON
    assert scr.PRIMARY_KEY not in c[VIAO_EVENT] and scr.PRIMARY_KEY not in c[DC_EVENT]
    assert DC_EVENT in scr.superclass_iris(c[TRIAL_EVENT])
    assert rep["counts"]["subclass_added"] == 1
    # both classes kept -- nothing is deleted
    assert set(c) == set(_onto()["classes_dict"])


@pytest.mark.asyncio
async def test_decisions_are_cached_per_pair():
    answers = {("foaf.rdf", "trials.zip::general.owl"): "equivalent"}
    r1 = FakeRouter(answers)
    await _run(_onto(), r1)
    assert r1.calls >= 1
    r2 = FakeRouter(answers)
    onto = _onto()
    await _run(onto, r2)
    assert r2.calls == 0
    assert onto["classes_dict"][TRIAL_PERSON][scr.PRIMARY_KEY] == FOAF_PERSON


@pytest.mark.asyncio
async def test_report_only_leaves_ontology_untouched():
    onto = _onto()
    before = copy.deepcopy(onto)
    rep = await _run(onto, FakeRouter({("foaf.rdf", "trials.zip::general.owl"): "equivalent"}), apply_changes=False)
    assert onto == before
    assert rep["applied"] is False
    assert rep["counts"]["equivalence_groups"] == 2  # Person (judged) + Organization (declared)


def test_subclass_guards_cycle_and_disjoint():
    onto = _onto()
    c = onto["classes_dict"]
    # cycle: Trial Agent under Trial Person while Person is already under Agent
    rep = scr.apply_relations(onto, equivalent=[], subclass=[(TRIAL_AGENT, TRIAL_PERSON)],
                              core_priority=scr.DEFAULT_CORE_PRIORITY)
    assert rep["subclass_refused"][0]["reason"] == "would create a cycle"
    # disjoint: Person declared disjoint with Organization
    c[FOAF_PERSON]["annotations"] = {scr.OWL_DISJOINT: [FOAF_ORG]}
    rep = scr.apply_relations(onto, equivalent=[], subclass=[(FOAF_PERSON, FOAF_ORG)],
                              core_priority=scr.DEFAULT_CORE_PRIORITY)
    assert rep["subclass_refused"][0]["reason"] == "contradicts owl:disjointWith"
    assert FOAF_ORG not in scr.superclass_iris(c[FOAF_PERSON])


def test_transitive_groups_get_one_primary():
    onto = _onto()
    rep = scr.apply_relations(onto, equivalent=[(TRIAL_EVENT, DC_EVENT), (DC_EVENT, VIAO_EVENT)],
                              subclass=[], core_priority=scr.DEFAULT_CORE_PRIORITY)
    c = onto["classes_dict"]
    assert {c[i][scr.PRIMARY_KEY] for i in (TRIAL_EVENT, DC_EVENT, VIAO_EVENT)} == {VIAO_EVENT}
    assert len(rep["groups"]) == 1


# ------------------------------------------------------------- consumers


def test_label_index_prefers_primary_over_load_order():
    from backend.app.helpers.ontology_pruning import _build_label_to_iri_index

    onto = _onto()
    c = onto["classes_dict"]
    # the test ontology's Person loaded FIRST would win "person" today
    ordered = {TRIAL_PERSON: c[TRIAL_PERSON], **{k: v for k, v in c.items() if k != TRIAL_PERSON}}
    assert _build_label_to_iri_index(ordered)["person"] == TRIAL_PERSON
    scr.apply_relations(onto, equivalent=[(FOAF_PERSON, TRIAL_PERSON)], subclass=[],
                        core_priority=scr.DEFAULT_CORE_PRIORITY)
    assert _build_label_to_iri_index(ordered)["person"] == FOAF_PERSON


def test_stage2_view_folds_secondaries_into_primary():
    from backend.app.services.pipeline_llm import _fold_equivalents

    onto = _onto()
    scr.apply_relations(onto, equivalent=[(FOAF_PERSON, TRIAL_PERSON)], subclass=[],
                        core_priority=scr.DEFAULT_CORE_PRIORITY)
    c = onto["classes_dict"]
    view = {TRIAL_PERSON: {"label": "Person"}, TRIAL_AGENT: {"label": "Agent"}}
    out = _fold_equivalents(view, c, compact=True)
    assert TRIAL_PERSON not in out
    assert FOAF_PERSON in out and out[FOAF_PERSON]["also_known_as"] == ["Person"]


def test_primary_survives_owl_round_trip(tmp_path: Path):
    from backend.app.services import ontology_export
    from backend.app.services.ontology_io import OntologySource, load_ontology_files

    onto = _onto()
    scr.apply_relations(onto, equivalent=[(FOAF_PERSON, TRIAL_PERSON)], subclass=[],
                        core_priority=scr.DEFAULT_CORE_PRIORITY)
    out = tmp_path / "m.owl"
    ontology_export.write_owl(onto, out)
    text = out.read_text()
    assert "primaryClass" in text
    loaded = load_ontology_files([OntologySource(label="m.owl", path=out, working_dir=tmp_path)])
    rec = loaded["classes_dict"].get(TRIAL_PERSON)
    assert rec is not None and rec.get(scr.PRIMARY_KEY) == FOAF_PERSON


def test_protected_class_never_gains_a_parent():
    onto = _onto()
    c = onto["classes_dict"]
    rep = scr.apply_relations(
        onto, equivalent=[], subclass=[(VIAO_EVENT, DC_EVENT), (TRIAL_EVENT, VIAO_EVENT)],
        core_priority=scr.DEFAULT_CORE_PRIORITY,
        protected_prefixes=("https://veerla-ramrao.ai/ontology/", "http://xmlns.com/foaf/0.1/"))
    assert [r["reason"] for r in rep["subclass_refused"]] == ["protected class: no new parent"]
    assert DC_EVENT not in scr.superclass_iris(c[VIAO_EVENT])
    # a protected class may still be the PARENT
    assert VIAO_EVENT in scr.superclass_iris(c[TRIAL_EVENT])


# --- source ontologies, not namespaces (M9) ----------------------------------------

def _src(label: str, *sources: str) -> dict:
    return {"labels": [label], "sources": list(sources), "superclasses": []}


def test_one_archive_folder_is_one_source_ontology_whatever_its_namespaces():
    from backend.app.services import source_class_relations as scr

    classes = {
        "https://spec.edmcouncil.org/fibo/ontology/FND/A/Party": _src("Party", "f.zip::fibo/FND/A.rdf", "finance-origins.owl"),
        "https://spec.edmcouncil.org/fibo/ontology/BE/B/Party": _src("Party", "f.zip::fibo/BE/B.rdf", "finance-origins.owl"),
        "https://www.omg.org/spec/Commons/Parties/Party": _src("Party", "f.zip::commons/Parties.rdf", "finance-origins.owl"),
        "https://example.org/core#Party": _src("Party", "core.owl", "finance-origins.owl"),
    }
    groups = scr.source_groups(classes)
    assert groups["https://spec.edmcouncil.org/fibo/ontology/FND/A/Party"] == {"f.zip::fibo"}  # origins only annotates
    pairs = scr.label_candidates(classes)
    fibo = [p for p in pairs if all("edmcouncil" in x for x in p)]
    assert fibo == []  # FIBO's own look-alikes are kept apart
    assert ("https://example.org/core#Party", "https://www.omg.org/spec/Commons/Parties/Party") in pairs
    assert len(pairs) == 5  # 2 FIBO x (Commons, core) + Commons x core


def test_the_report_says_how_many_look_alikes_the_cap_dropped():
    import asyncio

    import numpy as np

    from backend.app.services import source_class_relations as scr

    classes = {f"https://a.org/{i}": _src(f"A{i}", "a.owl") for i in range(4)}
    classes |= {f"https://b.org/{i}": _src(f"B{i}", "b.owl") for i in range(4)}

    class Same:
        model = "fake"

        async def embed(self, texts):
            return [np.ones(4, dtype=np.float32) / 2 for _ in texts]

    counts: dict = {}
    import backend.app.services.semantic_grouping as sg

    async def embed_compact(embedder, texts):
        return await embedder.embed(texts)

    old = sg._embed_compact
    sg._embed_compact = embed_compact
    try:
        out = asyncio.run(scr.embedding_candidates(classes, embedder=Same(), threshold=0.5, max_pairs=3,
                                                   log=lambda _: None, counts=counts))
    finally:
        sg._embed_compact = old
    assert len(out) == 3
    assert counts["embedding_found"] == 16 and counts["embedding_dropped_by_cap"] == 13  # 4 x 4 across, none within


# ------------------------------------------------- the rule the judge is asked


def test_the_rule_is_general_and_one_text_for_every_model():
    from backend.app.services.prompts import source_class_relation_judge
    from backend.app.services.prompts_deepseek import deepseek_source_class_relation_judge

    system, _ = source_class_relation_judge([])
    assert deepseek_source_class_relation_judge([])[0] == system
    for relation in scr.RELATIONS:
        assert relation in system
    words = set(system.lower().replace(",", " ").replace(".", " ").split())
    # Terms of the domains the tests use as examples: a rule that names one is a special case.
    assert not words & {"finance", "financial", "interest", "cash", "salary", "wage", "wages", "segment", "company",
                        "tax", "expense", "asset", "drug", "patient", "disease", "vehicle"}


def test_a_changed_rule_asks_again():
    payload = {"a": {"label": "x"}, "b": {"label": "y"}}
    assert scr._decision_cache_path("m", "rule 1", payload) != scr._decision_cache_path("m", "rule 2", payload)


async def test_siblings_and_related_pairs_are_reported_and_never_linked():
    onto = _onto()

    class Router(FakeRouter):
        async def chat(self, task, *, system, user):
            got = json.loads((await super().chat(task, system=system, user=user)).text)["decisions"]
            for d in got:
                d.update(relation="siblings", common_parent="Occurrence")
            return SimpleNamespace(text=json.dumps({"decisions": got}))

    before = {i: list(c["superclasses"]) for i, c in onto["classes_dict"].items()}
    rep = await _run(onto, Router({}))
    assert rep["judged"] and all(j["common_parent"] == "Occurrence" for j in rep["judged"])
    assert not rep["subclass_added"] and before == {i: c["superclasses"] for i, c in onto["classes_dict"].items()}


def test_the_main_class_the_sources_name_wins_within_a_tier():
    a, b = "https://veerla-ramrao.ai/x#a", "https://veerla-ramrao.ai/x#b"  # by address alone, a would win
    onto = {"classes_dict": {a: {**_cls(a, "A", ["one.owl"], eq=[b]), scr.PRIMARY_KEY: b}, b: _cls(b, "B", ["two.owl"])}}
    done = scr.apply_relations(onto, equivalent=[(a, b)], subclass=[], core_priority=())
    assert done["groups"][0]["primary"] == b
