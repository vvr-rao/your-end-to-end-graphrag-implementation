"""`A (B)` links: two entities written together that nothing else joins."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from backend.app.services import bracket_links as bl
from backend.app.services.db_entity_extract import GRAPHRAG_RELATED_TO as REL
from backend.app.services.db_entity_extract import _normalize_name as norm
from backend.tests.unit.test_structured_db import _SAFE, DSN

IDX = bl.name_index([("Z", ["Zorbane"]), ("Q", ["quelithol"]), ("V", ["Port Velmar"]), ("T", ["Trondia"]),
                     ("H", ["Harkness Motors, Inc."]), ("M", ["Motors"])], norm)


def pairs(text, idx=IDX):
    return [(p.subject, p.object, p.written) for p in bl.find_pairs(text, idx, norm)]


@pytest.mark.parametrize("text,want", [
    ("Use Zorbane (quelithol) daily.", ("Z", "Q", "Zorbane (quelithol)")),
    ("**ZORBANE** (*quelithol*) tablets", ("Z", "Q", "ZORBANE (quelithol)")),
    ("[Document: ZORBANE (quelithol) -- label]", ("Z", "Q", "ZORBANE (quelithol)")),
    ("label -- Zorbane (quelithol)", ("Z", "Q", "Zorbane (quelithol)")),
    ("- Zorbane (quelithol)", ("Z", "Q", "Zorbane (quelithol)")),
    ("offices in Port Velmar (Trondia)", ("V", "T", "Port Velmar (Trondia)")),
    ("owner Harkness Motors, Inc. (Trondia)", ("H", "T", "Harkness Motors, Inc. (Trondia)")),
])
def test_a_bracket_pair_is_found_with_the_text_as_written(text, want):
    assert pairs(text) == [want]


@pytest.mark.parametrize("text", [
    "Zorbane (quelithol and Trondia)",             # not the whole bracket
    "Zorbane (quelithol, Trondia)", "Zorbane tablets (quelithol)",
    "Zorbane, quelithol", "Zorbane (unknown thing)", "nothing (quelithol)",
    "Zorbane (zorbane)",                           # the same entity
    "Zorbane: (quelithol)", "x (Zorbane) (quelithol)", "Zorbane\n(quelithol)",
])
def test_text_that_does_not_write_two_entities_together_gives_nothing(text):
    assert pairs(text) == []


def test_the_fullest_name_before_the_bracket_wins_and_a_pair_counts_once_per_text():
    assert pairs("Harkness Motors, Inc. (Trondia); Harkness Motors, Inc. (Trondia)") == [
        ("H", "T", "Harkness Motors, Inc. (Trondia)")]


def test_the_fullest_of_two_overlapping_names_wins():
    idx = bl.name_index([("M", ["Motors"]), ("H", ["Harkness Motors"]), ("T", ["Trondia"])], norm)
    assert pairs("Harkness Motors (Trondia)", idx) == [("H", "T", "Harkness Motors (Trondia)")]


def test_a_name_shared_by_two_entities_names_neither():
    idx = bl.name_index([("P1", ["Zorbane pen", "pen"]), ("P2", ["Tirex pen", "pen"]), ("Q", ["quelithol"])], norm)
    assert pairs("the pen (quelithol)", idx) == []
    assert pairs("Tirex pen (quelithol)", idx) == [("P2", "Q", "Tirex pen (quelithol)")]


def test_long_lines_keep_the_bracket_in_the_evidence():
    p, = bl.find_pairs("word " * 200 + "Zorbane (quelithol) " + "word " * 200, IDX, norm)
    assert "Zorbane (quelithol)" in p.evidence and len(p.evidence) <= 300


def test_any_other_relationship_takes_precedence_and_both_directions_are_one_link():
    ab = bl.find_pairs("Zorbane (quelithol)", IDX, norm)[0]
    ba = bl.find_pairs("quelithol (Zorbane)", IDX, norm)[0]
    both = [("c1", "d", "Z", "Q", ab), ("c2", "d", "Q", "Z", ba)]
    out = bl.claims(both, REL, set())
    assert [(c, s, o) for c, _, s, o, _ in out] == [("c1", "Z", "Q"), ("c2", "Z", "Q")]
    assert out[0][4]["relation"] == "written together with"
    assert out[0][4]["evidence"] == "Zorbane (quelithol)"
    assert out[0][4]["found_by"] == "bracket_pair"
    assert bl.claims(both, REL, {frozenset(("Q", "Z"))}) == []
    assert bl.claims([("c", "d", "Z", "Z", ab), ("c", "d", None, "Z", ab)], REL, set()) == []


@pytest.mark.parametrize("question", [
    "What does Zorbane block?", "What does Zorbane inhibit?",
    "What is written together with Zorbane?"])
def test_a_bracket_link_ranks_below_anything_that_states_a_relationship(question):
    from backend.app.services.retrieval import _rank_relationships
    from backend.app.services.retrieval_sql import GRAPHRAG_LOCATED_IN as TYPED
    edges = [
        {"subject": "Zorbane", "predicate": bl.RELATION, "object": "quelithol", "predicate_iri": REL,
         "support": 9, "found_by": bl.FOUND_BY},
        {"subject": "Zorbane", "predicate": "was tested against", "object": "Tirex", "predicate_iri": REL,
         "support": 2, "found_by": "pass1"},
        {"subject": "Zorbane", "predicate": "inhibits", "object": "velase", "predicate_iri": TYPED,
         "support": 1, "found_by": "pass1"}]
    assert [e["predicate"] for e in _rank_relationships(edges, question)] == [
        "inhibits", "was tested against", bl.RELATION]
    # still offered when the question names its other end
    assert _rank_relationships(edges, "Is quelithol in Zorbane?")[0]["predicate"] == bl.RELATION


def test_the_embedded_edge_text_names_each_entity_once():
    from backend.app.services.db_relationship_embed import build_edge_text
    assert build_edge_text("Zorbane", "quelithol", bl.RELATION, None) == "Zorbane written together with quelithol"


@pytest.mark.skipif(not _SAFE, reason="needs a migrated database named *_test")
class TestDatabase:
    @pytest.fixture
    async def ids(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", DSN)
        from sqlalchemy import text

        from backend.app.db.engine import dispose_engine, reset_engine_cache
        from backend.app.db.session import session_scope
        reset_engine_cache()
        async with session_scope() as s:
            await s.execute(text("TRUNCATE graphrag.graph_relationships CASCADE"))
        yield [uuid.uuid4() for _ in range(3)]
        await dispose_engine()

    @staticmethod
    async def run(ids, claims=(), pair=True, flip=False):
        """One extraction batch: real claims [(s, o, predicate)] + the A (B) text."""
        from sqlalchemy import insert

        from backend.app.db.models.graph import GraphRelationship
        from backend.app.db.session import session_scope
        from backend.app.services import db_entity_extract as x
        a, b, _ = ids
        p = bl.BracketPair(a, b, "Zorbane (quelithol)", "Zorbane (quelithol) daily")
        rel = x._build_relationship_payloads(
            [(uuid.uuid4(), None, s, o, {"predicate_iri": pred, "evidence": "e"}) for s, o, pred in claims],
            gv=1, rel_drops=x.collections.Counter())
        got = await x._bracket_link_payloads(
            [(uuid.uuid4(), None, *((b, a) if flip else (a, b)), p)] if pair else [], rel, gv=1)
        rows = [{**r, "source_chunk_id": None} for r in rel + got]
        if rows:
            async with session_scope() as s:
                await s.execute(insert(GraphRelationship), rows)
        return got

    @staticmethod
    async def stored():
        from sqlalchemy import text

        from backend.app.db.session import session_scope
        async with session_scope() as s:
            return [tuple(r) for r in (await s.execute(text(
                "SELECT predicate_iri, extra_metadata->>'found_by' FROM graphrag.graph_relationships"))).all()]

    async def test_a_lone_pair_gets_the_generic_link(self, ids):
        got = await self.run(ids)
        assert [(g["source_node_id"], g["target_node_id"]) for g in got] == [(ids[0], ids[1])]
        assert await self.stored() == [(REL, "bracket_pair")]

    @pytest.mark.parametrize("pred", ["http://ex#contains", REL])
    @pytest.mark.parametrize("reverse", [False, True])
    async def test_precedence_does_not_depend_on_batch_order(self, ids, pred, reverse):
        a, b, _ = ids
        s, o = (b, a) if reverse else (a, b)
        for order in ("same", "real_first", "bracket_first"):
            from sqlalchemy import text

            from backend.app.db.session import session_scope
            async with session_scope() as sess:
                await sess.execute(text("TRUNCATE graphrag.graph_relationships CASCADE"))
            if order == "same":
                await self.run(ids, [(s, o, pred)])
            elif order == "real_first":
                await self.run(ids, [(s, o, pred)], pair=False)
                await self.run(ids)
            else:
                await self.run(ids)
                await self.run(ids, [(s, o, pred)], pair=False)
            assert await self.stored() == [(pred, None)], order

    async def test_a_link_to_a_third_entity_changes_nothing(self, ids):
        a, _, c = ids
        await self.run(ids, [(a, c, "http://ex#contains")])
        assert sorted(x for _, x in await self.stored() if x) == ["bracket_pair"]

    async def test_a_later_mirror_mention_supports_the_stored_direction(self, ids):
        await self.run(ids)
        got = await self.run(ids, flip=True)
        assert [(g["source_node_id"], g["target_node_id"]) for g in got] == [(ids[0], ids[1])]

    async def test_real_extraction_keeps_the_names_apart_and_links_them(self, ids, monkeypatch):
        """The whole `extract_entities` with a fake model that pairs the two
        names as one entity (the case that used to merge them)."""
        import json

        from sqlalchemy import text

        from backend.app.db.session import session_scope
        from backend.app.services import db_entity_extract as x
        from backend.app.services import retrieval_sql

        vec = "[" + ",".join(["0.1"] * 1024) + "]"
        async with session_scope() as s:
            await s.execute(text("TRUNCATE graphrag.graph_relationships, graphrag.entities, graphrag.chunks, "
                                 "graphrag.documents, graphrag.ontology_classes, graphrag.intelligence_artifacts "
                                 "CASCADE"))
            await s.execute(text("INSERT INTO graphrag.ontology_classes (iri, namespace, label, embedding) "
                                 "VALUES ('http://ex#Product', 'ns', 'Product', CAST(:v AS vector))"), {"v": vec})
            doc = (await s.execute(text(
                "INSERT INTO graphrag.documents (document_identifier, title, file_path, document_hash) "
                "VALUES ('d', 'd', 'd', 'd') RETURNING id"))).scalar()
            for i, body in enumerate(("Take Zorbane (quelithol) daily.", "Zorbane was withdrawn.")):
                await s.execute(text(
                    "INSERT INTO graphrag.chunks (document_id, chunk_identifier, chunk_index, text, token_count, "
                    "embedding) VALUES (:d, :c, :i, :t, 9, CAST(:v AS vector))"),
                    {"d": doc, "c": f"http://ex#c{i}", "i": i, "t": body, "v": vec})

        class Router:
            total_cost_usd = 0.0

            def task_spec(self, _task):
                return {}

            async def chat(self, task, *, system="", user="", **_kw):
                if task != "entity_extract":
                    return SimpleNamespace(text=json.dumps({"relationships": []}), cost_usd=0.0)
                ent = [{"canonical_name": "Zorbane", "short_name": "quelithol" if "quelithol" in user else "Zorbane",
                        "class_iri": "http://ex#Product", "confidence": 1}]
                if "quelithol" in user:
                    ent.append({"canonical_name": "quelithol", "short_name": "quelithol",
                                "class_iri": "http://ex#Product", "confidence": 1})
                return SimpleNamespace(text=json.dumps({"entities": ent}), cost_usd=0.0)

        class Emb:
            model = "text-embedding-3-small"
            total_cost_usd = cost_usd = 0.0

            async def embed(self, texts):
                return [[0.1] * 1024 for _ in texts]

        async def fine(*_a, **_k):
            return None

        monkeypatch.setattr(x, "LLMRouter", Router)
        monkeypatch.setattr(x, "Embedder", Emb)
        monkeypatch.setattr(x, "ensure_embedding_model", fine)
        await x.extract_entities(embed_relationships=False, link_tables=False, relationship_orphan_check=False,
                                 relationship_gap_pass=False, verify_relationships=False)
        async with session_scope() as s:
            names = {r[0] for r in (await s.execute(text("SELECT name FROM graphrag.entities"))).all()}
            edges = [tuple(r) for r in (await s.execute(text(
                "SELECT a.name, g.predicate_iri, g.extra_metadata->>'relation', b.name "
                "FROM graphrag.graph_relationships g JOIN graphrag.entities a ON a.id = g.source_node_id "
                "JOIN graphrag.entities b ON b.id = g.target_node_id WHERE g.source_node_type = 'entity'"))).all()]
        assert names == {"Zorbane", "quelithol"}
        assert edges == [("Zorbane", REL, "written together with", "quelithol")]
        async with session_scope() as s:
            ids = [r[0] for r in (await s.execute(text("SELECT id FROM graphrag.entities"))).all()]
            got, = await retrieval_sql.fetch_relationships_among_entities(s, ids)
        assert (got["found_by"], got["evidence"]) == ("bracket_pair", "Take Zorbane (quelithol) daily.")
