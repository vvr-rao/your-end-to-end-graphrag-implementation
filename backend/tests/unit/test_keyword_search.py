"""Keyword (BM25) route: scoring against a reference, the identity layer, and
the migration. Made-up names only; needs ONTOLOGY_BUILD_TEST_DSN."""
from __future__ import annotations

import json
import math
import random
import re
import uuid

import pytest

from backend.app.services import keyword_search as ks
from backend.tests.unit.test_structured_db import _SAFE, DSN

pytestmark = pytest.mark.skipif(not _SAFE, reason="needs a migrated database named *_test")
VEC = "[" + ",".join(["0.1"] * 1024) + "]"


@pytest.fixture
async def db(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DSN)
    from sqlalchemy import text

    from backend.app.db.engine import dispose_engine, reset_engine_cache
    from backend.app.db.session import session_scope
    reset_engine_cache()
    async with session_scope() as s:
        await s.execute(text("TRUNCATE graphrag.graph_relationships, graphrag.entities, graphrag.chunks, "
                             "graphrag.documents CASCADE"))
    yield session_scope
    await dispose_engine()


async def load(scope, chunks):
    """[(text, kind, status, deleted)] or plain texts -> {text: id}."""
    from sqlalchemy import text
    out = {}
    async with scope() as s:
        doc = (await s.execute(text("INSERT INTO graphrag.documents (document_identifier, title, document_hash) "
                                    "VALUES (:d, 'd', :d) RETURNING id"), {"d": str(uuid.uuid4())})).scalar()
        for i, c in enumerate(chunks):
            body, kind, status, gone = c if isinstance(c, tuple) else (c, "fulltext", "ACTIVE", False)
            out[body] = (await s.execute(text(
                "INSERT INTO graphrag.chunks (document_id, chunk_identifier, chunk_index, text, token_count, kind, "
                "status, is_deleted, embedding) VALUES (:d, :c, :i, :t, :n, :k, :s, :g, CAST(:v AS vector)) "
                "RETURNING id"),
                {"d": doc, "c": f"{doc}-{i}", "i": i, "t": body, "n": len(body.split()), "k": kind, "s": status,
                 "g": gone, "v": VEC})).scalar()
    return out


async def entity(scope, name, aliases=(), status="ACTIVE"):
    from sqlalchemy import text
    async with scope() as s:
        await s.execute(text("INSERT INTO graphrag.ontology_classes (iri, namespace, label) "
                             "VALUES ('http://ex#Thing', 'ns', 'Thing') ON CONFLICT DO NOTHING"))
        await s.execute(text(
            "INSERT INTO graphrag.entities (entity_identifier, name, normalized_name, status, extra_metadata, iri, class_id) "
            "VALUES (:i, :n, lower(:n), :s, CAST(:m AS jsonb), :i, "
            "(SELECT id FROM graphrag.ontology_classes WHERE iri = 'http://ex#Thing'))"),
            {"i": str(uuid.uuid4()), "n": name, "s": status, "m": json.dumps({"aliases": list(aliases)})})


async def find(scope, ids, query, names=(), limit=30):
    back = {v: k for k, v in ids.items()}
    async with scope() as s:
        return [(back[c], x) for c, x in await ks.search(s, query, names=list(names), limit=limit)]


# ---- scoring -------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(8))
async def test_scores_equal_textbook_bm25_per_kind(db, seed):
    r = random.Random(seed)
    vocab = ["".join(r.choice("bcdfgkmp") for _ in range(7)) + "x" for _ in range(25)]
    docs = {}
    for k in ("summary", "fulltext"):
        for i in range(30):
            docs[f"{k[0]}{k[0]}{k[0]}q{i:02d}z " + " ".join(r.choice(vocab) for _ in range(r.randint(4, 40)))] = k
    ids = await load(db, [(t, k, "ACTIVE", False) for t, k in docs.items()])
    q = r.sample(vocab, 4)
    toks = {t: re.findall(r"\w+", t) for t in docs}
    want = {}
    for k in ("summary", "fulltext"):
        pool = [t for t in docs if docs[t] == k]
        avg = sum(len(toks[t]) for t in pool) / len(pool)
        for t in pool:
            score = 0.0
            for w in q:
                f = toks[t].count(w)
                n = sum(w in toks[x] for x in pool)
                if f:
                    score += math.log(1 + (len(pool) - n + .5) / (n + .5)) * f * 2.2 / (
                        f + 1.2 * (1 - .75 + .75 * len(toks[t]) / avg))
            if score:
                want[t] = score
    got = dict(await find(db, ids, " ".join(q), limit=999))
    common = [w for w in q if sum(w in toks[t] for t in docs) > ks.COMMON * len(docs)]
    if len(common) < len(q):        # only a rarer word makes a hit
        want = {t: s for t, s in want.items() if any(w in toks[t] for w in q if w not in common)}
    assert got.keys() == want.keys()
    assert all(abs(got[t] - want[t]) < 1e-6 for t in got)


async def test_a_fact_in_one_line_of_an_unrelated_chunk_is_found(db):
    noise = [f"storage advice number {i} keep dry and away from light in the box" for i in range(40)]
    target = noise[0] + " zorbane made by velmar works port trondia"
    ids = await load(db, [target, *noise[1:], *(f"zorbane dose advice {i}" for i in range(6))])
    assert (await find(db, ids, "In which city is the maker of Zorbane, Velmar, located?"))[0][0] == target


async def test_inactive_and_deleted_chunks_never_appear_or_count(db):
    ids = await load(db, ["zorbane here", ("zorbane old", "fulltext", "STALE", False),
                          ("zorbane gone", "fulltext", "ACTIVE", True), *(f"filler {i}" for i in range(9))])
    got = await find(db, ids, "zorbane")
    assert [t for t, _ in got] == ["zorbane here"]
    alone = await load(db, [])
    assert alone == {} and abs(got[0][1] - ks.idf(10, 1) * 2.2 / (1 + 1.2 * (.25 + .75 * 2 / 2))) < 1e-6


async def test_a_common_word_alone_is_not_a_hit_unless_all_are_common(db):
    ids = await load(db, [*(f"dose note {i}" for i in range(9)), "zorbane note"])
    assert [t for t, _ in await find(db, ids, "zorbane dose")] == ["zorbane note"]
    assert len(await find(db, ids, "dose")) == 9


@pytest.mark.parametrize("q", ["", "the of and", "!!! ' \\ :* & | ( ) <->", "nothingmatches", "o'brien's 50% (a|b)"])
async def test_odd_queries_are_safe(db, q):
    ids = await load(db, ["plain text", "other text"])
    assert await find(db, ids, q, [ks.Name("plain", "o'x & (y | z) !", 1.0)]) == []


# ---- other names -----------------------------------------------------------------

FILL = [f"filler text item {i}" for i in range(30)]


async def test_another_name_counts_as_the_word_and_an_alias_counts_half(db):
    ids = await load(db, ["zorbane alpha one", "quelith alpha one", *FILL])
    full = dict(await find(db, ids, "zorbane", [ks.Name("Zorbane", "Quelith", 1.0)]))
    half = dict(await find(db, ids, "zorbane", [ks.Name("Zorbane", "Quelith", .5)]))
    assert abs(full["zorbane alpha one"] - full["quelith alpha one"]) < 1e-9
    assert half["quelith alpha one"] < half["zorbane alpha one"]
    assert list(dict(await find(db, ids, "zorbane"))) == ["zorbane alpha one"]
    both = dict(await find(db, ids, "zorbane", [ks.Name("Zorbane", "Quelith", .5), ks.Name("Zorbane", "Quelith", 1.0)]))
    assert both == full                                  # recorded by both: once, at the stronger weight


async def test_many_names_in_one_chunk_still_count_as_one_word(db):
    ids = await load(db, ["zorbane quelith tirexol blah", "zorbane dosage blah blah", *FILL])
    n = [ks.Name("Zorbane", "Quelith", 1.0), ks.Name("Zorbane", "Tirexol", 1.0)]
    got = await find(db, ids, "zorbane dosage", n)
    assert got[0][0] == "zorbane dosage blah blah"       # two words beat one word named three ways


async def test_a_several_word_name_must_stand_together(db):
    ids = await load(db, ["velmar works ltd ships it", "works ships velmar gladly", *FILL])
    n = [ks.Name("Zorbane", "Velmar Works", 1.0)]
    assert [t for t, _ in await find(db, ids, "zorbane", n)] == ["velmar works ltd ships it"]
    # and a several-word name in the QUERY is replaced whole, not by one of its words
    ids = await load(db, ["hypertrax seen", *FILL])
    n = [ks.Name("high blood strain", "hypertrax", 1.0)]
    assert [t for t, _ in await find(db, ids, "what is high blood strain", n)] == ["hypertrax seen"]
    assert await find(db, ids, "what is blood", n) == []


async def test_a_several_word_name_is_as_frequent_as_its_rarest_word(db):
    ids = await load(db, ["velmar works velmar velmar", "velmar works other other", *FILL])
    got = await find(db, ids, "zorbane", [ks.Name("Zorbane", "Velmar Works", 1.0)])
    assert len(got) == 2 and abs(got[0][1] - got[1][1]) < 1e-9


async def test_names_never_chain(db):
    ids = await load(db, ["tirexol here", *FILL])
    n = [ks.Name("zorbane", "quelith", 1.0), ks.Name("quelith", "tirexol", 1.0)]
    assert await find(db, ids, "zorbane", n) == []


async def test_a_name_that_repeats_the_word_adds_nothing(db):
    ids = await load(db, ["zorbane pen advice", *FILL])
    assert await find(db, ids, "zorbane", [ks.Name("zorbane", "zorbane pen", 1.0)]) == await find(db, ids, "zorbane")


async def test_a_query_holding_both_names_is_not_expanded(db):
    ids = await load(db, ["zorbane one", "quelith one", *FILL])
    q = "zorbane or quelith"
    assert await find(db, ids, q, [ks.Name("zorbane", "quelith", 1.0)]) == await find(db, ids, q)


async def names(scope, *terms):
    async with scope() as s:
        return {(n.term, n.other, n.weight) for n in await ks.entity_names(s, list(terms))}


async def test_entity_names_come_from_the_entity_the_query_names(db):
    await entity(db, "Zorbane", ["ZB-4", "Zorbane tablets"])
    await entity(db, "Trondia", ["TRN"])
    await entity(db, "Old Thing", ["OT"], status="STALE")
    assert await names(db, "zorbane") == {("zorbane", "ZB-4", 1.0), ("zorbane", "Zorbane tablets", 1.0)}
    assert await names(db, "zb-4") == {("zb-4", "Zorbane", 1.0), ("zb-4", "Zorbane tablets", 1.0)}
    assert await names(db, "unknown", "", "Old Thing") == set()


async def test_ambiguous_names_are_not_used(db):
    await entity(db, "Zorbane", ["ZB", "quelithol"])
    await entity(db, "Zanbor", ["ZB", "Znb"])
    await entity(db, "Quelithol", ["QL"])                 # a separate entity: not a name of Zorbane
    assert await names(db, "ZB") == set()                 # two entities
    assert await names(db, "zorbane") == set()            # both its other names belong to others too
    assert await names(db, "zanbor") == {("zanbor", "Znb", 1.0)}
    assert await names(db, "quelithol") == {("quelithol", "QL", 1.0)}   # its own name wins over Zorbane's alias


# ---- index and wiring --------------------------------------------------------------

async def test_the_column_fills_itself_on_insert_and_update(db):
    from sqlalchemy import text
    ids = await load(db, ["zorbane one", *FILL])
    async with db() as s:
        assert await ks.available(s)
        await s.execute(text("UPDATE graphrag.chunks SET text = 'quelith now' WHERE id = :i"),
                        {"i": ids["zorbane one"]})
    assert await find(db, ids, "zorbane") == []
    assert len(await find(db, ids, "quelith")) == 1


async def test_a_database_without_the_column_is_reported_not_crashed(db):
    from sqlalchemy import text
    async with db() as s:
        await s.execute(text("ALTER TABLE graphrag.chunks RENAME COLUMN keywords TO kw_hidden"))
        assert not await ks.available(s)
        await s.rollback()


def test_the_route_is_off_by_default():
    import yaml
    with open("config/config.example.yaml", encoding="utf-8") as fh:
        assert yaml.safe_load(fh)["qa"]["keyword_search"] is False


# ---- through the real retrieval function -------------------------------------------

@pytest.mark.parametrize("mode_on", [False, True])
async def test_retrieval_uses_the_route_only_when_it_is_on(db, monkeypatch, mode_on):
    """40 chunks closer to the question in vector space than the one that holds
    the fact, which only its words can find -- under its other name."""
    from types import SimpleNamespace

    from sqlalchemy import text

    from backend.app.services import retrieval

    near = [f"general advice number {i}" for i in range(40)]
    ids = await load(db, [*near, "quelith carried by velmar"])
    far = "[" + ",".join(["-0.1"] * 1024) + "]"
    async with db() as s:
        await s.execute(text("UPDATE graphrag.chunks SET embedding = CAST(:v AS vector) WHERE id = :i"),
                        {"v": far, "i": ids["quelith carried by velmar"]})
    await entity(db, "Zorbane", ["Quelith"])

    class Router:
        total_cost_usd = 0.0

        def task_spec(self, _t):
            return {}

        async def chat(self, task, **_k):
            return SimpleNamespace(text=json.dumps({"entities": ["Zorbane"], "classes": [], "relations": [],
                                                    "sub_questions": [], "concepts": []}), cost_usd=0.0)

    class Emb:
        model = "text-embedding-3-small"
        total_cost_usd = cost_usd = 0.0

        async def embed(self, texts):
            return [[0.1] * 1024 for _ in texts]
        embed_query = embed

    async def fine(*_a, **_k):
        return None
    real = retrieval._qa_cfg
    monkeypatch.setattr(retrieval, "_qa_cfg", lambda k, d=None: mode_on if k == "keyword_search" else real(k, d))
    monkeypatch.setattr(retrieval, "LLMRouter", Router)
    monkeypatch.setattr(retrieval, "Embedder", Emb)
    if hasattr(retrieval, "ensure_embedding_model"):
        monkeypatch.setattr(retrieval, "ensure_embedding_model", fine)
    res = await retrieval.retrieve_and_answer("Who ships Zorbane?", mode="simple_qa", persist=False,
                                              answer_question=False, use_structured_data=False)
    got = [e["node_id"] for e in res.evidence if e["kind"] == "chunk"]
    assert (ids["quelith carried by velmar"] in got) is mode_on
    trace = res.parsed["eval_trace"].get("keyword_search")
    assert (trace is None) if not mode_on else trace == {"lists": 1, "chunks": 1, "new_candidates": 1}


# ---- full-text source of a summary chunk ----------------------------------------------

async def doc_of(scope):
    from sqlalchemy import text
    async with scope() as s:
        return dict((await s.execute(text("SELECT id, document_id FROM graphrag.chunks"))).all())


S = "summary"


def summ(body):
    return (body, S, "ACTIVE", False)


async def test_a_summary_finds_the_passage_it_was_written_from(db):
    """The summary lists the company and the city apart; its source passage
    shares its rare words (name, code, number), the other passages do not."""
    ids = await load(db, [
        "open the tray and turn the dial until it clicks then wait ten seconds",
        "store the tray cold keep away from light and from children",
        "made by Quorvane Works Brelton 40417 call 555-0199 for help",
        "the dial shows a number when the dose is ready",
        summ("Companies: Quorvane Works. Locations: Brelton 40417. Contact 555-0199. Storage: keep cold."),
    ])
    async with db() as s:
        got = await ks.source_passages(s, [ids["Companies: Quorvane Works. Locations: Brelton 40417. "
                                                "Contact 555-0199. Storage: keep cold."]])
    assert list(got.values()) == [[ids["made by Quorvane Works Brelton 40417 call 555-0199 for help"]]]


async def test_sources_come_only_from_the_summarys_own_document_and_full_text(db):
    a = await load(db, ["filler about trays", summ("Plenkor tablets made by Vostrel")])
    b = await load(db, ["Plenkor tablets made by Vostrel in another document",
                        summ("Plenkor tablets made by Vostrel summary twin")])
    docs = await doc_of(db)
    sid = a["Plenkor tablets made by Vostrel"]
    async with db() as s:
        got = await ks.source_passages(s, [sid], per_summary=3)
    assert all(docs[c] == docs[sid] for c in got.get(sid, []))
    assert b["Plenkor tablets made by Vostrel in another document"] not in got.get(sid, [])
    assert all(c != b["Plenkor tablets made by Vostrel summary twin"] for c in got.get(sid, []))


async def test_full_text_and_unknown_chunks_map_to_nothing(db):
    ids = await load(db, ["glarm passage", "glarm other passage"])
    async with db() as s:
        assert await ks.source_passages(s, [ids["glarm passage"], uuid.uuid4()]) == {}
        assert await ks.source_passages(s, [], per_summary=1) == {}
        assert await ks.source_passages(s, [ids["glarm passage"]], per_summary=0) == {}


async def test_the_question_breaks_ties_among_the_summarys_passages(db):
    """Two passages share the summary's rare words equally; the one holding
    the question's words (under the entity's other name) comes first."""
    ids = await load(db, [
        "Trellic overview: dosing chart for Trellic adults",
        "Trellic overview: made by Dornel Labs",
        summ("Trellic overview"),
    ])
    await entity(db, "Plavic", ["Dornel Labs"])
    sid = ids["Trellic overview"]
    async with db() as s:
        plain = await ks.source_passages(s, [sid], per_summary=2)
        names = await ks.entity_names(s, ["Plavic"])
        asked = await ks.source_passages(s, [sid], question="Who makes Plavic?", names=names, per_summary=1)
    assert set(plain[sid]) == {ids["Trellic overview: dosing chart for Trellic adults"],
                               ids["Trellic overview: made by Dornel Labs"]}
    assert asked[sid] == [ids["Trellic overview: made by Dornel Labs"]]


def test_sources_are_placed_right_after_their_summary_with_its_score():
    a, b, c, x, y, z = (uuid.uuid4() for _ in range(6))
    ranked = [(a, 0.9), (b, 0.8), (c, 0.7)]
    out, added = ks.place_sources(ranked, {a: [x], c: [y, z]}, max_added=8)
    assert out == [(a, 0.9), (x, 0.9), (b, 0.8), (c, 0.7), (y, 0.7), (z, 0.7)]
    assert added == [x, y, z]


def test_a_source_already_in_the_list_stays_and_the_cap_goes_to_the_best_summaries():
    a, b, c, x, y = (uuid.uuid4() for _ in range(5))
    out, added = ks.place_sources([(a, 3.0), (b, 2.0), (c, 1.0)], {a: [b], b: [x], c: [y]}, max_added=1)
    assert out == [(a, 3.0), (b, 2.0), (x, 2.0), (c, 1.0)] and added == [x]


def test_the_source_route_is_off_by_default():
    import yaml
    with open("config/config.example.yaml", encoding="utf-8") as fh:
        qa = yaml.safe_load(fh)["qa"]
    assert qa["keyword_bridge"] is False
    assert (qa["keyword_bridge_per_summary"], qa["keyword_bridge_pool"], qa["keyword_bridge_max_added"]) == (1, 6, 8)
