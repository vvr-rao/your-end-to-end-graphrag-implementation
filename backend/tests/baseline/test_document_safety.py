"""Adding, replacing, deleting and restoring documents: what is stored when a
run is killed half-way, and what comes back. Scripted models, `_test` database."""
from __future__ import annotations

import importlib.util
import json
import uuid
from pathlib import Path

import pytest
from sqlalchemy import text

from backend.app.services import db_document_ingest as ingest
from backend.app.services import db_document_lifecycle as life


class Killed(BaseException):
    """Not an Exception, like a real kill: nothing may swallow it."""


@pytest.fixture
def inbox(tmp_path: Path, monkeypatch, scripted) -> Path:
    async def no_aliases(tag):
        return True

    monkeypatch.setattr(ingest, "_refresh_aliases", no_aliases)
    monkeypatch.setattr(life, "_refresh_aliases", no_aliases)
    d = tmp_path / "inbox"
    d.mkdir()
    for n in ("a", "b", "c"):
        (d / f"{n}.txt").write_text(f"Note {n}: zelorin can cause headache.", encoding="utf-8")
    return d


async def _add(folder: Path, **kw):
    return await ingest.ingest_documents_folder(folder, mine_aliases=False, **kw)


async def _rows(db, sql: str, **kw) -> list[tuple]:
    async with db() as s:
        return [tuple(r) for r in (await s.execute(text(sql), kw)).all()]


async def _documents(db) -> dict[str, tuple]:
    """file name -> (status, active chunks, chunk links)"""
    return {r[0]: r[1:] for r in await _rows(db, """
        SELECT d.file_name, d.status, count(DISTINCT c.id) FILTER (WHERE c.status = 'ACTIVE'), count(DISTINCT r.id)
        FROM graphrag.documents d LEFT JOIN graphrag.chunks c ON c.document_id = d.id
        LEFT JOIN graphrag.graph_relationships r ON r.source_node_id = c.id AND r.relationship_type = 'chunkOf'
        GROUP BY d.id, d.file_name, d.status""")}


async def _iri(db, name: str) -> str:
    return (await _rows(db, "SELECT document_identifier FROM graphrag.documents WHERE file_name = :n "
                            "AND status = 'ACTIVE'", n=name))[0][0]


async def _artifact(db, sources: list[uuid.UUID], status: str = "ACTIVE", kind: str = "Claim") -> uuid.UUID:
    aid = uuid.uuid4()
    async with db() as s:
        await s.execute(text(
            "INSERT INTO graphrag.intelligence_artifacts (id, artifact_identifier, artifact_type, text, status, "
            "graph_version, extra_metadata) VALUES (:i, :n, :k, 'x', :s, 1, '{}')"),
            {"i": aid, "n": f"urn:{aid}", "s": status, "k": kind})
        for c in sources:
            await s.execute(text("INSERT INTO graphrag.artifact_sources VALUES (:a, :c)"), {"a": aid, "c": c})
    return aid


async def _chunk(db, name: str) -> uuid.UUID:
    return (await _rows(db, "SELECT c.id FROM graphrag.chunks c JOIN graphrag.documents d ON d.id = c.document_id "
                            "WHERE d.file_name = :n ORDER BY chunk_index LIMIT 1", n=name))[0][0]


# --- killed runs --------------------------------------------------------------

@pytest.mark.parametrize("fulltext", [False, True])
async def test_a_run_killed_while_storing_resumes_where_it_stopped(db, inbox, monkeypatch, fulltext) -> None:
    """One document per transaction: 'a' is kept whole, 'b' leaves nothing."""
    monkeypatch.setattr(ingest, "_ROWS_PER_TRANSACTION", 1)
    real, calls = ingest.insert_relationships, []

    def links(rows):
        calls.append(rows)
        if len(calls) == 2:  # document and chunks of 'b' are already sent
            raise Killed
        return real(rows)

    n = 2 if fulltext else 1
    with monkeypatch.context() as m:
        m.setattr(ingest, "insert_relationships", links)
        with pytest.raises(Killed):
            await _add(inbox, full_text_chunks=fulltext)
    assert await _documents(db) == {"a.txt": ("ACTIVE", n, n)}
    done = await _add(inbox, full_text_chunks=fulltext)
    assert (done.docs_skipped_existing, done.docs_inserted) == (1, 2)
    assert await _documents(db) == {f"{x}.txt": ("ACTIVE", n, n) for x in "abc"}


async def test_documents_left_broken_by_older_versions_are_completed(db, inbox) -> None:
    """Before this fix a killed run could leave a document without chunks, or
    chunks without their links."""
    await _add(inbox)
    before = {r[0]: r[1] for r in await _rows(db, "SELECT file_name, id FROM graphrag.documents")}
    async with db() as s:
        await s.execute(text("DELETE FROM graphrag.graph_relationships"))
        await s.execute(text("DELETE FROM graphrag.chunks WHERE document_id = :d"), {"d": before["a.txt"]})
    done = await _add(inbox)
    assert done.docs_repaired == 1
    assert await _documents(db) == {f"{x}.txt": ("ACTIVE", 1, 1) for x in "abc"}
    assert before == {r[0]: r[1] for r in await _rows(db, "SELECT file_name, id FROM graphrag.documents")}


async def test_tables_missed_by_a_killed_run_are_extracted_next_time(db, inbox, monkeypatch) -> None:
    pdf = Path(__file__).parents[1] / "fixtures/baseline/pdfs"
    folder = inbox.parent / "pdfs"
    folder.mkdir()
    source = sorted(pdf.glob("*.pdf"))[0]
    (folder / source.name).write_bytes(source.read_bytes())

    async def killed(*_a, **_k):
        raise Killed

    with monkeypatch.context() as m:
        m.setattr(ingest, "_ingest_tables_for_docs", killed)
        with pytest.raises(Killed):
            await _add(folder, extract_tables=True)
    asked = []

    async def tables(docs, *_a, **_k):
        asked.extend(d.path.name for d in docs)

    monkeypatch.setattr(ingest, "_ingest_tables_for_docs", tables)
    await _add(folder)
    assert asked == []  # not asked for tables
    await _add(folder, extract_tables=True)
    assert asked == [source.name]


# --- replacing ----------------------------------------------------------------

async def test_update_that_fails_at_the_last_moment_changes_nothing(db, inbox, monkeypatch) -> None:
    await _add(inbox)
    before, real = await _documents(db), life._retire

    async def killed(*a, **k):
        await real(*a, **k)
        raise Killed

    monkeypatch.setattr(life, "_retire", killed)
    (inbox / "a2.txt").write_text("Note a, revised.", encoding="utf-8")
    with pytest.raises(Killed):
        await life.update_document(await _iri(db, "a.txt"), inbox / "a2.txt")
    assert await _documents(db) == before


async def test_update_keeps_the_kinds_of_text_the_document_had(db, inbox) -> None:
    await _add(inbox, full_text_chunks=True)
    (inbox / "a2.txt").write_text("Note a, revised.", encoding="utf-8")
    out = await life.update_document(await _iri(db, "a.txt"), inbox / "a2.txt")
    assert out["new_version"] == 2
    assert sorted(r[0] for r in await _rows(
        db, "SELECT kind FROM graphrag.chunks c JOIN graphrag.documents d ON d.id = c.document_id "
            "WHERE d.file_name = 'a2.txt'")) == ["fulltext", "summary"]


async def test_a_replaced_document_is_not_brought_back_by_a_rerun(db, inbox) -> None:
    await _add(inbox)
    (inbox.parent / "new.txt").write_text("Note a, revised.", encoding="utf-8")
    old = await _iri(db, "a.txt")
    await life.update_document(old, inbox.parent / "new.txt")
    await _add(inbox)
    docs = await _documents(db)
    assert (docs["a.txt"][0], docs["new.txt"][0]) == ("DELETED", "ACTIVE")
    with pytest.raises(ValueError, match="already replaced"):
        await life.update_document(old, inbox / "b.txt")


async def test_going_back_and_forth_never_makes_a_loop_of_versions(db, inbox) -> None:
    await _add(inbox)
    other = inbox.parent / "other.txt"
    other.write_text("Note a, revised.", encoding="utf-8")
    for name, path in (("a.txt", other), ("other.txt", inbox / "a.txt"), ("a.txt", other)):
        await life.update_document(await _iri(db, name), path)
    rows = {r[0]: r[1:] for r in await _rows(db, "SELECT id, version, supersedes_document_id, file_name, status "
                                                "FROM graphrag.documents")}
    at = next(i for i, r in rows.items() if r[2] == "other.txt")
    assert rows[at][0] == 4 and rows[at][3] == "ACTIVE"
    seen = []
    while at is not None:
        assert at not in seen
        seen.append(at)
        at = rows[at][1]
    assert len(seen) == 2


async def test_update_with_an_unreadable_file_is_refused(db, inbox) -> None:
    await _add(inbox)
    (inbox.parent / "empty.txt").write_text("  ", encoding="utf-8")
    with pytest.raises(ValueError, match="nothing was changed"):
        await life.update_document(await _iri(db, "a.txt"), inbox.parent / "empty.txt")
    assert (await _documents(db))["a.txt"] == ("ACTIVE", 1, 1)


# --- restoring ----------------------------------------------------------------

async def test_restore_brings_back_artifacts_only_when_all_their_sources_are_active(db, inbox, scripted) -> None:
    await _add(inbox)
    a, b = await _chunk(db, "a.txt"), await _chunk(db, "b.txt")
    own, mixed, retired = await _artifact(db, [a]), await _artifact(db, [a, b]), await _artifact(db, [a], "RETIRED")
    for n in ("a.txt", "b.txt"):
        await life.delete_document(await _iri(db, n))

    async def status():
        return {r[0]: r[1] for r in await _rows(db, "SELECT id, status FROM graphrag.intelligence_artifacts")}

    async with db() as s:
        await s.execute(text("UPDATE graphrag.intelligence_artifacts SET status = 'STALE' WHERE id = :m"), {"m": mixed})
    only_a = inbox.parent / "only_a"
    only_a.mkdir()
    (only_a / "a.txt").write_bytes((inbox / "a.txt").read_bytes())
    done = await _add(only_a)
    assert (done.docs_restored, done.total_cost_usd) == (1, 0)
    assert await status() == {own: "ACTIVE", mixed: "STALE", retired: "RETIRED"}
    await _add(inbox)
    assert (await status())[mixed] == "ACTIVE"


async def test_update_with_the_same_file_restores_a_deleted_document(db, inbox) -> None:
    await _add(inbox)
    iri = await _iri(db, "a.txt")
    await life.delete_document(iri)
    assert (await life.update_document(iri, inbox / "a.txt"))["action"] == "restored"
    assert (await _documents(db))["a.txt"] == ("ACTIVE", 1, 1)
    assert (await life.update_document(iri, inbox / "a.txt"))["action"] == "no-op"


# --- one row per relationship -------------------------------------------------

def _edge(**kw) -> dict:
    return {"source_node_type": "entity", "source_node_id": uuid.UUID(int=1), "target_node_type": "entity",
            "target_node_id": uuid.UUID(int=2), "predicate_iri": "https://example.org/p", "relationship_type": "p",
            "relationship_source": "DOCUMENT_EXTRACTION", "graph_version": 1, "extra_metadata": {}, **kw}


async def test_storing_a_relationship_again_changes_nothing(db) -> None:
    from backend.app.db.models.graph import insert_relationships

    for _ in range(2):
        async with db() as s:
            await s.execute(insert_relationships([_edge(), _edge(), _edge(relationship_type="q"),
                                                  _edge(relationship_type=None), _edge(relationship_type="")]))
    assert await _rows(db, "SELECT count(*) FROM graphrag.graph_relationships") == [(4,)]


async def test_hard_delete_merges_relationships_that_differed_only_in_that_document(db, inbox) -> None:
    from backend.app.db.models.graph import insert_relationships

    await _add(inbox)
    doc = {r[0]: r[1] for r in await _rows(db, "SELECT file_name, id FROM graphrag.documents")}
    a, b = await _chunk(db, "a.txt"), await _chunk(db, "b.txt")
    async with db() as s:
        await s.execute(insert_relationships([
            _edge(source_document_id=doc["a.txt"], source_chunk_id=a),
            _edge(source_document_id=doc["b.txt"], source_chunk_id=b),
            _edge(source_document_id=None, source_chunk_id=None)]))
    await life.delete_document(await _iri(db, "a.txt"), hard=True)
    assert sorted(r[0] is None for r in await _rows(
        db, "SELECT source_chunk_id FROM graphrag.graph_relationships WHERE predicate_iri = 'https://example.org/p'"
    )) == [False, True]


async def test_hard_delete_of_an_old_version_keeps_the_new_one(db, inbox) -> None:
    await _add(inbox)
    (inbox.parent / "new.txt").write_text("Note a, revised.", encoding="utf-8")
    old = await _iri(db, "a.txt")
    await life.update_document(old, inbox.parent / "new.txt")
    await life.delete_document(old, hard=True)
    assert (await _documents(db))["new.txt"] == ("ACTIVE", 1, 1)


async def test_migration_stops_at_duplicates_and_names_them(db) -> None:
    path = Path(ingest.__file__).parents[1] / "db/migrations/versions/0017_relationship_unique.py"
    spec = importlib.util.spec_from_file_location("m0017", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    index = f"CREATE UNIQUE INDEX rel_unique_idx ON graphrag.graph_relationships (({m.HASH}))"
    async with db() as s:
        await s.execute(text("DROP INDEX graphrag.rel_unique_idx"))
        from backend.app.db.models.graph import insert_relationships
        await s.execute(insert_relationships([_edge(), _edge()]))
    try:
        async with db() as s:
            conn = await s.connection()

            def run(sync_conn):
                from alembic.migration import MigrationContext
                from alembic.operations import Operations

                with Operations.context(MigrationContext.configure(sync_conn)):
                    m.upgrade()

            with pytest.raises(RuntimeError, match="(?s)Nothing was changed.*copies=2"):
                await conn.run_sync(run)
        assert await _rows(db, "SELECT count(*) FROM graphrag.graph_relationships") == [(2,)]
    finally:
        async with db() as s:
            await s.execute(text("TRUNCATE graphrag.graph_relationships"))
            await s.execute(text(index))


# --- what each delete mode keeps (shared entities and relationships) ----------

async def _shared_graph(db, inbox) -> dict:
    """a.txt is deleted; b.txt stays. Every entity is named in a.txt:
      X  also named in b.txt                                  -> kept (named elsewhere)
      Y  X -> Y (p2) is also found in b.txt                   -> kept (relationship kept)
      M  X -> M has a supporting passage in b.txt             -> kept (relationship kept, evidence moved)
      R  a Claim sourced from b.txt is about it               -> kept (another document's artifact)
      T  linked from a data table (TableMetadata)             -> kept (data table)
      I  its name is an ontology instance's label             -> kept (ontology instance)
      Z  only X -> Z (p1), found only in a.txt                -> removed, with p1
    One artifact uses only a.txt, one uses a.txt and b.txt."""
    await _add(inbox)
    a, b = await _chunk(db, "a.txt"), await _chunk(db, "b.txt")
    doc = {n: (await _rows(db, "SELECT id FROM graphrag.documents WHERE file_name = :n", n=n))[0][0]
           for n in ("a.txt", "b.txt")}
    own, mixed = await _artifact(db, [a]), await _artifact(db, [a, b])
    claim_b, table = await _artifact(db, [b]), await _artifact(db, [], kind="TableMetadata")
    async with db() as s:
        cls = (await s.execute(text("INSERT INTO graphrag.ontology_classes (iri, namespace, label) VALUES "
                                    "('https://ex.org/o#Drug', 'https://ex.org/o#', 'Drug') RETURNING id"))).scalar_one()
        await s.execute(text("INSERT INTO graphrag.ontology_instances (iri, namespace, label) VALUES "
                             "('https://ex.org/o#ibuprofen', 'https://ex.org/o#', 'Ibuprofen')"))
        ent = {}
        for key, name in (("X", "X"), ("Y", "Y"), ("M", "M"), ("R", "R"), ("T", "T"), ("I", "Ibuprofen"), ("Z", "Z")):
            ent[key] = (await s.execute(text(
                "INSERT INTO graphrag.entities (entity_identifier, name, normalized_name, class_id, iri, extra_metadata) "
                "VALUES (:e, :n, lower(:n), :c, :e, '{}') RETURNING id"), {"e": f"urn:e:{key}", "n": name, "c": cls})
            ).scalar_one()

        async def edge(src_type, src, tgt_type, tgt, pred, chunk, document, meta="{}"):
            await s.execute(text(
                "INSERT INTO graphrag.graph_relationships (source_node_type, source_node_id, target_node_type, "
                "target_node_id, predicate_iri, relationship_type, relationship_source, source_chunk_id, "
                "source_document_id, graph_version, extra_metadata) VALUES (:st, :s, :tt, :t, :p, :p, "
                "'DOCUMENT_EXTRACTION', :c, :d, 1, CAST(:m AS jsonb))"),
                {"st": src_type, "s": src, "tt": tgt_type, "t": tgt, "p": pred, "c": chunk, "d": document, "m": meta})

        for key in ent:
            await edge("chunk", a, "entity", ent[key], "assertsAbout", a, doc["a.txt"])
        await edge("chunk", b, "entity", ent["X"], "assertsAbout", b, doc["b.txt"])
        await edge("entity", ent["X"], "entity", ent["Z"], "p1", a, doc["a.txt"])
        await edge("entity", ent["X"], "entity", ent["Y"], "p2", a, doc["a.txt"])
        await edge("entity", ent["X"], "entity", ent["Y"], "p2", b, doc["b.txt"])
        await edge("entity", ent["X"], "entity", ent["M"], "p3", a, doc["a.txt"],
                   json.dumps({"supporting_chunks": [str(a), str(b)], "support_count": 2}))
        await edge("intelligence_artifact", claim_b, "entity", ent["R"], "assertsAbout", b, doc["b.txt"])
        await edge("intelligence_artifact", table, "entity", ent["T"], "tableEntity", None, None)
    return {"a": a, "b": b, "doc": doc, "ent": ent, "own": own, "mixed": mixed, "iri": await _iri(db, "a.txt")}


EXPECTED = {"chunks": None, "artifacts_only_here": 1, "artifacts_shared": 1, "tables": 0,
            "entities_removed": 1, "entities_kept": 6, "relationships_removed": 2, "relationships_kept": 1,
            "entities_kept_by": {"named_elsewhere": 1, "artifact_elsewhere": 1, "data_table": 1,
                                 "ontology_instance": 1, "relationship_kept": 2}}


async def _links_to(db, entity) -> int:
    return (await _rows(db, "SELECT count(*) FROM graphrag.graph_relationships WHERE source_node_id = :e "
                            "OR target_node_id = :e", e=entity))[0][0]


@pytest.mark.parametrize("hard", [False, True])
async def test_each_delete_mode_keeps_what_other_documents_support(db, inbox, hard: bool) -> None:
    g = await _shared_graph(db, inbox)
    chunks_of_a = (await _rows(db, "SELECT count(*) FROM graphrag.chunks WHERE document_id = :d", d=g["doc"]["a.txt"]))[0][0]
    seen = await life.deletion_impact(g["iri"], hard=hard)
    assert {k: seen[k] for k in EXPECTED} == {**EXPECTED, "chunks": chunks_of_a}  # the same counts in both modes
    said = " ".join(seen["effects"])
    assert ("1 entities only it supports are removed" in said) if hard else ("Every entity and relationship stays" in said)
    assert "1 an ontology instance" in said and "1 linked from a data table" in said

    result = await life.delete_document(g["iri"], hard=hard)

    status = {r[0]: r[1] for r in await _rows(db, "SELECT id, status FROM graphrag.intelligence_artifacts")}
    assert (status[g["own"]], status[g["mixed"]]) == ("STALE", "ACTIVE")  # as the preview said
    names = {r[0] for r in await _rows(db, "SELECT name FROM graphrag.entities")}
    p1 = await _rows(db, "SELECT count(*) FROM graphrag.graph_relationships WHERE predicate_iri = 'p1'")
    p2 = await _rows(db, "SELECT source_document_id FROM graphrag.graph_relationships WHERE predicate_iri = 'p2'")
    p3 = (await _rows(db, "SELECT source_chunk_id, source_document_id, extra_metadata->'supporting_chunks' "
                          "FROM graphrag.graph_relationships WHERE predicate_iri = 'p3'"))[0]
    if hard:
        assert (result["entities_removed"], result["entities_kept"]) == (1, 6)
        assert names == {"X", "Y", "M", "R", "T", "Ibuprofen"}  # Z, supported only by a.txt, is gone
        assert await _links_to(db, g["ent"]["Z"]) == 0 and p1 == [(0,)]
        assert p2 == [(g["doc"]["b.txt"],)]  # b.txt's evidence stays; a.txt's row is gone
        assert p3 == (g["b"], g["doc"]["b.txt"], [str(g["b"])])  # evidence moved to the passage still in use
    else:
        assert names == {"X", "Y", "M", "R", "T", "Ibuprofen", "Z"}  # soft keeps everything: restore stays cheap
        assert p1 == [(1,)] and len(p2) == 2 and p3[1] == g["doc"]["a.txt"]
    # Nothing points at a chunk, document or entity that no longer exists.
    dangling = await _rows(db, """
        SELECT count(*) FROM graphrag.graph_relationships r
        WHERE (r.source_node_type = 'chunk' AND NOT EXISTS (SELECT 1 FROM graphrag.chunks c WHERE c.id = r.source_node_id))
           OR (r.target_node_type = 'chunk' AND NOT EXISTS (SELECT 1 FROM graphrag.chunks c WHERE c.id = r.target_node_id))
           OR (r.target_node_type = 'document'
               AND NOT EXISTS (SELECT 1 FROM graphrag.documents d WHERE d.id = r.target_node_id))
           OR (r.source_node_type = 'entity' AND NOT EXISTS (SELECT 1 FROM graphrag.entities e WHERE e.id = r.source_node_id))
           OR (r.target_node_type = 'entity' AND NOT EXISTS (SELECT 1 FROM graphrag.entities e WHERE e.id = r.target_node_id))""")
    assert dangling == [(0,)]

    if hard:
        with pytest.raises(ValueError, match="cannot be restored"):
            await life.restore_document(g["iri"])
        return
    # A soft delete is undone from what is stored: no model calls.
    done = await life.restore_document(g["iri"])
    assert done["action"] == "restored" and done["chunks"] == chunks_of_a
    assert (await _documents(db))["a.txt"][0] == "ACTIVE"
    status = {r[0]: r[1] for r in await _rows(db, "SELECT id, status FROM graphrag.intelligence_artifacts")}
    assert (status[g["own"]], status[g["mixed"]]) == ("ACTIVE", "ACTIVE")
    assert (await life.restore_document(g["iri"]))["action"] == "no-op"


@pytest.mark.parametrize("reason", ["named_elsewhere", "artifact_elsewhere", "data_table", "ontology_instance",
                                    "relationship_kept"])
async def test_each_reason_alone_keeps_an_entity(db, inbox, reason: str) -> None:
    """Take away every other support from one kept entity: it is then removed,
    so each reason on its own is what keeps it."""
    g = await _shared_graph(db, inbox)
    one = {"named_elsewhere": "X", "artifact_elsewhere": "R", "data_table": "T", "ontology_instance": "I",
           "relationship_kept": "Y"}[reason]
    seen = await life.deletion_impact(g["iri"], hard=True)
    assert seen["entities_kept_by"][reason] >= 1
    undo = {
        "named_elsewhere": ("DELETE FROM graphrag.graph_relationships WHERE source_node_id = :b AND target_node_id = :e", {}),
        "artifact_elsewhere": ("DELETE FROM graphrag.graph_relationships WHERE target_node_id = :e "
                               "AND source_node_type = 'intelligence_artifact'", {}),
        "data_table": ("DELETE FROM graphrag.graph_relationships WHERE target_node_id = :e AND relationship_type = 'tableEntity'", {}),
        "ontology_instance": ("DELETE FROM graphrag.ontology_instances", {}),
        "relationship_kept": ("DELETE FROM graphrag.graph_relationships WHERE target_node_id = :e "
                              "AND source_document_id = :bd AND predicate_iri = 'p2'", {}),
    }[reason]
    async with db() as s:
        await s.execute(text(undo[0]), {"b": g["b"], "e": g["ent"][one], "bd": g["doc"]["b.txt"]})
    if reason == "named_elsewhere":  # X is also an end of relationships kept by b.txt: take those away too
        async with db() as s:
            await s.execute(text("DELETE FROM graphrag.graph_relationships WHERE source_document_id = :bd "
                                 "AND source_node_type = 'entity'"), {"bd": g["doc"]["b.txt"]})
            await s.execute(text("UPDATE graphrag.graph_relationships SET extra_metadata = '{}' WHERE predicate_iri = 'p3'"))
    again = await life.deletion_impact(g["iri"], hard=True)
    assert again["entities_kept_by"][reason] == seen["entities_kept_by"][reason] - 1
    await life.delete_document(g["iri"], hard=True)
    names = {r[0] for r in await _rows(db, "SELECT name FROM graphrag.entities")}
    assert {"I": "Ibuprofen"}.get(one, one) not in names and await _links_to(db, g["ent"][one]) == 0


async def test_a_replaced_document_is_not_restored_beside_its_new_version(db, inbox) -> None:
    await _add(inbox)
    iri = await _iri(db, "a.txt")
    (inbox / "a2.txt").write_text("Note a, second version: zelorin can cause dizziness.", encoding="utf-8")
    await life.update_document(iri, inbox / "a2.txt")
    with pytest.raises(ValueError, match="replaced by a newer version"):
        await life.restore_document(iri)
