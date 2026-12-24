"""Data tables: listed, shown, and deleted with their metadata and links. The
entities a table is linked to stay. Needs ONTOLOGY_BUILD_TEST_DSN."""
from __future__ import annotations

import json
import uuid

import pytest
from sqlalchemy import text

from backend.app.services.structured import table_admin

META = {"table_name": "enrollment_x", "row_count": 2, "description": "Participants per site and month.",
        "source": {"rel_path": "trials/enrollment.csv", "file_sha": "ab" * 32},
        "columns": [{"name": "site", "type": "text", "role": "dimension", "description": "Trial site"},
                    {"name": "participants", "type": "integer", "role": "measure", "description": "People enrolled"}]}


async def _loaded(db) -> dict:
    node = uuid.uuid4()
    async with db() as s:
        await s.execute(text('DROP TABLE IF EXISTS graphrag."enrollment_x"'))
        await s.execute(text('CREATE TABLE graphrag."enrollment_x" (site text, participants integer)'))
        await s.execute(text('''INSERT INTO graphrag."enrollment_x" VALUES ('Oslo', 10), ('Lyon', 5)'''))
        await s.execute(text('''COMMENT ON TABLE graphrag."enrollment_x" IS 'yegi-structured-data:trials/enrollment.csv' '''))
        await s.execute(text(
            "INSERT INTO graphrag.intelligence_artifacts (id, artifact_identifier, artifact_type, title, text, status, "
            "graph_version, extra_metadata) VALUES (:i, :n, 'TableMetadata', 'enrollment_x', 'x', 'ACTIVE', 1, "
            "CAST(:m AS jsonb))"), {"i": node, "n": f"urn:table:{node}", "m": json.dumps(META)})
        cls = (await s.execute(text("INSERT INTO graphrag.ontology_classes (iri, namespace, label) VALUES "
                                    "('https://ex.org/o#Site', 'https://ex.org/o#', 'Site') RETURNING id"))).scalar_one()
        ent = (await s.execute(text(
            "INSERT INTO graphrag.entities (entity_identifier, name, normalized_name, class_id, iri, extra_metadata) "
            "VALUES ('urn:e:oslo', 'Oslo', 'oslo', :c, 'urn:e:oslo', '{}') RETURNING id"), {"c": cls})).scalar_one()
        for kind, target_type, target in (("tableEntity", "entity", ent), ("tableColumn", "ontology_class", cls)):
            await s.execute(text(
                "INSERT INTO graphrag.graph_relationships (source_node_type, source_node_id, target_node_type, "
                "target_node_id, predicate_iri, relationship_type, relationship_source, source_artifact_id, graph_version, "
                "extra_metadata) VALUES ('intelligence_artifact', :s, :tt, :t, 'viao:assertsAbout', :k, "
                "'DOCUMENT_EXTRACTION', :s, 1, '{}')"),
                {"s": node, "tt": target_type, "t": target, "k": kind})
    return {"node": node, "entity": ent}


async def _one(db, sql: str, **kw):
    async with db() as s:
        return (await s.execute(text(sql), kw)).scalar_one()


async def test_a_table_is_listed_shown_and_deleted_with_its_metadata(db) -> None:
    g = await _loaded(db)
    listed = await table_admin.list_tables()
    assert [(t["name"], t["source"], t["rows"], t["columns"], t["loaded"]) for t in listed] == [
        ("enrollment_x", "trials/enrollment.csv", 2, 2, True)]
    md = await table_admin.table_markdown("enrollment_x")
    assert md.startswith("# Table `enrollment_x`") and "Participants per site and month." in md

    seen = await table_admin.deletion_impact("enrollment_x")
    assert seen["links"] == {"tableColumn": 1, "tableEntity": 1} and seen["rows"] == 2
    assert any("the entities themselves stay" in e for e in seen["effects"])
    assert await _one(db, "SELECT to_regclass('graphrag.\"enrollment_x\"') IS NOT NULL")  # reading changed nothing

    done = await table_admin.delete_table("enrollment_x")
    assert done["dropped"] and done["links"] == 2
    assert not await _one(db, "SELECT to_regclass('graphrag.\"enrollment_x\"') IS NOT NULL")
    assert await _one(db, "SELECT count(*) FROM graphrag.intelligence_artifacts WHERE artifact_type = 'TableMetadata'") == 0
    assert await _one(db, "SELECT count(*) FROM graphrag.graph_relationships WHERE source_node_id = :n", n=g["node"]) == 0
    assert await _one(db, "SELECT count(*) FROM graphrag.entities WHERE id = :e", e=g["entity"]) == 1  # entities stay
    assert await _one(db, "SELECT count(*) FROM graphrag.deleted_documents WHERE title = 'enrollment_x'") == 1
    assert await table_admin.list_tables() == []


async def test_an_unknown_table_is_refused_and_nothing_else_is_dropped(db) -> None:
    await _loaded(db)
    for name in ("nosuch", 'enrollment_x"; DROP TABLE graphrag.documents; --'):
        with pytest.raises(ValueError, match="There is no data table"):
            await table_admin.delete_table(name)
    assert await _one(db, "SELECT to_regclass('graphrag.documents') IS NOT NULL")
    assert await _one(db, "SELECT to_regclass('graphrag.\"enrollment_x\"') IS NOT NULL")
