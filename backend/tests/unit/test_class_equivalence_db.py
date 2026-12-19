"""Equivalence groups in the database (migration 0015): import sets
primary_class_id, extraction reads the secondary -> primary map, and the
retrieval class walk crosses owl:equivalentClass.

Skipped unless ONTOLOGY_BUILD_TEST_DSN points at a migrated database named
``*_test`` (TRUNCATEs the graph tables).
"""
from __future__ import annotations

import pytest

from backend.tests.unit.test_structured_db import _SAFE, DSN

pytestmark = pytest.mark.skipif(
    not _SAFE, reason="set ONTOLOGY_BUILD_TEST_DSN to a migrated database named *_test")

FOAF = "http://xmlns.com/foaf/0.1/Person"
TRIAL = "https://example.org/yegi-test/trials/general.owl#TRL400076"
STUDENT = "https://example.org/yegi-test/trials/general.owl#Student"


def _ref(i):
    return {"kind": "entity", "iri": i, "name": i.rsplit("/", 1)[-1]}


CLASSES = {
    FOAF: {"name": "Person", "equivalent_to": [_ref(TRIAL)], "primary_class_iri": FOAF},
    TRIAL: {"name": "TRL400076", "labels": ["Person"], "equivalent_to": [_ref(FOAF)],
           "primary_class_iri": FOAF},
    STUDENT: {"name": "Student", "superclasses": [_ref(TRIAL)]},
}


@pytest.fixture
async def db(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DSN)
    from sqlalchemy import text

    from backend.app.db.engine import dispose_engine, reset_engine_cache
    from backend.app.db.session import session_scope

    reset_engine_cache()
    async with session_scope() as s:
        await s.execute(text("TRUNCATE graphrag.graph_relationships, graphrag.intelligence_artifacts, "
                             "graphrag.entities, graphrag.ontology_classes CASCADE"))
        for iri, rec in CLASSES.items():
            await s.execute(text(
                "INSERT INTO graphrag.ontology_classes (iri, namespace, label) VALUES (:i, 'ns', :l)"),
                {"i": iri, "l": (rec.get("labels") or [rec["name"]])[0]})
    yield session_scope
    await dispose_engine()


async def test_import_sets_primary_and_walk_crosses_equivalence(db):
    from sqlalchemy import text

    from backend.app.services import retrieval_sql
    from backend.app.services.db_entity_extract import _load_secondary_map
    from backend.app.services.db_ontology_import import (
        _apply_primary_classes,
        _materialize_ontology_edges,
    )

    async with db() as s:
        await _materialize_ontology_edges(s, CLASSES)
        assert await _apply_primary_classes(s, CLASSES) == 1
    assert await _load_secondary_map() == {TRIAL: FOAF}

    async with db() as s:
        ids = dict((await s.execute(text("SELECT iri, id FROM graphrag.ontology_classes"))).all())
        # A question matching foaf:Person reaches Student, typed under the test ontology's
        # Person (its equivalent), with the subclass hop counted once.
        sub = await retrieval_sql.fetch_class_subtree(s, [ids[FOAF]], max_depth=1)
    assert {ids[FOAF], ids[TRIAL], ids[STUDENT]} <= sub

    # Re-import with the group dissolved clears the stale primary.
    plain = {k: {kk: vv for kk, vv in v.items() if kk != "primary_class_iri"} for k, v in CLASSES.items()}
    async with db() as s:
        assert await _apply_primary_classes(s, plain) == 0
    assert await _load_secondary_map() == {}
