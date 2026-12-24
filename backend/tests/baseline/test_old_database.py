"""CHAT on a database that misses the newest migration, or cannot save at all:
it answers, says that the answer was not saved, and reports what to do."""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import uuid

import httpx
import pytest
from sqlalchemy import text

from backend.app.services import schema_check
from backend.tests.baseline.support import DATA, ROOT

QUESTION = {"question": "Which organization sponsors the Lumen-1 trial?", "mode": "simple_qa", "use_structured_data": False}


@pytest.fixture(autouse=True)
def unchecked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(schema_check._Last, "status", schema_check.UNCHECKED)
    monkeypatch.setattr(schema_check._Last, "message", None)


async def _migrate(direction: str, revision: str) -> None:
    from alembic import command
    from alembic.config import Config

    from backend.app.db.engine import dispose_engine, reset_engine_cache

    await dispose_engine()
    await asyncio.to_thread(getattr(command, direction), Config(str(ROOT / "alembic.ini")), revision)
    reset_engine_cache()  # connections of the event loop the migration used
    for logger in logging.root.manager.loggerDict.values():  # alembic.ini switches off every other one
        if isinstance(logger, logging.Logger):
            logger.disabled = False
    logging.root.setLevel(logging.WARNING)


@pytest.fixture
async def graph(db, scripted, tmp_path, monkeypatch):
    """One document, its graph, and a question with an invented answer."""
    from backend.app.services.db_document_ingest import ingest_documents_folder
    from backend.app.services.db_entity_extract import extract_entities_streamed
    from backend.app.services.db_ontology_import import import_ontology_folder
    from backend.app.services.pipeline import run_merge

    monkeypatch.chdir(ROOT)
    await import_ontology_folder(run_merge(input_ontologies=[DATA / "trials_ontology.zip"], output_root=tmp_path / "o"))
    (tmp_path / "in").mkdir()
    shutil.copy(DATA / "texts" / "trial_report.txt", tmp_path / "in")
    await ingest_documents_folder(tmp_path / "in")
    await extract_entities_streamed(batch_size=2, max_cost_usd=1.0, relationship_gap_pass=False)
    return db


@pytest.fixture
async def at_0017(graph):
    await _migrate("downgrade", "0017_relationship_unique")
    yield graph
    await _migrate("upgrade", "head")


async def _runs(db) -> int:
    async with db() as s:
        return (await s.execute(text("SELECT count(*) FROM graphrag.retrieval_runs"))).scalar_one()


async def test_an_answer_at_0017(at_0017, caplog) -> None:
    caplog.set_level(logging.WARNING)
    chat: httpx.AsyncClient = await _start()
    said = [r.getMessage() for r in caplog.records if "DATABASE CHECK" in r.getMessage()]
    assert len(said) == 1 and "0017_relationship_unique" in said[0] and "this program needs 00" in said[0] and "db-migrate" in said[0]
    assert (await chat.get("/health")).json() == {"status": "ok", "database": "behind"}

    reply = await chat.post("/qa", json=QUESTION)
    assert reply.status_code == 200, reply.text
    got = reply.json()
    assert "Norvane" in got["answer"] and got["evidence"]
    assert got["saved"] is False and got["retrieval_run_id"] is None and "needs an update" in got["save_problem"]
    assert await _runs(at_0017) == 0  # nothing half saved

    # A conversation keeps the question and the answer; only the sources are missing.
    iri = (await chat.post("/conversations", json={"title": "t"})).json()["iri"]
    path = "/conversations/" + iri.replace("#", "%23")
    turn = (await chat.post(path + "/turns", json=QUESTION)).json()
    assert "Norvane" in turn["answer"] and turn["saved"] is False and turn["conversation_turn_id"]
    assert turn["save_problem"].startswith("The sources of this answer were not saved")
    assert "Norvane" in (await chat.get(path)).json()["turns"][0]["answer"]

    failed = [r.getMessage() for r in caplog.records if "not saved" in r.getMessage()]
    assert failed and all("sources" in m and "Norvane" not in m for m in failed)  # the reason, not the text

    # An answer saved before this version can still be traced.
    run = uuid.uuid4()
    async with at_0017() as s:
        await s.execute(text(
            "INSERT INTO graphrag.retrieval_runs (id, resolved_query, retrieval_mode, graph_hops, graph_version) "
            "VALUES (:i, 'q', 'simple_qa', 1, 1)"), {"i": run})
        await s.execute(text(
            "INSERT INTO graphrag.retrieval_evidence (id, retrieval_run_id, evidence_kind, evidence_uuid, rank, score, snippet) "
            "VALUES (gen_random_uuid(), :i, 'chunk', gen_random_uuid(), 1, 1, 'old text')"), {"i": run})
    (old,) = (await chat.get(f"/retrieval_runs/{run}")).json()["evidence"]
    assert (old["snippet"], old["sources"], old["source_deleted"]) == ("old text", None, False)

    # Migrated while CHAT runs: no restart needed.
    await _migrate("upgrade", "head")
    got = (await chat.post("/qa", json=QUESTION)).json()
    assert got["saved"] is True and got["save_problem"] is None
    traced = (await chat.get(f"/retrieval_runs/{got['retrieval_run_id']}")).json()
    assert traced["evidence"][0]["sources"][0]["title"]
    assert (await chat.get("/health")).json()["database"] == "ok"


async def _start() -> httpx.AsyncClient:
    """CHAT starts after the migration was taken away."""
    from backend.app.core.config import get_settings
    from backend.app.main import app, lifespan

    async with lifespan(app):
        pass
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test",
                             headers={"Authorization": f"Bearer {get_settings().bearer_token}"})


@pytest.mark.parametrize("name", ["_never_made", "_chat"])
async def test_an_answer_without_the_conversations_database(graph, monkeypatch, name: str) -> None:
    """It is missing, or exists without tables."""
    from backend.app.db.engine import dispose_engine
    from backend.app.db.local_schema import create_database
    from backend.app.ingestion import databases

    dsn = os.environ["DATABASE_URL"] + "_empty" + name
    if name == "_chat":
        await create_database(schema_check.get_settings().database_url + "_empty" + name)
    await dispose_engine()
    monkeypatch.setenv("CONVERSATIONS_DATABASE_URL", dsn)
    schema_check.get_settings.cache_clear()
    try:
        chat = await _start()
        assert (await chat.get("/health")).json()["database"] == ("behind" if name == "_chat" else "unreachable")
        reply = await chat.post("/qa", json=QUESTION)
        assert reply.status_code == 200 and "Norvane" in reply.json()["answer"] and reply.json()["saved"] is False
    finally:
        monkeypatch.delenv("CONVERSATIONS_DATABASE_URL")
        await dispose_engine()
        schema_check.get_settings.cache_clear()
        live = schema_check.get_settings().database_url
        async with databases.admin(live) as con:
            await databases.drop(con, databases.name_of(live) + "_empty" + name)


async def test_a_database_that_stops_while_saving(graph, scripted, monkeypatch) -> None:
    """The turn cannot be written either: the answer is returned outside the conversation."""
    from contextlib import asynccontextmanager

    from backend.app.db.session import conversation_scope
    from backend.app.services import db_conversation, retrieval

    started = await db_conversation.start_conversation(title="t")

    class ReadOnly:
        def __init__(self, session) -> None:
            self.session = session

        async def execute(self, sql, *a):
            if str(sql).split()[0] in ("INSERT", "UPDATE"):
                raise ConnectionError("gone")
            return await self.session.execute(sql, *a)

    @asynccontextmanager
    async def read_only():
        async with conversation_scope() as s:
            yield ReadOnly(s)

    for module in (db_conversation, retrieval):
        monkeypatch.setattr(module, "conversation_scope", read_only)
    out = await db_conversation.add_turn(conversation_iri=started["iri"], **QUESTION)
    assert "Norvane" in out["answer"] and out["evidence"]
    assert out["conversation_turn_id"] is None and out["saved"] is False and "not saved in the conversation" in out["save_problem"]


async def test_nothing_is_reported_when_saving_was_not_wanted(graph) -> None:
    from backend.app.services.retrieval import retrieve_and_answer

    res = await retrieve_and_answer(QUESTION["question"], mode="simple_qa", use_structured_data=False, persist=False)
    assert res.answer and not res.saved and res.save_problem is None
    assert await _runs(graph) == 0


async def test_startup_without_a_database(monkeypatch, caplog) -> None:
    from backend.app.db.engine import reset_engine_cache

    monkeypatch.setenv("DATABASE_URL", "postgresql://x:secret-word@localhost:1/none")
    reset_engine_cache()
    assert await schema_check.check_schema() == "unreachable"
    assert "DATABASE CHECK" in caplog.text and "secret-word" not in caplog.text
    reset_engine_cache()


def test_the_program_knows_its_newest_migration() -> None:
    revisions = schema_check._revisions()
    files = {p.stem for p in (ROOT / "backend/app/db/migrations/versions").glob("0*.py")}
    assert len(revisions) == len(files) and revisions[-1][:4] == max(files)[:4]
