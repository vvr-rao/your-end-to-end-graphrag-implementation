"""Saved answers: whole sources, hard deletes, their own database, and the
"updating" reply. Needs the throwaway test database."""
from __future__ import annotations

import asyncio
import shutil
import uuid
from pathlib import Path

import pytest
from sqlalchemy import text

from backend.tests.baseline.support import DATA

pytestmark = pytest.mark.usefixtures("scripted")


@pytest.fixture
async def own_conversations(db, monkeypatch):
    """Conversations in a database of their own, next to the test database."""
    import os

    from backend.app.db.engine import dispose_engine, get_conversation_engine, reset_engine_cache
    from backend.app.db.session import conversation_scope
    from backend.app.services.conversation_store import setup_conversations

    monkeypatch.setenv("CONVERSATIONS_DATABASE_URL", os.environ["DATABASE_URL"] + "_chat")
    reset_engine_cache()
    await setup_conversations()
    async with get_conversation_engine().begin() as con:
        await con.execute(text("TRUNCATE graphrag.conversations, graphrag.retrieval_runs CASCADE"))
    yield conversation_scope
    await dispose_engine()


async def _store(tmp_path: Path, *names: str) -> None:
    from backend.app.services.db_document_ingest import ingest_documents_folder

    folder = tmp_path / "in"
    folder.mkdir(exist_ok=True)
    for n in names:
        shutil.copy(DATA / "texts" / n, folder)
    await ingest_documents_folder(folder)


async def _save_answer(session_scope) -> None:
    """An answer that cites every chunk, one artifact from both documents and one
    from the trial report alone."""
    from backend.app.services import retrieval

    async with session_scope() as s:
        chunks = (await s.execute(text(
            "SELECT c.id, c.chunk_identifier, c.text, d.file_name FROM graphrag.chunks c "
            "JOIN graphrag.documents d ON d.id = c.document_id ORDER BY d.file_name"))).all()
        shared, single = uuid.uuid4(), uuid.uuid4()
        for aid, name, sources in ((shared, "shared", chunks), (single, "single", [c for c in chunks if "trial" in c[3]])):
            await s.execute(text(
                "INSERT INTO graphrag.intelligence_artifacts (id, artifact_identifier, artifact_type, text, graph_version) "
                "VALUES (:i, :n, 'Finding', :n, 1)"), {"i": aid, "n": name})
            for c in sources:
                await s.execute(text("INSERT INTO graphrag.artifact_sources (artifact_id, chunk_id) "
                                     "VALUES (:a, :c)"), {"a": aid, "c": c[0]})
    res = retrieval.RetrievalResult(answer="It worked.", mode="simple_qa", resolved_query="q")
    res.evidence = [{"kind": "chunk", "node_id": c[0], "iri": c[1], "text": c[2], "score": 1.0, "rank": i}
                    for i, c in enumerate(chunks)]
    res.evidence += [{"kind": "artifact", "node_id": a, "iri": n, "text": f"{n} finding", "score": 1.0, "rank": 9}
                     for a, n in ((shared, "shared"), (single, "single"))]
    await retrieval._persist_run(res, mode="simple_qa", resolved_query="q", matched_classes=[], matched_entities=[],
                                 matched_times=[], graph_hops=1, conversation_turn_id=None)


async def _saved(scope) -> dict[str, tuple]:
    """{source: (has text, marked as deleted)} of the saved evidence."""
    async with scope() as s:
        rows = (await s.execute(text(
            "SELECT evidence_iri, snippet, source_deleted_at, sources FROM graphrag.retrieval_evidence"))).all()
    return {(iri if iri in ("shared", "single") else sources[0]["title"]): (bool(snip), gone is not None)
            for iri, snip, gone, sources in rows}


async def test_hard_delete_also_empties_saved_sources(own_conversations, db, tmp_path, monkeypatch) -> None:
    from backend.app.services import db_document_lifecycle as life
    from backend.app.services.saved_sources import finish_deletions

    await _store(tmp_path, "trial_report.txt", "safety_note.txt")
    await _save_answer(db)
    before = await _saved(own_conversations)
    assert set(before.values()) == {(True, False)} and len(before) == 4
    docs = {d["title"]: d["iri"] for d in await life.list_documents()}
    (trial,) = [t for t in docs if "trial" in t]

    await life.delete_document(docs[trial])  # soft: nothing changes in old conversations
    assert await _saved(own_conversations) == before

    async def killed() -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(life, "finish_deletions", killed)
    with pytest.raises(KeyboardInterrupt):
        await life.delete_document(docs[trial], hard=True)
    assert await _saved(own_conversations) == before  # stopped in between
    assert await finish_deletions() == 2
    after = await _saved(own_conversations)
    assert after == {**before, trial: (False, True), "single": (False, True)}
    assert await finish_deletions() == 0


async def test_answer_outlives_the_graph(own_conversations, db, tmp_path) -> None:
    await _store(tmp_path, "trial_report.txt")
    await _save_answer(db)
    async with db() as s:
        await s.execute(text("TRUNCATE graphrag.documents, graphrag.intelligence_artifacts CASCADE"))
        assert (await s.execute(text("SELECT count(*) FROM graphrag.retrieval_runs"))).scalar_one() == 0
    assert set((await _saved(own_conversations)).values()) == {(True, False)}


async def test_existing_conversations_are_copied_once(db, tmp_path, monkeypatch) -> None:
    import os

    from backend.app.db.engine import dispose_engine, reset_engine_cache
    from backend.app.services.conversation_store import setup_conversations
    from backend.app.services.db_conversation import list_conversations, start_conversation

    started = await start_conversation(title='Say "hello"')
    await _store(tmp_path, "trial_report.txt")
    await _save_answer(db)
    await dispose_engine()
    monkeypatch.setenv("CONVERSATIONS_DATABASE_URL", os.environ["DATABASE_URL"] + "_chat")
    reset_engine_cache()
    copied = await setup_conversations()
    assert copied["conversations"] == 1 and copied["retrieval_evidence"] >= 3
    assert set((await setup_conversations()).values()) == {0}
    assert started["iri"] in {c["iri"] for c in await list_conversations()}
    assert 'Say "hello"' in {c["title"] for c in await list_conversations()}
    await dispose_engine()


async def test_chat_says_updating_while_the_graph_is_replaced(own_conversations) -> None:
    import httpx

    from backend.app.main import app
    from backend.app.services.chat_pause import answering, pause_chat

    token = {"Authorization": "Bearer dummy-bearer-token-long-enough-for-the-check", "Origin": "http://localhost:5173"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://x", headers=token) as chat:
        assert (await chat.get("/documents")).status_code == 200
        writing, finish = asyncio.Event(), asyncio.Event()

        async def answer() -> None:
            async with answering():
                writing.set()
                await finish.wait()

        running = asyncio.create_task(answer())
        await writing.wait()
        with pytest.raises(TimeoutError):
            async with pause_chat("Switching.", wait_seconds=1, expires_after=60):
                pass
        assert (await chat.get("/documents")).status_code == 200  # CHAT runs again
        finish.set()
        await running
        async with pause_chat("Switching.", wait_seconds=5, expires_after=60):
            busy = await chat.get("/documents")
            assert busy.status_code == 503 and int(busy.headers["Retry-After"]) > 0
            assert busy.json()["status"] == "updating" and "Switching" in busy.json()["detail"]
            assert busy.headers["access-control-allow-origin"]  # the browser can read it
            assert (await chat.get("/conversations")).status_code == 200
        assert (await chat.get("/documents")).status_code == 200


async def test_a_pause_ends_by_itself_if_the_program_dies(own_conversations) -> None:
    from backend.app.services.chat_pause import GraphUpdating, answering, set_status

    await set_status(True, "x", expires_after=60)
    with pytest.raises(GraphUpdating):
        async with answering():
            pass
    await set_status(True, "x", expires_after=0)
    async with answering():
        pass
