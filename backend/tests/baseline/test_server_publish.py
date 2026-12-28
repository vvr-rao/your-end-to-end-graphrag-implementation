"""Publishing a local graph to a server's database (ingestion/server_publish.py).

Two `_test` databases stand in for this computer and the server. The server is
set up like Supabase behind Render: ONE database holding the graph AND CHAT's
own tables (conversations, saved answers, CHAT settings), a role CHAT connects
as, and a size quota. Needs ONTOLOGY_BUILD_TEST_DSN (a migrated database whose
name ends in _test) and the Postgres client tools; CI installs both.

The poolers: with YEGI_TEST_POOLER_SESSION_DSN / YEGI_TEST_POOLER_TX_DSN (PgBouncer
in session and transaction mode in front of the server database, as Supabase's
pooler), CHAT's reset after a switch is also checked through each.
"""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import asyncpg
import pytest

from backend.app.ingestion import server_publish as sp
from backend.app.ingestion.control import IngestError

DSN = os.environ.get("ONTOLOGY_BUILD_TEST_DSN", "")
TOOLS = all(shutil.which(t) for t in ("pg_dump", "pg_restore", "psql"))
pytestmark = [
    pytest.mark.skipif(not DSN.split("?")[0].endswith("_test"), reason="needs ONTOLOGY_BUILD_TEST_DSN (*_test)"),
    pytest.mark.skipif(not TOOLS and not os.environ.get("CI"), reason="needs pg_dump, pg_restore and psql"),
]
LOCAL, SERVER = "yegi_publish_local_test", "yegi_publish_server_test"
READER, READER_PASSWORD = "yegi_render_test", "render-Pw-7c41"  # the role CHAT on Render connects as
SECRET_PASSWORD = "srv-Secret-93af"  # the server address's password: must never be shown


def _url(name: str, user: str | None = None, password: str | None = None) -> str:
    u = urlparse(DSN.replace("+asyncpg", ""))
    who = f"{user or u.username}:{password or u.password}"
    return f"postgresql://{who}@{u.hostname}:{u.port or 5432}/{name}"


def run(coro: Any) -> Any:
    return asyncio.run(coro)


async def _insert(con: asyncpg.Connection, table: str, **values: Any) -> Any:
    cols = ", ".join(values)
    marks = ", ".join(f"${i}" for i in range(1, len(values) + 1))
    return await con.fetchval(f"INSERT INTO graphrag.{table} ({cols}) VALUES ({marks}) RETURNING id", *values.values())


def _vector(seed: int) -> str:
    return "[" + ",".join(str(((seed * 31 + i) % 17) / 17) for i in range(1024)) + "]"


async def _graph(con: asyncpg.Connection, documents: int, tag: str) -> None:
    for d in range(documents):
        doc = await _insert(con, "documents", document_identifier=f"{tag}-{d}", title=f"{tag} document {d}",
                            document_hash=f"{tag}{d}")
        await con.execute("INSERT INTO graphrag.chunks (document_id, chunk_index, token_count, chunk_identifier, text, "
                          "embedding) VALUES ($1, 0, 5, $2, $3, $4::vector)", doc, f"{tag}-{d}-0", f"{tag} text {d}",
                          _vector(d))
    await con.execute("INSERT INTO graphrag.ontology_classes (iri, namespace) VALUES ($1, 'https://example.org/')",
                      f"https://example.org/{tag}#Thing")
    await con.execute("INSERT INTO graphrag.deleted_documents (document_identifier, evidence_ids, evidence_iris) "
                      "VALUES ($1, '{}', '{}')", f"{tag}-deleted")


async def _conversation(con: asyncpg.Connection, question: str) -> uuid.UUID:
    conv = await _insert(con, "conversations", id=uuid.uuid4(), conversation_identifier=str(uuid.uuid4()))
    turn = await _insert(con, "conversation_turns", id=uuid.uuid4(), conversation_id=conv, turn_index=0,
                         user_question=question, retrieval_mode="simple_qa")
    rr = await _insert(con, "retrieval_runs", id=uuid.uuid4(), conversation_turn_id=turn, resolved_query=question,
                       retrieval_mode="simple_qa", graph_hops=1, graph_version=1)
    await _insert(con, "retrieval_evidence", id=uuid.uuid4(), retrieval_run_id=rr, evidence_uuid=uuid.uuid4(), rank=1,
                  evidence_kind="chunk")
    return conv


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    template = urlparse(DSN).path.lstrip("/")

    async def build() -> None:
        admin = await asyncpg.connect(_url("postgres"))
        try:
            for name in (LOCAL, SERVER):
                await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
                await admin.execute(f'CREATE DATABASE "{name}" TEMPLATE "{template}"')
            for role in (READER, "yegi_publisher_test"):
                if not await admin.fetchval("SELECT 1 FROM pg_roles WHERE rolname = $1", role):
                    await admin.execute(f'CREATE ROLE "{role}" LOGIN')
            await admin.execute(f"ALTER ROLE \"{READER}\" PASSWORD '{READER_PASSWORD}'")
            await admin.execute(f"ALTER ROLE yegi_publisher_test PASSWORD '{SECRET_PASSWORD}'")
        finally:
            await admin.close()
        for name, docs in ((LOCAL, 3), (SERVER, 1)):
            con = await asyncpg.connect(_url(name))
            try:
                for t in ("chunks", "documents", "ontology_classes", "deleted_documents", "retrieval_evidence",
                          "retrieval_runs", "conversation_turns", "conversations"):
                    await con.execute(f"DELETE FROM graphrag.{t}")
                await _graph(con, docs, "local" if name == LOCAL else "server")
                if name == SERVER:
                    await _conversation(con, "asked on the server before the publish")
                    await con.execute("INSERT INTO graphrag.chat_settings (key, value) VALUES ('chat.top_k', '7')")
                    await con.execute(f"GRANT USAGE ON SCHEMA graphrag TO \"{READER}\"")
                    await con.execute(f"GRANT SELECT ON ALL TABLES IN SCHEMA graphrag TO \"{READER}\"")
                    await con.execute(f"GRANT INSERT, UPDATE ON graphrag.conversations, graphrag.conversation_turns "
                                      f"TO \"{READER}\"")
                    # The publisher: owns nothing, but may act as the owner (like Supabase's postgres role).
                    owner = urlparse(DSN).username
                    await con.execute(f'GRANT "{owner}" TO yegi_publisher_test')
            finally:
                await con.close()

    run(build())
    monkeypatch.setenv("YEGI_BACKUPS_DIR", str(tmp_path / "backups"))
    monkeypatch.setattr(sp, "server_settings", lambda: {"lock_timeout_seconds": 0.5, "lock_attempts": 2})
    server = sp.parse(_url(SERVER, "yegi_publisher_test", SECRET_PASSWORD))
    return {"local": sp.parse(_url(LOCAL)), "server": server, "backups": tmp_path / "backups"}


async def _counts(name: str, schema: str = "graphrag") -> dict[str, int | None]:
    con = await asyncpg.connect(_url(name))
    try:
        out: dict[str, int | None] = {}
        for t in ("documents", "conversations", "retrieval_evidence", "chat_settings", "deleted_documents"):
            exists = await con.fetchval("SELECT to_regclass($1) IS NOT NULL", f"{schema}.{t}")
            out[t] = await con.fetchval(f"SELECT count(*) FROM {schema}.{t}") if exists else None
        out["incoming"] = await con.fetchval("SELECT to_regnamespace('graphrag_incoming') IS NOT NULL")
        out["previous"] = await con.fetchval("SELECT to_regnamespace('graphrag_previous') IS NOT NULL")
        return out
    finally:
        await con.close()


def _publish(world: dict[str, Any], lines: list[str], **opts: Any) -> sp.Result:
    return run(sp.publish(sp.Options(quota_mb=opts.pop("quota_mb", 10_000), **opts), say=lines.append,
                          local=world["local"], server=world["server"]))


def test_every_table_of_the_graph_schema_has_a_side() -> None:
    async def tables() -> dict[str, str | None]:
        con = await asyncpg.connect(DSN.replace("+asyncpg", ""))
        try:
            return await sp.schema_tables(con, "graphrag")
        finally:
            await con.close()
    for table, comment in run(tables()).items():
        assert sp.side_of(table, comment)[0] is not None, f"graphrag.{table} needs a side in server_publish.py"
    assert sp.side_of("deleted_documents", None)[0] == "graph"  # removals from THIS graph travel with it


def test_publish_replaces_the_graph_only(world: dict[str, Any]) -> None:
    """Conversations, saved answers and CHAT settings on the server survive; the
    old graph is kept for Roll back; deleted_documents comes with the new graph."""
    before = run(_counts(SERVER))
    lines: list[str] = []
    result = _publish(world, lines)
    after = run(_counts(SERVER))
    assert after["documents"] == 3 and before["documents"] == 1
    assert after["conversations"] == before["conversations"] == 1
    assert after["retrieval_evidence"] == 1 and after["chat_settings"] == 1
    assert after["deleted_documents"] == 1 and not after["incoming"] and after["previous"]
    assert run(_deleted(SERVER)) == ["local-deleted"]  # the removals of the graph it now has
    kept = run(_counts(SERVER, "graphrag_previous"))
    assert kept["documents"] == 1 and kept["conversations"] is None  # CHAT's tables moved, not copied
    assert result.backup and result.backup.exists() and result.backup.parent == world["backups"]
    assert {"pre-data", "data", "post-data", "switch"} <= set(result.seconds)


def test_a_second_publish_backs_up_the_older_roll_back_copy_first(world: dict[str, Any]) -> None:
    """The backup of graphrag does not hold graphrag_previous: the dry run says so,
    and the publish saves it to a file of its own before deleting it."""
    _publish(world, [])  # now graphrag_previous holds the server's first graph (1 document)
    report = run(sp.inspect(world["server"], sp.Options(quota_mb=10_000), local=world["local"]))
    text = "\n".join(report.lines)
    assert "is deleted first. It is NOT in the backup of step 1" in text
    lines: list[str] = []
    _publish(world, lines)
    saved = sorted(world["backups"].glob("server-graphrag_previous-*.dump"))
    assert len(saved) == 1 and saved[0].stat().st_size > 0
    said = "\n".join(lines)
    assert said.index("Backup of the graph kept for Roll back saved") < said.index("The graph kept for Roll back was deleted")
    listed = subprocess.run(["pg_restore", "--list", str(saved[0])], capture_output=True, text=True, check=True).stdout
    assert "graphrag_previous" in listed and "documents" in listed


async def _deleted(name: str) -> list[str]:
    con = await asyncpg.connect(_url(name))
    try:
        return [r[0] for r in await con.fetch("SELECT document_identifier FROM graphrag.deleted_documents")]
    finally:
        await con.close()


def test_roll_back_gives_the_previous_graph_and_keeps_new_conversations(world: dict[str, Any]) -> None:
    _publish(world, [])

    async def ask() -> None:
        con = await asyncpg.connect(_url(SERVER))
        try:
            await _conversation(con, "asked after the publish")
        finally:
            await con.close()
    run(ask())
    run(sp.roll_back(say=lambda _: None, server=world["server"]))
    now = run(_counts(SERVER))
    assert now["documents"] == 1 and now["conversations"] == 2 and now["chat_settings"] == 1
    assert run(_counts(SERVER, "graphrag_previous"))["documents"] == 3  # Roll back again returns to it
    run(sp.roll_back(say=lambda _: None, server=world["server"]))
    assert run(_counts(SERVER))["documents"] == 3 and run(_counts(SERVER))["conversations"] == 2


def test_a_failed_check_leaves_the_server_untouched(world: dict[str, Any]) -> None:
    async def other_version() -> None:
        con = await asyncpg.connect(_url(SERVER))
        try:
            await con.execute("UPDATE graphrag.alembic_version SET version_num = '0018_saved_sources'")
        finally:
            await con.close()
    before = run(_counts(SERVER))
    with pytest.raises(IngestError, match="quota"):
        _publish(world, [], quota_mb=1)  # two copies do not fit
    run(other_version())
    with pytest.raises(IngestError, match="migration versions differ"):
        _publish(world, [])
    assert run(_counts(SERVER)) == before
    assert not world["backups"].exists() or not list(world["backups"].iterdir())  # refused before the backup


def test_replace_in_place_when_two_copies_do_not_fit(world: dict[str, Any]) -> None:
    big = run(_server_bytes())
    lines: list[str] = []
    with pytest.raises(IngestError, match="two copies do not fit"):
        _publish(world, lines, quota_mb=(big + 300_000) / 1e6, room_share=0)
    _publish(world, lines, quota_mb=(big + 300_000) / 1e6, room_share=0, replace_in_place=True)
    now = run(_counts(SERVER))
    assert now["documents"] == 3 and now["conversations"] == 1 and not now["previous"]
    assert run(_comment(SERVER, "graphrag")).startswith("published on ")
    assert any("paused" in line for line in lines) and any("answers again" in line for line in lines)

    async def paused() -> bool:
        con = await asyncpg.connect(_url(SERVER))
        try:
            return await con.fetchval("SELECT updating FROM graphrag.chat_status WHERE id = 1")
        finally:
            await con.close()
    assert run(paused()) is False


async def _server_bytes() -> int:
    con = await asyncpg.connect(_url(SERVER))
    try:
        return int(await con.fetchval("SELECT pg_database_size(current_database())"))
    finally:
        await con.close()


def test_a_long_query_on_chats_tables_makes_the_switch_give_up_cleanly(world: dict[str, Any]) -> None:
    """The switch waits lock_timeout, tries again, then gives up: nothing changed,
    and no rename queues every new question behind it. A long query on a graph
    table does not stop it."""
    async def scenario() -> tuple[dict[str, Any], str]:
        holder = await asyncpg.connect(_url(SERVER))
        reader = await asyncpg.connect(_url(SERVER))
        try:
            tr = holder.transaction()
            await tr.start()
            await holder.fetch("SELECT * FROM graphrag.conversations")  # an answer being saved, held open
            g = reader.transaction()
            await g.start()
            await reader.fetch("SELECT * FROM graphrag.chunks")  # a long graph read: does not matter
            try:
                await sp.publish(sp.Options(quota_mb=10_000), say=lambda _: None, local=world["local"],
                                 server=world["server"])
            except IngestError as exc:
                message = str(exc)
            else:
                message = ""
            await tr.rollback()
            await g.rollback()
            return await _counts(SERVER), message
        finally:
            await holder.close()
            await reader.close()
    before = run(_counts(SERVER))
    after, message = run(scenario())
    assert "could not get its locks" in message
    assert after == before  # no incoming schema left, no previous made, same graph
    _publish(world, [])  # once the query is gone it works
    assert run(_counts(SERVER))["documents"] == 3


def test_the_new_graph_has_the_old_owner_and_grants(world: dict[str, Any]) -> None:
    """Checked as the role CHAT on Render connects as."""
    _publish(world, [])

    async def as_reader() -> tuple[int, bool]:
        con = await asyncpg.connect(_url(SERVER, READER, READER_PASSWORD))
        try:
            n = await con.fetchval("SELECT count(*) FROM graphrag.chunks")
            await _conversation_by_reader(con)
            owner = await con.fetchval("SELECT nspowner::regrole::text FROM pg_namespace WHERE nspname = 'graphrag'")
            return n, owner == urlparse(DSN).username
        finally:
            await con.close()
    n, same_owner = run(as_reader())
    assert n == 3 and same_owner

    async def kinds() -> dict[str, Any]:
        con = await asyncpg.connect(_url(SERVER))
        try:
            return (await sp._privileges(con, "graphrag"))["tables"]
        finally:
            await con.close()
    # The driver returns pg_class.relkind as bytes; a sequence read as a table was
    # given ALTER TABLE ... OWNER, refused when listed before its table.
    seen = run(kinds())
    assert seen["graph_version_state_id_seq"]["kind"] == "S" and seen["documents"]["kind"] == "r"


async def _conversation_by_reader(con: asyncpg.Connection) -> None:
    await con.execute("INSERT INTO graphrag.conversations (id, conversation_identifier) VALUES ($1, $2)",
                      uuid.uuid4(), "by-render")


def test_the_address_never_appears(world: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    lines: list[str] = []
    report = run(sp.inspect(world["server"], sp.Options(quota_mb=10_000), local=world["local"]))
    _publish(world, lines)
    again = run(sp.inspect(world["server"], sp.Options(quota_mb=10_000), local=world["local"]))  # with a previous graph
    for text in (report.text(), again.text()):
        steps = re.findall(r"^  (\d)\. ", text, flags=re.M)
        assert steps == [str(i) for i in range(1, len(steps) + 1)] and len(steps) >= 3, text
    wrong = sp.parse(_url(SERVER, "yegi_publisher_test", "not-" + SECRET_PASSWORD))
    with pytest.raises(IngestError) as refused:
        run(sp.publish(sp.Options(), say=lines.append, local=world["local"], server=wrong))
    shown = "\n".join([report.text(), *lines, str(refused.value), capsys.readouterr().out])
    for secret in (SECRET_PASSWORD, "yegi_publisher_test", _url(SERVER, "yegi_publisher_test", SECRET_PASSWORD)):
        assert secret not in shown


def test_chat_reads_the_new_graph_after_the_switch(world: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """CHAT on the server (no separate conversations database) notices the new
    schema and renews its connections, directly and through both pooler modes."""
    from backend.app.core.config import get_settings
    from backend.app.db import engine as db_engine
    from backend.app.services import chat_pause

    addresses = {"direct": _url(SERVER)}
    for mode in ("SESSION", "TX"):
        if os.environ.get(f"YEGI_TEST_POOLER_{mode}_DSN"):
            addresses[mode.lower()] = os.environ[f"YEGI_TEST_POOLER_{mode}_DSN"]
        elif os.environ.get("CI"):
            pytest.fail(f"CI must set YEGI_TEST_POOLER_{mode}_DSN (PgBouncer in front of the server database)")

    from sqlalchemy.ext.asyncio import AsyncEngine

    renewed: list[int] = []
    real_dispose = AsyncEngine.dispose

    async def counted(self: AsyncEngine, close: bool = True) -> None:
        renewed.append(1)
        await real_dispose(self, close)

    monkeypatch.setattr(AsyncEngine, "dispose", counted)

    async def read_through(address: str) -> tuple[int, int]:
        from sqlalchemy import text

        monkeypatch.setenv("DATABASE_URL", address)
        monkeypatch.setenv("CONVERSATIONS_DATABASE_URL", address)  # as on Render: the same database
        get_settings.cache_clear()
        db_engine.reset_engine_cache()
        chat_pause._graph_schema = None
        engine = db_engine.get_engine()
        try:
            async with chat_pause.answering():
                async with engine.connect() as con:
                    first = (await con.execute(text("SELECT count(*) FROM graphrag.documents"))).scalar_one()
            await sp.publish(sp.Options(quota_mb=10_000), say=lambda _: None, local=world["local"],
                             server=world["server"])
            renewed.clear()
            async with chat_pause.answering():
                # Postgres re-plans a prepared statement after the rename (measured: it
                # reads the new graph even without this), but CHAT renews its
                # connections anyway, so nothing can keep reading graphrag_previous.
                assert renewed, "CHAT did not renew its connections after the switch"
                async with engine.connect() as con:
                    second = (await con.execute(text("SELECT count(*) FROM graphrag.documents"))).scalar_one()
            return first, second
        finally:
            await engine.dispose()
            db_engine.reset_engine_cache()
            get_settings.cache_clear()

    for name, address in addresses.items():
        run(_reset_server(world))
        first, second = run(read_through(address.replace("postgresql://", "postgresql+asyncpg://")))
        assert (first, second) == (1, 3), name


async def _reset_server(world: dict[str, Any]) -> None:
    """Back to the server's own one-document graph between pooler modes."""
    con = await asyncpg.connect(_url(SERVER))
    try:
        if await con.fetchval("SELECT to_regnamespace('graphrag_previous') IS NOT NULL"):
            if await con.fetchval("SELECT count(*) FROM graphrag.documents") == 3:
                await sp.roll_back(say=lambda _: None, server=world["server"])
            await con.execute("DROP SCHEMA graphrag_previous CASCADE")
    finally:
        await con.close()


def test_a_function_or_trigger_in_the_graph_schema_is_refused(world: dict[str, Any]) -> None:
    """The load renames the schema in SQL, which would also rewrite a function or
    trigger body to point at graphrag_incoming after the switch."""
    async def add(sql: str) -> None:
        con = await asyncpg.connect(_url(LOCAL))
        try:
            await con.execute(sql)
        finally:
            await con.close()
    opts = sp.Options(quota_mb=10_000)
    assert not run(sp.inspect(world["server"], opts, local=world["local"])).refusals
    run(add("CREATE FUNCTION graphrag.touch() RETURNS trigger LANGUAGE plpgsql AS "
            "$$ BEGIN PERFORM 1 FROM graphrag.documents; RETURN NEW; END $$"))
    refused = run(sp.inspect(world["server"], opts, local=world["local"])).refusals
    assert any("function touch" in r and "graphrag_incoming" in r for r in refused)
    run(add("ALTER FUNCTION graphrag.touch() SET SCHEMA public"))
    run(add("CREATE TRIGGER documents_touch BEFORE UPDATE ON graphrag.documents "
            "FOR EACH ROW EXECUTE FUNCTION public.touch()"))
    refused = run(sp.inspect(world["server"], opts, local=world["local"])).refusals
    assert any("trigger documents_touch on documents" in r for r in refused)
    before = run(_counts(SERVER))
    with pytest.raises(IngestError, match="trigger documents_touch"):
        _publish(world, [])
    assert run(_counts(SERVER)) == before
    run(add("DROP TRIGGER documents_touch ON graphrag.documents; DROP FUNCTION public.touch()"))


async def _add_big_rows(name: str) -> None:
    """Rows far over asyncio's 64 KiB line limit: a 2 MB passage, a 3 MB artifact
    with a large JSON payload, and a data table with a 3072-dimension vector."""
    con = await asyncpg.connect(_url(name))
    try:
        doc = await con.fetchval("SELECT id FROM graphrag.documents LIMIT 1")
        await con.execute("INSERT INTO graphrag.chunks (document_id, chunk_index, token_count, chunk_identifier, text, "
                          "embedding) VALUES ($1, 99, 5, 'big-0', $2, $3::vector)", doc, "lorem ipsum " * 180_000,
                          _vector(99))
        await con.execute("INSERT INTO graphrag.intelligence_artifacts (artifact_identifier, artifact_type, text, "
                          "graph_version, extra_metadata) VALUES ('big-artifact', 'StructuredTable', $1, 1, $2::jsonb)",
                          "a table " * 200_000,
                          '{"rows": [' + ",".join(f'{{"cell": "{i}", "value": "{"x" * 30}"}}' for i in range(40_000)) + "]}")
        await con.execute('CREATE TABLE graphrag.wide_vectors (id int PRIMARY KEY, v public.vector(3072))')
        await con.execute("COMMENT ON TABLE graphrag.wide_vectors IS 'yegi-structured-data:tables/wide_vectors.csv'")
        await con.execute("INSERT INTO graphrag.wide_vectors VALUES (1, $1::vector)",
                          "[" + ",".join(f"{i / 3072:.9f}" for i in range(3072)) + "]")
    finally:
        await con.close()


def test_rows_over_a_megabyte_are_published(world: dict[str, Any]) -> None:
    run(_add_big_rows(LOCAL))
    _publish(world, [])

    async def sizes() -> tuple[int, int, int]:
        con = await asyncpg.connect(_url(SERVER))
        try:
            return (await con.fetchval("SELECT length(text) FROM graphrag.chunks WHERE chunk_identifier = 'big-0'"),
                    await con.fetchval("SELECT jsonb_array_length(extra_metadata->'rows') FROM "
                                       "graphrag.intelligence_artifacts WHERE artifact_identifier = 'big-artifact'"),
                    await con.fetchval("SELECT vector_dims(v) FROM graphrag.wide_vectors"))
        finally:
            await con.close()
    assert run(sizes()) == (len("lorem ipsum " * 180_000), 40_000, 3072)


def test_a_failed_load_leaves_nothing_and_says_what_failed(world: dict[str, Any],
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """The load fails in the middle of the data (as asyncio's line limit did):
    nothing of the new graph stays on the server, the message is plain, and the
    next publish removes anything an earlier failure left."""
    real = sp.Rewriter.feed

    def fails_in_data(self: sp.Rewriter, line: str) -> list[str]:
        if "\tlocal text 1\t" in line:  # a passage row of the data section
            raise ValueError("Separator is not found, and chunk exceed the limit")
        return real(self, line)
    monkeypatch.setattr(sp.Rewriter, "feed", fails_in_data)
    before = run(_counts(SERVER))
    lines: list[str] = []
    with pytest.raises(IngestError) as failed:
        _publish(world, lines)
    message = str(failed.value)
    assert message.startswith("Publishing failed while loading the graph on the server: "
                              "a row of the graph was too long to read.")
    assert "was not changed" in message and "Separator" not in message
    assert run(_counts(SERVER)) == before  # no graphrag_incoming, no previous, the same graph
    monkeypatch.setattr(sp.Rewriter, "feed", real)

    async def leave_one() -> None:
        con = await asyncpg.connect(_url(SERVER))
        try:
            await con.execute("CREATE SCHEMA graphrag_incoming; CREATE TABLE graphrag_incoming.chunks (id int)")
        finally:
            await con.close()
    run(leave_one())  # as a crashed publish would
    lines.clear()
    _publish(world, lines)
    assert any("Removed graphrag_incoming, left on the server by an earlier publish that failed" in x for x in lines)
    assert run(_counts(SERVER))["documents"] == 3


async def _comment(name: str, schema: str) -> str | None:
    con = await asyncpg.connect(_url(name))
    try:
        return await con.fetchval("SELECT obj_description(to_regnamespace($1), 'pg_namespace')", schema)
    finally:
        await con.close()


def test_the_live_schema_says_where_it_came_from(world: dict[str, Any]) -> None:
    _publish(world, [])
    assert run(_comment(SERVER, "graphrag")).startswith("published on ")
    assert run(_comment(SERVER, "graphrag_previous")).startswith("replaced by a publish on ")
    run(sp.roll_back(say=lambda _: None, server=world["server"]))
    assert run(_comment(SERVER, "graphrag")).startswith("in use again after Roll back on ")
    assert run(_comment(SERVER, "graphrag_previous")).startswith("given back by Roll back on ")


def test_too_big_either_way_does_not_suggest_replace_in_place(world: dict[str, Any]) -> None:
    refused = run(sp.inspect(world["server"], sp.Options(quota_mb=1), local=world["local"])).refusals
    said = " ".join(refused)
    assert "does not fit, either beside the current one or in its place" in said
    assert "replace in place" not in said.lower()


EMPTY = "yegi_publish_empty_test"


def test_prepare_an_empty_server_then_an_older_one(world: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings -> Server: an empty database with the extensions is prepared by
    YEGI's migrations; an older one is backed up, then migrated."""
    from pydantic import SecretStr

    from backend.app.core.config import get_settings

    async def empty() -> None:
        admin = await asyncpg.connect(_url("postgres"))
        try:
            await admin.execute(f'DROP DATABASE IF EXISTS "{EMPTY}" WITH (FORCE)')
            await admin.execute(f'CREATE DATABASE "{EMPTY}" TEMPLATE template0')
        finally:
            await admin.close()
    run(empty())
    monkeypatch.setattr(get_settings(), "yegi_server_database_url", SecretStr(_url(EMPTY)))
    assert run(sp.check_server())["state"] == "missing_extensions"

    async def extensions() -> None:
        con = await asyncpg.connect(_url(EMPTY))
        try:
            await con.execute("CREATE EXTENSION vector; CREATE EXTENSION pg_trgm")
        finally:
            await con.close()
    run(extensions())
    assert run(sp.check_server())["state"] == "not_migrated"
    lines: list[str] = []
    after = run(sp.prepare_server(say=lines.append))
    assert after["state"] == "ok" and lines[-1] == "The server is ready."
    assert not list(world["backups"].glob("*.dump"))  # nothing to back up on an empty server

    async def older() -> None:
        con = await asyncpg.connect(_url(EMPTY))
        try:
            await con.execute("DROP TABLE graphrag.chat_settings")
            await con.execute("UPDATE graphrag.alembic_version SET version_num = $1", sp._revisions()[-2])
        finally:
            await con.close()
    run(older())  # as if 0019 had not run yet
    assert run(sp.check_server())["state"] == "older"
    lines.clear()
    assert run(sp.prepare_server(say=lines.append))["state"] == "ok"
    assert list(world["backups"].glob("server-graphrag-*.dump"))  # backed up first
    with pytest.raises(IngestError, match="Nothing to prepare"):
        run(sp.prepare_server(say=lines.append))
