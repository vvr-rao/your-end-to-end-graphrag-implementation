"""Publish to a server, without a database: the SQL sent, the address rules, the
grants, and the user's own yes."""
from __future__ import annotations

import argparse
import asyncio

import asyncpg
import pytest

from backend.app.ingestion import server_publish as sp
from backend.app.ingestion.control import IngestError

DUMP = """--
-- PostgreSQL database dump
--
SET statement_timeout = 0;
SET transaction_timeout = 0;
CREATE SCHEMA graphrag;
CREATE TABLE graphrag.chunks (
    id uuid NOT NULL,
    text text NOT NULL,
    embedding public.vector(1024)
);
CREATE TABLE graphrag.conversations (
    id uuid NOT NULL
);
CREATE INDEX chunks_embedding_hnsw ON graphrag.chunks USING hnsw (embedding public.vector_cosine_ops);
CREATE INDEX entities_name_trgm ON graphrag.entities USING gin (normalized_name public.gin_trgm_ops);
CREATE INDEX conversation_turns_conversation_idx ON graphrag.conversation_turns USING btree (conversation_id);
COPY graphrag.chunks (id, text, embedding) FROM stdin;
1\tgraphrag.chunks is a name in the TEXT; public.vector too\t[0.1,0.2]
\\.
COPY graphrag.conversations (id) FROM stdin;
2
\\.
ALTER TABLE ONLY graphrag.retrieval_runs
    ADD CONSTRAINT retrieval_runs_pkey PRIMARY KEY (id);
"""


def _rewrite(text: str, **kw: object) -> str:
    r = sp.Rewriter(from_schema="graphrag", to_schema="graphrag_incoming", **kw)  # type: ignore[arg-type]
    out: list[str] = []
    for line in text.splitlines(keepends=True):
        out += r.feed(line)
    return "".join(out + r.flush())


def test_the_schema_is_renamed_in_ddl_and_data_rows_are_untouched() -> None:
    out = _rewrite(DUMP, ext_map={})
    assert "CREATE SCHEMA graphrag_incoming;" in out
    assert "CREATE TABLE graphrag_incoming.chunks (" in out
    assert "COPY graphrag_incoming.chunks (id, text, embedding) FROM stdin;" in out
    assert "1\tgraphrag.chunks is a name in the TEXT; public.vector too\t[0.1,0.2]\n" in out  # the row as it was
    assert "public.vector(1024)" in out  # same extension schema on both sides: unchanged


def test_extension_objects_follow_the_servers_schema() -> None:
    """Supabase keeps pgvector and pg_trgm in `extensions`, a local Postgres in `public`."""
    out = _rewrite(DUMP, ext_map={"vector": "extensions", "pg_trgm": "extensions"})
    assert "embedding extensions.vector(1024)" in out
    assert "(embedding extensions.vector_cosine_ops)" in out and "(normalized_name extensions.gin_trgm_ops)" in out
    assert "public.vector too" in out  # never inside data


def test_chats_tables_and_their_indexes_are_never_sent() -> None:
    out = _rewrite(DUMP, ext_map={})
    for chat in ("conversations", "conversation_turns", "retrieval_runs"):
        assert f"graphrag_incoming.{chat}" not in out
    assert "\n2\n" not in out  # the conversation's row


def test_an_older_server_gets_no_setting_it_does_not_know() -> None:
    assert "transaction_timeout" not in _rewrite(DUMP, ext_map={}, drop_prefixes=("SET transaction_timeout",))
    assert "transaction_timeout" in _rewrite(DUMP, ext_map={})


def test_sides() -> None:
    assert sp.side_of("conversations", None)[0] == "chat"
    assert sp.side_of("retrieval_evidence", None)[0] == "chat"
    assert sp.side_of("deleted_documents", None)[0] == "graph"
    assert sp.side_of("prices", "yegi-structured-data:tables/prices.csv")[0] == "graph"
    assert sp.side_of("mystery", None)[0] is None
    assert not set(sp.CHAT_TABLES) & set(sp.GRAPH_TABLES)


def test_the_address_is_scrubbed_from_everything() -> None:
    t = sp.parse("postgresql://postgres.abcdefghijkl:s3cret-PW@aws-1-eu-west-1.pooler.supabase.com:5432/postgres")
    assert t.tls and t.port == 5432 and t.user == "postgres.abcdefghijkl"
    said = sp.scrub('connection to "aws-1-eu-west-1.pooler.supabase.com" as postgres.abcdefghijkl with s3cret-PW '
                    "failed; tried postgresql://postgres.abcdefghijkl:s3cret-PW@aws-1-eu-west-1.pooler.supabase.com/x", t)
    for secret in ("s3cret-PW", "abcdefghijkl", "aws-1-eu-west-1"):
        assert secret not in said
    assert "postgres://" not in sp.scrub("see postgres://u:p@h/db")
    assert "PGPASSWORD" not in " ".join(["pg_dump", "-Fc"])  # the password goes in the environment
    assert t.libpq_env()["PGPASSWORD"] == "s3cret-PW" and t.libpq_env()["PGSSLMODE"] == "require"


def test_a_remote_server_is_always_encrypted() -> None:
    assert sp.parse("postgresql://u:p@db.example.com/x").tls
    assert not sp.parse("postgresql://u:p@localhost/x").tls
    assert sp.parse("postgresql://u:p@localhost/x?sslmode=require").tls
    with pytest.raises(IngestError):
        sp.parse("mysql://u:p@h/x")


def test_grants_are_read_from_acl_items() -> None:
    assert sp._grants(['authenticator=r/postgres', '=U/postgres', '"weird role"=arwd/postgres'], "TABLE s.t") == [
        'GRANT SELECT ON TABLE s.t TO "authenticator"', "GRANT USAGE ON TABLE s.t TO PUBLIC",
        'GRANT INSERT, SELECT, UPDATE, DELETE ON TABLE s.t TO "weird role"']


def test_a_write_to_the_server_needs_a_typed_yes(monkeypatch: pytest.MonkeyPatch) -> None:
    """No flag gives it: without a terminal it refuses, so a program cannot confirm."""
    from backend.app.ingestion import cli

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(IngestError, match="your own yes"):
        cli._typed("publish", "write to the server")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    with pytest.raises(IngestError, match="Not confirmed"):
        cli._typed("publish", "write to the server")
    monkeypatch.setattr("builtins.input", lambda _: "publish")
    cli._typed("publish", "write to the server")


def test_publish_to_server_has_no_yes_flag() -> None:
    from backend.app.ingestion.cli import add_parser

    parser = argparse.ArgumentParser()
    add_parser(parser.add_subparsers())
    for action in ("publish-to-server", "server-rollback", "restore-server-backup"):
        with pytest.raises(SystemExit):
            parser.parse_args(["ingest", action, *(["x.dump"] if action == "restore-server-backup" else []), "--yes"])


def test_no_server_set_says_how(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "yegi_server_database_url", None)
    assert not sp.configured()
    with pytest.raises(IngestError, match="YEGI_SERVER_DATABASE_URL"):
        sp.target()
    assert asyncio.run(sp.status()) == {"configured": False}


def test_tool_output_lines_have_no_length_limit() -> None:
    """asyncio's own reader stops at 64 KiB; a COPY row can be megabytes."""
    async def lines(data: bytes) -> list[bytes]:
        stream = asyncio.StreamReader()
        stream.feed_data(data)
        stream.feed_eof()
        return [x async for x in sp._lines(stream)]
    big = b"x" * (3 * 1024 * 1024 + 7)
    data = b"COPY a FROM stdin;\n" + big + b"\n" + b"\\.\n" + b"tail without newline"
    assert asyncio.run(lines(data)) == [b"COPY a FROM stdin;\n", big + b"\n", b"\\.\n", b"tail without newline"]
    assert asyncio.run(lines(b"")) == []


def test_errors_are_said_in_plain_words() -> None:
    t = sp.parse("postgresql://u.ref:pw@aws-1-x.pooler.supabase.com:5432/postgres")
    said = sp.plain_error(ValueError("Separator is not found, and chunk exceed the limit"))
    assert said == "a row of the graph was too long to read"
    assert sp.plain_error(ConnectionResetError()) == "the connection to the server was lost"
    assert sp.plain_error(KeyError("x")) == "an unexpected error (KeyError)"
    out = sp._failed("loading the graph on the server", said, t, False, None)
    assert out == ("Publishing failed while loading the graph on the server: a row of the graph was too long to "
                   "read. The graph CHAT uses on the server was not changed.")
    after_drop = sp._failed("loading the graph on the server", said, t, True, None)
    assert "restore-server-backup" in after_drop and "not changed" not in after_drop


def test_the_typed_prompt_reads_well(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.ingestion import cli

    asked: list[str] = []
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda q: asked.append(q) or "publish")
    cli._typed("publish", "write to the server")
    assert asked == ["\nType publish to write to the server: "]


class _FakeServer:
    """A connection to a server in a given state."""

    def __init__(self, extensions: dict[str, str], version: str | None, documents: int = 0) -> None:
        self.extensions, self.version, self.documents = extensions, version, documents

    async def fetch(self, sql: str, *args: object) -> list[dict[str, str]]:
        return [{"extname": k, "nspname": v, "extversion": "1"} for k, v in self.extensions.items()]

    async def fetchval(self, sql: str, *args: object) -> object:
        if "to_regclass" in sql:
            return self.version is not None
        if "alembic_version" in sql:
            return self.version
        return self.documents

    async def close(self) -> None:
        pass


def _server_state(monkeypatch: pytest.MonkeyPatch, url: str | None, connect: object = None) -> dict[str, object]:
    from pydantic import SecretStr

    from backend.app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "yegi_server_database_url", SecretStr(url) if url else None)
    if connect is not None:
        monkeypatch.setattr(sp, "connect", connect)
    return asyncio.run(sp.check_server())


SUPA = "postgresql://postgres.abcdefghijkl:pw@aws-1-eu-west-1.pooler.supabase.com:{port}/postgres"


def test_the_server_check_says_what_to_do_in_each_state(monkeypatch: pytest.MonkeyPatch) -> None:
    head = sp._head()

    def server(con: object = None, exc: BaseException | None = None) -> object:
        async def fake(t: sp.Target, *, timeout: float = 20) -> object:
            if exc is not None:
                raise IngestError("The server could not be reached") from exc
            return con
        return fake

    states = {
        "no_address": _server_state(monkeypatch, None),
        "transaction_pooler": _server_state(monkeypatch, SUPA.format(port=6543)),
        "password_refused": _server_state(monkeypatch, SUPA.format(port=5432),
                                          server(exc=asyncpg.exceptions.InvalidPasswordError("no"))),
        "cannot_connect": _server_state(monkeypatch, SUPA.format(port=5432), server(exc=OSError("timed out"))),
        "missing_extensions": _server_state(monkeypatch, SUPA.format(port=5432),
                                            server(_FakeServer({"vector": "extensions"}, None))),
        "not_migrated": _server_state(monkeypatch, SUPA.format(port=5432),
                                      server(_FakeServer({"vector": "extensions", "pg_trgm": "extensions"}, None))),
        "older": _server_state(monkeypatch, SUPA.format(port=5432),
                               server(_FakeServer({"vector": "extensions", "pg_trgm": "extensions"},
                                                  sp._revisions()[-2]))),
        "newer": _server_state(monkeypatch, SUPA.format(port=5432),
                               server(_FakeServer({"vector": "extensions", "pg_trgm": "extensions"}, "0099_future"))),
        "ok": _server_state(monkeypatch, SUPA.format(port=5432),
                            server(_FakeServer({"vector": "extensions", "pg_trgm": "extensions"}, head, 4))),
    }
    for want, got in states.items():
        assert got["state"] == want, (want, got)
        assert "abcdefghijkl" not in str(got) and "pw@" not in str(got)  # never the address
    assert "Connect" in states["no_address"]["fix"] and "Session pooler" in states["no_address"]["fix"]
    assert "port 5432" in states["transaction_pooler"]["fix"]
    assert "postgres.<project-ref>" in states["password_refused"]["fix"]
    assert "docker compose up -d" in states["password_refused"]["fix"]
    assert "pg_trgm" in states["missing_extensions"]["fix"] and "Database -> Extensions" in states["missing_extensions"]["fix"]
    assert "Prepare the server" in states["not_migrated"]["fix"] and "backs the server's graph up" in states["older"]["fix"]
    assert "Update YEGI" in states["newer"]["fix"] and states["ok"]["documents"] == 4


def test_prepare_server_needs_a_typed_yes_and_has_no_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.ingestion import cli

    async def needs_prepare() -> dict[str, object]:
        return {"state": "not_migrated", "fix": "press Prepare the server"}
    monkeypatch.setattr(sp, "check_server", needs_prepare)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(IngestError, match="your own yes"):
        asyncio.run(cli._prepare_server(argparse.Namespace()))
    parser = argparse.ArgumentParser()
    cli.add_parser(parser.add_subparsers())
    with pytest.raises(SystemExit):
        parser.parse_args(["ingest", "prepare-server", "--yes"])
