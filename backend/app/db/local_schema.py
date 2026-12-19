"""Tables outside the graph database: conversations and ingestion control.

Alembic manages the graph. These two are small and belong to one installation,
so their tables are numbered lists of SQL statements: each is run once, in order,
and recorded in `schema_steps`. Add to the end of a list; never edit a step that
was released.
"""
from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

CONVERSATIONS_SCHEMA = "graphrag"  # the names the graph database uses for them
CONVERSATIONS: list[str] = [
    """
    CREATE TABLE conversations (
      id uuid PRIMARY KEY, conversation_identifier text UNIQUE NOT NULL,
      extra_metadata jsonb NOT NULL DEFAULT '{}', created_at timestamptz NOT NULL DEFAULT now());
    CREATE TABLE conversation_turns (
      id uuid PRIMARY KEY, conversation_id uuid NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
      turn_index integer NOT NULL, user_question text NOT NULL, resolved_question text,
      retrieval_mode text NOT NULL, answer_text text, extra_metadata jsonb NOT NULL DEFAULT '{}',
      created_at timestamptz NOT NULL DEFAULT now());
    CREATE INDEX conversation_turns_conversation_idx ON conversation_turns (conversation_id, turn_index);
    CREATE TABLE retrieval_runs (
      id uuid PRIMARY KEY, conversation_turn_id uuid REFERENCES conversation_turns(id) ON DELETE CASCADE,
      resolved_query text NOT NULL, retrieval_mode text NOT NULL, matched_classes jsonb NOT NULL DEFAULT '[]',
      matched_entities jsonb NOT NULL DEFAULT '[]', matched_time_instances jsonb NOT NULL DEFAULT '[]',
      graph_hops integer NOT NULL, retrieval_plan jsonb NOT NULL DEFAULT '{}', graph_version integer NOT NULL,
      created_at timestamptz NOT NULL DEFAULT now());
    CREATE INDEX retrieval_runs_turn_idx ON retrieval_runs (conversation_turn_id);
    CREATE TABLE retrieval_evidence (
      id uuid PRIMARY KEY, retrieval_run_id uuid NOT NULL REFERENCES retrieval_runs(id) ON DELETE CASCADE,
      evidence_kind text NOT NULL, evidence_uuid uuid NOT NULL, evidence_iri text, rank integer NOT NULL,
      score double precision, snippet text, sources jsonb, details jsonb, source_deleted_at timestamptz,
      created_at timestamptz NOT NULL DEFAULT now());
    CREATE INDEX retrieval_evidence_run_idx ON retrieval_evidence (retrieval_run_id, rank);
    CREATE TABLE chat_status (
      id integer PRIMARY KEY CHECK (id = 1), updating boolean NOT NULL DEFAULT false, reason text,
      retry_after_seconds integer NOT NULL DEFAULT 10, expires_at timestamptz,
      changed_at timestamptz NOT NULL DEFAULT now());
    INSERT INTO chat_status (id) VALUES (1);
    """,
]


async def apply_steps(engine: AsyncEngine, schema: str, steps: list[str]) -> int:
    """Run the steps this database has not had yet. Returns how many ran."""
    async with engine.begin() as con:
        await con.execute(text("SELECT pg_advisory_xact_lock(hashtext('yegi-schema-steps'))"))
        await con.execute(text(f"CREATE SCHEMA IF NOT EXISTS {schema}"))
        await con.execute(text(f"SET LOCAL search_path TO {schema}"))
        await con.execute(text("CREATE TABLE IF NOT EXISTS schema_steps (step integer PRIMARY KEY, "
                               "applied_at timestamptz NOT NULL DEFAULT now())"))
        done = (await con.execute(text("SELECT coalesce(max(step), 0) FROM schema_steps"))).scalar_one()
        for n, statements in enumerate(steps[done:], start=done + 1):
            for sql in filter(str.strip, statements.split(";")):
                await con.execute(text(sql))
            await con.execute(text("INSERT INTO schema_steps (step) VALUES (:n)"), {"n": n})
    return max(0, len(steps) - done)


async def create_database(dsn: str) -> bool:
    """Create the database a DSN names, if the server allows it. Returns False
    when it was already there."""
    url = make_url(dsn)
    admin = create_async_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        async with admin.connect() as con:
            if (await con.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": url.database})).first():
                return False
            await con.execute(text(f"CREATE DATABASE {quoted(url.database or '')}"))
            return True
    finally:
        await admin.dispose()


def quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'
