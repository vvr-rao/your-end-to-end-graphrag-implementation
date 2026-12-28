"""Tables outside the graph database: conversations and ingestion control.

Alembic manages the graph. These two are small and belong to one installation,
so their tables are numbered lists of SQL statements: each is run once, in order,
and recorded in `schema_steps`. Add to the end of a list; never edit a step that
was released.
"""
from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine

from backend.app.db.engine import make_admin_engine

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
    # Profile and CHAT settings the UI changes (services/ui_settings.py): only the
    # values that differ from the defaults.
    """
    CREATE TABLE IF NOT EXISTS chat_settings (
      key text PRIMARY KEY, value jsonb NOT NULL, changed_at timestamptz NOT NULL DEFAULT now());
    """,
]

CONTROL_SCHEMA = "control"
CONTROL: list[str] = [
    """
    CREATE TABLE runs (
      id text PRIMARY KEY, status text NOT NULL, mode text NOT NULL, graph_database text NOT NULL,
      plan jsonb NOT NULL, config jsonb NOT NULL, folder text NOT NULL, state jsonb NOT NULL DEFAULT '{}',
      problem jsonb, request text, lease_owner text, lease_until timestamptz,
      created_at timestamptz NOT NULL DEFAULT now(), finished_at timestamptz);
    CREATE UNIQUE INDEX one_unfinished_run ON runs (graph_database)
      WHERE status NOT IN ('completed', 'completed with warnings', 'cancelled');
    CREATE TABLE stages (
      run_id text NOT NULL REFERENCES runs(id) ON DELETE CASCADE, name text NOT NULL, position integer NOT NULL,
      status text NOT NULL DEFAULT 'pending', attempts integer NOT NULL DEFAULT 0, exit_code integer,
      result jsonb, problem jsonb, log text, started_at timestamptz, finished_at timestamptz,
      PRIMARY KEY (run_id, name));
    CREATE TABLE items (
      run_id text NOT NULL REFERENCES runs(id) ON DELETE CASCADE, path text NOT NULL, kind text NOT NULL,
      sha256 text, size bigint NOT NULL, modified_ns bigint NOT NULL, tokens_low bigint, tokens_high bigint,
      status text NOT NULL, reason text, PRIMARY KEY (run_id, path));
    CREATE TABLE approvals (
      run_id text NOT NULL REFERENCES runs(id) ON DELETE CASCADE, kind text NOT NULL, subject text NOT NULL,
      decision text NOT NULL, decided_by text NOT NULL, details jsonb, decided_at timestamptz NOT NULL DEFAULT now(),
      PRIMARY KEY (run_id, kind, subject));
    CREATE TABLE spending (
      run_id text NOT NULL REFERENCES runs(id) ON DELETE CASCADE, stage text NOT NULL, provider text NOT NULL,
      model text NOT NULL, calls integer NOT NULL, input_tokens bigint NOT NULL, output_tokens bigint NOT NULL,
      usd double precision NOT NULL, PRIMARY KEY (run_id, stage, provider, model));
    CREATE TABLE events (
      id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, run_id text NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
      stage text, kind text NOT NULL, message text NOT NULL, details jsonb, at timestamptz NOT NULL DEFAULT now());
    CREATE INDEX events_run_idx ON events (run_id, id);
    """,
    # Spending limits (services/budget.py). `held`: reserved or uncertain. `stages`:
    # spent and held of each stage. `calls`: 1, more in rows from before this step.
    # `usd` and `reserved_usd` are NULL when the price is not known. Before this step
    # that was written as 0, as was the use of a rented GPU.
    """
    CREATE TABLE budgets (
      run_id text PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE, cap double precision,
      stage_caps jsonb NOT NULL DEFAULT '{}', spent double precision NOT NULL DEFAULT 0,
      held double precision NOT NULL DEFAULT 0, stages jsonb NOT NULL DEFAULT '{}');
    CREATE TABLE charges (
      id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, run_id text NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
      stage text NOT NULL, task text NOT NULL, provider text NOT NULL, model text NOT NULL,
      state text NOT NULL DEFAULT 'reserved' CHECK (state IN ('reserved', 'settled', 'released', 'uncertain')),
      reserved_usd double precision, usd double precision, input_tokens bigint, output_tokens bigint,
      calls integer NOT NULL DEFAULT 1, holder text NOT NULL, reserved_at timestamptz NOT NULL DEFAULT now(),
      closed_at timestamptz);
    CREATE INDEX charges_run_idx ON charges (run_id, stage);
    CREATE INDEX charges_open_idx ON charges (run_id, state) WHERE state IN ('reserved', 'uncertain');
    INSERT INTO charges (run_id, stage, task, provider, model, state, reserved_usd, usd, input_tokens, output_tokens,
      calls, holder, closed_at)
      SELECT run_id, stage, '', provider, model, 'settled', known, known, input_tokens, output_tokens, calls, '', now()
      FROM (SELECT s.*, CASE WHEN s.usd > 0 OR s.input_tokens + s.output_tokens = 0
                          OR s.model ~* '^modal/|/qwen27b|-[abh][0-9]00-[0-9]{8}$' THEN s.usd END AS known
            FROM spending s) c;
    INSERT INTO budgets (run_id, cap, spent, stages)
      SELECT r.id, (r.plan->>'max_cost_usd')::float8, coalesce(sum(s.usd), 0),
        coalesce(jsonb_object_agg(s.stage, s.usd) FILTER (WHERE s.stage IS NOT NULL), '{}')
      FROM runs r LEFT JOIN (SELECT run_id, stage, sum(usd) AS usd FROM spending GROUP BY run_id, stage) s
        ON s.run_id = r.id GROUP BY r.id;
    DROP TABLE spending;
    """,
    # GPU rentals. A row is written, and committed, before the provider is asked to
    # create anything: its tag finds what was created even if the id was never saved.
    # `state`: approved -> intended -> starting -> running -> stopping -> stopped, or
    # expired (an approval never used) or failed (nothing was created).
    """
    CREATE TABLE installation (id text PRIMARY KEY CHECK (id <> ''), created_at timestamptz NOT NULL DEFAULT now());
    CREATE TABLE rentals (
      id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, run_id text NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
      tag text UNIQUE, provider text NOT NULL, offer jsonb NOT NULL, terms jsonb NOT NULL,
      state text NOT NULL CHECK (state IN ('approved', 'expired', 'intended', 'starting', 'running', 'stopping',
                                           'stopped', 'failed')),
      approved_by text NOT NULL, approved_at timestamptz NOT NULL DEFAULT now(), deadline timestamptz,
      provider_id text, created_at timestamptz, ready_at timestamptz, stop_asked_at timestamptz,
      stopped_at timestamptz, usd double precision, note text, updated_at timestamptz NOT NULL DEFAULT now());
    CREATE INDEX rentals_open_idx ON rentals (run_id) WHERE state NOT IN ('stopped', 'failed', 'expired');
    """,
    # Ingestion settings the UI changes (services/ui_settings.py), as differences from
    # config.yaml. A run copies the result into its folder when it starts.
    """
    CREATE TABLE settings (key text PRIMARY KEY, value jsonb NOT NULL, changed_at timestamptz NOT NULL DEFAULT now());
    """,
    # Input tokens the provider served from its cache (part of input_tokens), per request.
    """
    ALTER TABLE charges ADD COLUMN cached_tokens bigint;
    """,
    # The last check of each provider's key (services/key_check.py). `fingerprint`
    # is the SHA-256 of the key, never the key: a Resume can tell the container
    # still has a key that was refused.
    """
    CREATE TABLE key_checks (
      provider text PRIMARY KEY, status text NOT NULL, message text NOT NULL, models jsonb NOT NULL DEFAULT '[]',
      not_offered jsonb NOT NULL DEFAULT '[]', fingerprint text NOT NULL DEFAULT '',
      checked_at timestamptz NOT NULL DEFAULT now());
    """,
    # Each publish to a server, roll back and restore of a server backup
    # (ingestion/server_publish.py). Never the server's address.
    """
    CREATE TABLE publishes (
      id bigserial PRIMARY KEY, run_id text, action text NOT NULL, status text NOT NULL,
      dry_run boolean NOT NULL DEFAULT false, report text, backup text, seconds jsonb NOT NULL DEFAULT '{}',
      started_at timestamptz NOT NULL DEFAULT now(), finished_at timestamptz);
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
    admin = make_admin_engine(dsn)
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
