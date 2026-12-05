"""chunks.keywords -- word index for the keyword (BM25) retrieval route

A STORED GENERATED column: Postgres fills it for existing rows while the column
is added and for every later insert/update, so no re-ingest and no application
code. Uses only the stored text (no model calls).

Adding the column rewrites the chunks table (and its vector index) once.

Revision ID: 0016_chunk_keywords
Revises: 0015_class_primary
Create Date: 2026-12-02
"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0016_chunk_keywords"
down_revision: str | Sequence[str] | None = "0015_class_primary"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SCHEMA = "graphrag"


def upgrade() -> None:
    op.execute(
        f"ALTER TABLE {SCHEMA}.chunks ADD COLUMN IF NOT EXISTS keywords tsvector "
        f"GENERATED ALWAYS AS (to_tsvector('pg_catalog.english'::regconfig, text)) STORED"
    )
    op.execute(f"CREATE INDEX IF NOT EXISTS chunks_keywords_idx ON {SCHEMA}.chunks USING gin (keywords)")


def downgrade() -> None:
    op.execute(f"DROP INDEX IF EXISTS {SCHEMA}.chunks_keywords_idx")
    op.execute(f"ALTER TABLE {SCHEMA}.chunks DROP COLUMN IF EXISTS keywords")
