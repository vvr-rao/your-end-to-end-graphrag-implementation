"""saved answers keep their whole sources; hard deletes are finished later

retrieval_evidence keeps, beside the text: the documents it came from (address,
title, page), the query and rows of a table answer, and when a source document
was deleted for good.

deleted_documents lists hard-deleted documents until saved conversations, which
may live in another database, no longer hold their text.

Revision ID: 0018_saved_sources
Revises: 0017_relationship_unique
Create Date: 2026-12-19
"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0018_saved_sources"
down_revision: str | Sequence[str] | None = "0017_relationship_unique"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE graphrag.retrieval_evidence ADD COLUMN IF NOT EXISTS sources jsonb, "
               "ADD COLUMN IF NOT EXISTS details jsonb, ADD COLUMN IF NOT EXISTS source_deleted_at timestamptz")
    op.execute("""
        CREATE TABLE IF NOT EXISTS graphrag.deleted_documents (
          id uuid PRIMARY KEY DEFAULT gen_random_uuid(), document_identifier text NOT NULL, title text,
          evidence_ids uuid[] NOT NULL, evidence_iris text[] NOT NULL,
          deleted_at timestamptz NOT NULL DEFAULT now(), conversations_cleaned_at timestamptz)""")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS graphrag.deleted_documents")
    op.execute("ALTER TABLE graphrag.retrieval_evidence DROP COLUMN IF EXISTS sources, "
               "DROP COLUMN IF EXISTS details, DROP COLUMN IF EXISTS source_deleted_at")
