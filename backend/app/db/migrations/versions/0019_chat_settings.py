"""profile and CHAT settings changed in the UI

The same table as in a separate conversations database (local_schema.py), for an
installation whose conversations are in the graph database.

Revision ID: 0019_chat_settings
Revises: 0018_saved_sources
Create Date: 2026-12-24
"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0019_chat_settings"
down_revision: str | Sequence[str] | None = "0018_saved_sources"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE TABLE IF NOT EXISTS graphrag.chat_settings (key text PRIMARY KEY, value jsonb NOT NULL, "
               "changed_at timestamptz NOT NULL DEFAULT now())")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS graphrag.chat_settings")
