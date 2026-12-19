"""graph_relationships -- the same relationship is stored once

Two rows are the same relationship when source node, predicate, target node,
relationship type, relationship source and the evidence chunk, document and
artifact all match; empty evidence fields compare as equal. relationship_type
is part of it because a table may link to one class as a column, a filter and a
metric.

The index holds a 16-byte hash of those ten values instead of the values: about
a tenth of the size, and it works on every supported Postgres version.

Nothing is deleted. If duplicates exist the migration stops and shows them.

Revision ID: 0017_relationship_unique
Revises: 0016_chunk_keywords
Create Date: 2026-12-19
"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op
from sqlalchemy import text

revision: str = "0017_relationship_unique"
down_revision: str | Sequence[str] | None = "0016_chunk_keywords"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SCHEMA = "graphrag"
KEY = ("source_node_type", "source_node_id", "predicate_iri", "target_node_type", "target_node_id",
       "relationship_type", "relationship_source", "source_chunk_id", "source_document_id", "source_artifact_id")
# An empty value and a missing one must differ from each other, hence the marker.
HASH = "md5(" + " || ".join(f"coalesce('=' || {c}::text, '') || chr(31)" for c in KEY) + ")::uuid"


def upgrade() -> None:
    cols = ", ".join(KEY)
    rows = op.get_bind().execute(text(
        f"SELECT count(*) AS copies, {cols} FROM {SCHEMA}.graph_relationships "
        f"GROUP BY {cols} HAVING count(*) > 1 ORDER BY 1 DESC LIMIT 5")).mappings().all()
    if rows:
        shown = "\n".join("  " + ", ".join(f"{k}={v}" for k, v in r.items() if v is not None) for r in rows)
        raise RuntimeError(
            "graph_relationships holds duplicate rows, so the unique index was not created. Nothing was changed. "
            f"Remove the extra copies, then run db-migrate again. First ones:\n{shown}")
    op.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS rel_unique_idx ON {SCHEMA}.graph_relationships (({HASH}))")


def downgrade() -> None:
    op.execute(f"DROP INDEX IF EXISTS {SCHEMA}.rel_unique_idx")
