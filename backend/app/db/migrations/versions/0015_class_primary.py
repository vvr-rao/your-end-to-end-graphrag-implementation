"""ontology_classes.primary_class_id -- primary member of an equivalence group

The source-class relation pass (prune-expand / expand-only / build) links
duplicate classes from different source ontologies with owl:equivalentClass
and marks one member PRIMARY (veerla-ramrao.ai > core ontology > domain).
Entity extraction types entities only under primaries and retrieval maps any
matched member to its primary. NULL = the class is its own primary (every
class not in an equivalence group). Additive; existing rows stay NULL.

Revision ID: 0015_class_primary
Revises: 0014_table_metadata
Create Date: 2026-12-01
"""
from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0015_class_primary"
down_revision: str | Sequence[str] | None = "0014_table_metadata"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

SCHEMA = "graphrag"


def upgrade() -> None:
    op.execute(
        f"ALTER TABLE {SCHEMA}.ontology_classes ADD COLUMN IF NOT EXISTS primary_class_id uuid "
        f"REFERENCES {SCHEMA}.ontology_classes(id) ON DELETE SET NULL"
    )
    op.execute(
        f"CREATE INDEX IF NOT EXISTS ix_ontology_classes_primary_class_id "
        f"ON {SCHEMA}.ontology_classes (primary_class_id) WHERE primary_class_id IS NOT NULL"
    )


def downgrade() -> None:
    op.execute(f"DROP INDEX IF EXISTS {SCHEMA}.ix_ontology_classes_primary_class_id")
    op.execute(f"ALTER TABLE {SCHEMA}.ontology_classes DROP COLUMN IF EXISTS primary_class_id")
