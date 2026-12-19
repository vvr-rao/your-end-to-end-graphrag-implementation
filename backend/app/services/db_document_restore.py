"""Bring a deleted document back from what is already stored.

A soft delete only changes statuses, so restoring costs nothing: no model
calls, no new embeddings. Every function runs in the caller's transaction.
"""
from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import text


async def superseded_by_active(session: Any, doc_ids: list[uuid.UUID]) -> set[uuid.UUID]:
    """Which of these documents were replaced, directly or through later
    versions, by one that is still active."""
    if not doc_ids:
        return set()
    rows = await session.execute(text("""
        WITH RECURSIVE later(origin, id, status) AS (
          SELECT d.supersedes_document_id, d.id, d.status FROM graphrag.documents d
          WHERE d.supersedes_document_id = ANY(:ids)
          UNION
          SELECT l.origin, d.id, d.status FROM later l JOIN graphrag.documents d ON d.supersedes_document_id = l.id)
        SELECT DISTINCT origin FROM later WHERE status = 'ACTIVE'"""), {"ids": doc_ids})
    return {r[0] for r in rows.all()}


async def restore_documents(session: Any, doc_ids: list[uuid.UUID]) -> dict[str, int]:
    """Documents, chunks and PDF tables become active again. An artifact
    does only if every chunk it was derived from is active."""
    ids = {"ids": doc_ids}
    await session.execute(text(
        "UPDATE graphrag.documents SET status = 'ACTIVE', is_deleted = false, deleted_at = NULL, updated_at = now() "
        "WHERE id = ANY(:ids)"), ids)
    chunks = await session.execute(text(
        "UPDATE graphrag.chunks SET status = 'ACTIVE', is_deleted = false, deleted_at = NULL "
        "WHERE document_id = ANY(:ids)"), ids)
    tables = await session.execute(text("""
        UPDATE graphrag.intelligence_artifacts a SET status = 'ACTIVE'
        WHERE a.artifact_type = 'StructuredTable' AND a.status IN ('STALE', 'DELETED') AND EXISTS (
          SELECT 1 FROM graphrag.graph_relationships r
          WHERE r.source_node_type = 'intelligence_artifact' AND r.source_node_id = a.id
            AND r.target_node_type = 'document' AND r.target_node_id = ANY(:ids)
            AND r.relationship_type = 'derivedFromDocument')"""), ids)
    artifacts = await session.execute(text("""
        UPDATE graphrag.intelligence_artifacts a SET status = 'ACTIVE'
        WHERE a.status IN ('STALE', 'DELETED')
          AND a.id IN (SELECT s.artifact_id FROM graphrag.artifact_sources s
                       JOIN graphrag.chunks c ON c.id = s.chunk_id WHERE c.document_id = ANY(:ids))
          AND NOT EXISTS (SELECT 1 FROM graphrag.artifact_sources s
                          JOIN graphrag.chunks c ON c.id = s.chunk_id
                          WHERE s.artifact_id = a.id AND c.status <> 'ACTIVE')"""), ids)
    return {"chunks": chunks.rowcount, "tables": tables.rowcount, "artifacts": artifacts.rowcount}
