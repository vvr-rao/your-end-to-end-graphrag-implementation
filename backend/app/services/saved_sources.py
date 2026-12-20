"""Where the text in saved answers came from, and removing it after a hard delete.

A saved answer keeps a copy of its sources, so it stays readable after the graph
is rebuilt. When a document is deleted for good, that copy has to go too. The
conversations may be in another database, so this takes two steps: the delete
records the document in `deleted_documents` in its own transaction, and
`finish_deletions` removes the text afterwards. If the program stops in between,
the next delete, publish or start of the API finishes it.
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import get_settings
from backend.app.db.session import conversation_scope, session_scope

_SOURCES = text("""
    WITH from_document AS (
      SELECT c.id AS node, c.document_id, c.page_number AS page
        FROM graphrag.chunks c WHERE c.id = ANY(:ids)
      UNION
      SELECT s.artifact_id, c.document_id, c.page_number
        FROM graphrag.artifact_sources s JOIN graphrag.chunks c ON c.id = s.chunk_id WHERE s.artifact_id = ANY(:ids)
      UNION
      SELECT r.source_node_id, r.target_node_id, (a.extra_metadata->>'pageNumber')::int
        FROM graphrag.graph_relationships r JOIN graphrag.intelligence_artifacts a ON a.id = r.source_node_id
       WHERE r.source_node_id = ANY(:ids) AND r.target_node_type = 'document')
    SELECT f.node, d.document_identifier, d.title, min(f.page)
      FROM from_document f JOIN graphrag.documents d ON d.id = f.document_id
     GROUP BY 1, 2, 3 ORDER BY 1, 3, 2""")


async def sources_of(session: AsyncSession, node_ids: list[Any]) -> dict[str, list[dict[str, Any]]]:
    """The documents behind each chunk or artifact: {node id: [{iri, title, page}]}."""
    out: dict[str, list[dict[str, Any]]] = {}
    for node, iri, title, page in (await session.execute(_SOURCES, {"ids": node_ids})).all():
        out.setdefault(str(node), []).append({"iri": iri, "title": title, **({"page": page} if page else {})})
    return out


async def note_hard_delete(session: AsyncSession, document_id: Any, artifact_ids: list[Any]) -> None:
    """Record, in the deleting transaction, which saved text has to go: the
    document's chunks and the artifacts that had no other source."""
    await session.execute(text("""
        INSERT INTO graphrag.deleted_documents (document_identifier, title, evidence_ids, evidence_iris)
        SELECT d.document_identifier, d.title,
               coalesce(array_agg(n.id) FILTER (WHERE n.id IS NOT NULL), '{}'),
               coalesce(array_agg(n.iri) FILTER (WHERE n.iri IS NOT NULL), '{}')
          FROM graphrag.documents d LEFT JOIN (
            SELECT id, chunk_identifier AS iri FROM graphrag.chunks WHERE document_id = :d
            UNION ALL
            SELECT id, artifact_identifier FROM graphrag.intelligence_artifacts WHERE id = ANY(:a)) n ON true
         WHERE d.id = :d GROUP BY d.id"""), {"d": document_id, "a": artifact_ids})


# Text is removed when the source itself was deleted, or when every document it
# came from was. An artifact with another, remaining source keeps its text.
_CLEAN = text("""
    UPDATE graphrag.retrieval_evidence e SET snippet = NULL, details = NULL, source_deleted_at = now()
     WHERE e.source_deleted_at IS NULL AND (
       e.evidence_uuid = ANY(:ids) OR e.evidence_iri = ANY(:iris)
       OR (jsonb_array_length(coalesce(e.sources, '[]')) > 0 AND NOT EXISTS (
             SELECT 1 FROM jsonb_array_elements(e.sources) s WHERE s->>'iri' <> ALL(:documents))))""")


async def finish_deletions() -> int:
    """Remove hard-deleted text from saved conversations. Returns how many saved
    sources were emptied. Safe to repeat; does nothing when nothing is pending."""
    async with session_scope() as graph:
        if not (await graph.execute(text("SELECT to_regclass('graphrag.deleted_documents') IS NOT NULL"))).scalar_one():
            return 0  # before migration 0018
        pending = (await graph.execute(text("""
            SELECT p.id, p.evidence_ids, p.evidence_iris FROM graphrag.deleted_documents p
             WHERE p.conversations_cleaned_at IS NULL AND NOT EXISTS (
               SELECT 1 FROM graphrag.documents d WHERE d.document_identifier = p.document_identifier)"""))).all()
        gone = [i for (i,) in (await graph.execute(text("""
            SELECT DISTINCT document_identifier FROM graphrag.deleted_documents
            EXCEPT SELECT document_identifier FROM graphrag.documents"""))).all()]
    if not pending:
        return 0
    args = {"ids": sorted({x for _, ids, _ in pending for x in ids}, key=str),
            "iris": sorted({x for _, _, iris in pending for x in iris}), "documents": gone}
    async with conversation_scope() as saved:
        emptied = (await saved.execute(_CLEAN, args)).rowcount
    async with session_scope() as graph:
        if get_settings().conversations_database_url:  # answers saved before they moved
            await graph.execute(_CLEAN, args)
        await graph.execute(text("UPDATE graphrag.deleted_documents SET conversations_cleaned_at = now() "
                                 "WHERE id = ANY(:p)"), {"p": [p for p, _, _ in pending]})
    return emptied
