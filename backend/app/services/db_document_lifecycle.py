"""Milestone B lifecycle: delete + update + list helpers.

Soft delete (default): mark document + its chunks as DELETED. Hard delete: row
removal cascades via ON DELETE CASCADE on chunks; FK on graph_relationships sets
the source_document_id / source_chunk_id columns to NULL. BOTH paths first sweep
fully-dependent artifacts (all sources in this doc) to STALE, so retrieval
excludes them either way (hard delete would otherwise leave them ACTIVE with
their evidence gone).

Update: store (or restore) the new content and mark the old version DELETED in
ONE transaction. Until it commits, the old version stays active.

List: read-only browse with chunk counts.
"""
from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import delete as sql_delete
from sqlalchemy import func, select, text
from sqlalchemy import update as sql_update

from backend.app.db.graph_version import bump_version
from backend.app.db.models.artifacts import ArtifactSource, IntelligenceArtifact
from backend.app.db.models.documents import Chunk, Document
from backend.app.db.models.graph import GraphRelationship
from backend.app.db.session import session_scope
from backend.app.services.db_document_ingest import (
    _document_iri,
    _refresh_aliases,
    ingest_documents,
)
from backend.app.services.db_document_restore import restore_documents, superseded_by_active
from backend.app.services.document_io import load_document
from backend.app.services.predicates import VIAO_DERIVED_FROM_DOCUMENT
from backend.app.services.saved_sources import finish_deletions, note_hard_delete


async def _retire(session: Any, doc_id: Any, *, hard: bool) -> dict[str, int]:
    """Take one document out of use, in the caller's transaction."""
    # Find artifacts that source from this doc's chunks.
    chunk_ids_subq = select(Chunk.id).where(Chunk.document_id == doc_id)
    affected_artifacts = await session.execute(
        select(ArtifactSource.artifact_id).where(
            ArtifactSource.chunk_id.in_(chunk_ids_subq)
        ).distinct()
    )
    artifact_ids = [aid for (aid,) in affected_artifacts.all()]

    # Of those, which have ALL sources in this doc? Those become STALE.
    # (Mixed-source artifacts stay ACTIVE.)
    stale_ids: list[Any] = []
    for aid in artifact_ids:
        total_sources = await session.execute(
            select(func.count()).select_from(ArtifactSource).where(
                ArtifactSource.artifact_id == aid
            )
        )
        from_this_doc = await session.execute(
            select(func.count()).select_from(ArtifactSource).where(
                ArtifactSource.artifact_id == aid,
                ArtifactSource.chunk_id.in_(chunk_ids_subq),
            )
        )
        if total_sources.scalar_one() == from_this_doc.scalar_one():
            stale_ids.append(aid)

    # StructuredTables hang off the DOCUMENT (derivedFromDocument edge), not
    # off chunks, so the ArtifactSource sweep above never sees them. Left
    # alone they stayed ACTIVE after a delete, and a hard delete + re-register
    # of the same PDF then collided on their artifact_identifier (2026-10-24).
    table_ids = [aid for (aid,) in (await session.execute(
        select(GraphRelationship.source_node_id).where(
            GraphRelationship.source_node_type == "intelligence_artifact",
            GraphRelationship.target_node_type == "document",
            GraphRelationship.target_node_id == doc_id,
            GraphRelationship.predicate_iri == VIAO_DERIVED_FROM_DOCUMENT,
            GraphRelationship.source_node_id.in_(
                select(IntelligenceArtifact.id).where(
                    IntelligenceArtifact.artifact_type == "StructuredTable")),
        ).distinct()
    )).all()]

    chunk_count_result = await session.execute(
        select(func.count()).select_from(Chunk).where(
            Chunk.document_id == doc_id
        )
    )
    chunk_count = chunk_count_result.scalar_one()

    # Fully-dependent artifacts (ALL sources in this doc) go STALE on BOTH the
    # soft AND hard paths. On a hard delete the doc row is removed and the
    # ArtifactSource rows cascade away, but the artifact row itself does NOT --
    # so without this it would be left ACTIVE with its evidence gone. Mark it
    # STALE before removing the doc so retrieval excludes it either way.
    if stale_ids:
        await session.execute(
            sql_update(IntelligenceArtifact).where(
                # A RETIRED artifact stays retired, also after a restore.
                IntelligenceArtifact.id.in_(stale_ids), IntelligenceArtifact.status == "ACTIVE"
            ).values(status="STALE")
        )

    if hard:
        await note_hard_delete(session, doc_id, [*stale_ids, *table_ids])
        if table_ids:
            await session.execute(sql_delete(GraphRelationship).where(
                (GraphRelationship.source_node_id.in_(table_ids))
                | (GraphRelationship.target_node_id.in_(table_ids))))
            await session.execute(sql_delete(IntelligenceArtifact).where(
                IntelligenceArtifact.id.in_(table_ids)))
        await _drop_links_of_removed_rows(session, doc_id)
        await _drop_colliding_relationships(session, doc_id)
        # A later version keeps existing; it just no longer names this one.
        await session.execute(sql_update(Document).where(
            Document.supersedes_document_id == doc_id).values(supersedes_document_id=None))
        await session.execute(sql_delete(Document).where(Document.id == doc_id))
    else:
        now = datetime.now(timezone.utc)
        await session.execute(
            sql_update(Document).where(Document.id == doc_id).values(
                status="DELETED", is_deleted=True, deleted_at=now
            )
        )
        await session.execute(
            sql_update(Chunk).where(Chunk.document_id == doc_id).values(
                status="DELETED", is_deleted=True, deleted_at=now
            )
        )
        if table_ids:
            await session.execute(
                sql_update(IntelligenceArtifact).where(
                    IntelligenceArtifact.id.in_(table_ids)
                ).values(status="STALE")
            )
    return {"chunks": chunk_count, "stale_artifacts": len(stale_ids), "tables": len(table_ids)}


async def delete_document(iri: str, *, hard: bool = False) -> dict[str, Any]:
    """Soft-delete by default (status=DELETED on doc + its chunks +
    sweep dependent artifacts). Hard delete removes the row; FK
    cascade clears chunks; graph_relationships rows whose source_*
    columns referenced this doc go to NULL.

    Returns a summary dict for the CLI.
    """
    async with session_scope() as session:
        result = await session.execute(
            select(Document.id, Document.title, Document.status).where(
                Document.document_identifier == iri
            )
        )
        row = result.first()
        if row is None:
            raise ValueError(f"document not found: {iri}")
        doc_id, title, _status = row
        counts = await _retire(session, doc_id, hard=hard)
        new_version = await bump_version(session)

    mode = "HARD" if hard else "SOFT"
    print(
        f"[delete-document] {mode} delete: {title} ({iri})\n"
        f"  chunks affected:    {counts['chunks']}\n"
        f"  artifacts -> STALE: {counts['stale_artifacts']}\n"
        f"  tables {'deleted' if hard else '-> STALE'}: {counts['tables']}\n"
        f"  graph_version ->    {new_version}"
    )

    # `cli ingest` deletes in a working copy; saved answers change when it goes live.
    if hard and not os.environ.get("YEGI_WORKING_COPY"):
        print(f"  saved sources emptied: {await finish_deletions()} (the answers stay and show a deleted source)")

    # Same invariant as ingest: the corpus changed, so re-derive synonyms.
    # A soft delete flags the chunks DELETED and mining reads only ACTIVE
    # ones, so either mode can strand a pair whose supporting text is gone.
    # Milder than the ingest case -- a probe for a term with no remaining
    # evidence now falls under `qa.probe_dist_floor` and casts no votes --
    # but the refresh is free, so keep the rule simple.
    aliases_ok = not counts["chunks"] or await _refresh_aliases("delete-document")

    return {
        "mode": mode,
        "title": title,
        **counts,
        "new_graph_version": new_version,
        "alias_refresh_failed": not aliases_ok,
    }


async def _drop_links_of_removed_rows(session: Any, doc_id: Any) -> None:
    """A hard delete removes the document and its chunks. Links that start or
    end AT one of them (a chunk's `chunkOf` and `assertsAbout`, an artifact's
    `derivedFromChunk`) would point at nothing, so they go with them. Links that
    only cite them as evidence stay; their evidence columns are emptied."""
    await session.execute(text("""
        DELETE FROM graphrag.graph_relationships r
        WHERE (r.source_node_type = 'chunk' AND r.source_node_id IN (SELECT id FROM graphrag.chunks WHERE document_id = :d))
           OR (r.target_node_type = 'chunk' AND r.target_node_id IN (SELECT id FROM graphrag.chunks WHERE document_id = :d))
           OR (r.source_node_type = 'document' AND r.source_node_id = :d)
           OR (r.target_node_type = 'document' AND r.target_node_id = :d)"""), {"d": doc_id})


_IMPACT = """
WITH c AS (SELECT id FROM graphrag.chunks WHERE document_id = :d),
art AS (
  SELECT a.id, bool_and(s.chunk_id IN (SELECT id FROM c)) AS only_here
    FROM graphrag.intelligence_artifacts a JOIN graphrag.artifact_sources s ON s.artifact_id = a.id
   WHERE a.status = 'ACTIVE' AND a.id IN (SELECT artifact_id FROM graphrag.artifact_sources WHERE chunk_id IN (SELECT id FROM c))
   GROUP BY a.id),
named AS (
  SELECT DISTINCT r.target_node_id AS id FROM graphrag.graph_relationships r
   WHERE r.source_node_type = 'chunk' AND r.target_node_type = 'entity' AND r.source_node_id IN (SELECT id FROM c)),
named_elsewhere AS (
  SELECT DISTINCT r.target_node_id AS id FROM graphrag.graph_relationships r
    JOIN graphrag.chunks o ON o.id = r.source_node_id
   WHERE r.source_node_type = 'chunk' AND r.target_node_type = 'entity' AND o.document_id <> :d
     AND o.status = 'ACTIVE' AND r.target_node_id IN (SELECT id FROM named)),
rel AS (
  SELECT r.source_node_id, r.target_node_id, r.predicate_iri FROM graphrag.graph_relationships r
   WHERE r.source_node_type = 'entity' AND r.target_node_type = 'entity'
     AND (r.source_document_id = :d OR r.source_chunk_id IN (SELECT id FROM c))
   GROUP BY 1, 2, 3),
rel_elsewhere AS (
  SELECT DISTINCT x.source_node_id, x.target_node_id, x.predicate_iri FROM rel x
    JOIN graphrag.graph_relationships r USING (source_node_id, target_node_id, predicate_iri)
    JOIN graphrag.documents o ON o.id = r.source_document_id
   WHERE o.id <> :d AND o.status = 'ACTIVE')
SELECT (SELECT count(*) FROM c) AS chunks,
       (SELECT count(*) FROM art WHERE only_here) AS artifacts_only_here,
       (SELECT count(*) FROM art WHERE NOT only_here) AS artifacts_shared,
       (SELECT count(DISTINCT r.source_node_id) FROM graphrag.graph_relationships r
         JOIN graphrag.intelligence_artifacts a ON a.id = r.source_node_id AND a.artifact_type = 'StructuredTable'
        WHERE r.source_node_type = 'intelligence_artifact' AND r.target_node_type = 'document'
          AND r.target_node_id = :d AND r.relationship_type = 'derivedFromDocument') AS tables,
       (SELECT count(*) FROM named) - (SELECT count(*) FROM named_elsewhere) AS entities_only_here,
       (SELECT count(*) FROM named_elsewhere) AS entities_shared,
       (SELECT count(*) FROM rel) - (SELECT count(*) FROM rel_elsewhere) AS relationships_only_here,
       (SELECT count(*) FROM rel_elsewhere) AS relationships_shared
"""


async def deletion_impact(iri: str, *, hard: bool = False) -> dict[str, Any]:
    """What deleting `iri` would change, and what it keeps. Reads only.

    Shared means also supported by another ACTIVE document: an entity another
    document names, an artifact with a source in another document, a
    relationship another document is evidence for. Entities and relationships
    are never deleted with a document; `effects` says what happens to each."""
    async with session_scope() as session:
        row = (await session.execute(select(Document.id, Document.title, Document.status).where(
            Document.document_identifier == iri))).first()
        if row is None:
            raise ValueError(f"document not found: {iri}")
        doc_id, title, status = row
        n = dict((await session.execute(text(_IMPACT), {"d": doc_id})).mappings().one())
    n = {k: int(v or 0) for k, v in n.items()}
    if hard:
        effects = [
            f"Its {n['chunks']} passages are removed; it cannot be restored (adding the file again pays for it again).",
            f"{n['artifacts_only_here']} artifacts based only on it become stale; {n['artifacts_shared']} that "
            "also use other documents stay in use.",
            f"{n['tables']} tables read from it are removed.",
            f"{n['entities_only_here']} entities named only in it stay in the graph, with no document naming them; "
            f"{n['entities_shared']} named in other documents too keep those.",
            f"{n['relationships_only_here']} relationships found only in it stay, without evidence; "
            f"{n['relationships_shared']} also found in other documents keep that evidence.",
            "Saved answers that cite it keep the answer; the source is shown as deleted.",
        ]
    else:
        effects = [
            f"Its {n['chunks']} passages are no longer used in answers.",
            f"{n['artifacts_only_here']} artifacts based only on it become stale; {n['artifacts_shared']} that "
            "also use other documents stay in use.",
            f"{n['tables']} tables read from it become stale.",
            f"{n['entities_only_here']} entities named only in it, and {n['relationships_only_here']} relationships "
            f"found only in it, stay in the graph; {n['entities_shared']} entities and {n['relationships_shared']} "
            "relationships are also supported by other documents.",
            "Restore brings everything back, at no cost.",
        ]
    return {"iri": iri, "title": title, "status": status, "mode": "HARD" if hard else "SOFT", **n,
            "effects": effects}


async def restore_document(iri: str) -> dict[str, Any]:
    """Bring a soft-deleted document back from what is stored: no model calls.
    Refused when a newer version of it is active (restore that one instead) or
    it was deleted for good."""
    async with session_scope() as session:
        row = (await session.execute(select(Document.id, Document.title, Document.status).where(
            Document.document_identifier == iri))).first()
        if row is None:
            raise ValueError(f"document not found: {iri}. A hard-deleted document cannot be restored; add the file "
                             "again.")
        doc_id, title, status = row
        if status == "ACTIVE":
            return {"title": title, "action": "no-op"}
        if await superseded_by_active(session, [doc_id]):
            raise ValueError(f"{title} was replaced by a newer version that is in use; it cannot be restored as well.")
        counts = await restore_documents(session, [doc_id])
        new_version = await bump_version(session)
    aliases_ok = not counts["chunks"] or await _refresh_aliases("restore-document")
    return {"title": title, "action": "restored", **counts, "new_graph_version": new_version,
            "alias_refresh_failed": not aliases_ok}


async def _drop_colliding_relationships(session: Any, doc_id: Any) -> None:
    """Deleting a document empties the evidence columns that named it or its
    chunks. Two relationships that differed only there would become the same
    one, which the database refuses: keep the oldest of each."""
    await session.execute(text("""
        WITH gone AS (SELECT id FROM graphrag.chunks WHERE document_id = :d),
        hit AS (
          SELECT DISTINCT source_node_id, target_node_id FROM graphrag.graph_relationships
          WHERE source_document_id = :d OR source_chunk_id IN (SELECT id FROM gone)),
        ranked AS (
          SELECT r.id, row_number() OVER (
            PARTITION BY r.source_node_type, r.source_node_id, r.predicate_iri, r.target_node_type, r.target_node_id,
              r.relationship_type, r.relationship_source, r.source_artifact_id,
              CASE WHEN r.source_chunk_id IN (SELECT id FROM gone) THEN NULL ELSE r.source_chunk_id END,
              CASE WHEN r.source_document_id = :d THEN NULL ELSE r.source_document_id END
            ORDER BY r.created_at, r.id) AS n
          FROM graphrag.graph_relationships r JOIN hit h USING (source_node_id, target_node_id))
        DELETE FROM graphrag.graph_relationships WHERE id IN (SELECT id FROM ranked WHERE n > 1)"""), {"d": doc_id})


async def update_document(iri: str, new_path: Path) -> dict[str, Any]:
    """Replace the document `iri` with the content of `new_path`. Only that
    file is read. The new version is stored and the old one retired in one
    transaction, so a failure leaves the old version active.

    Content that is already stored -- the deleted document itself, or an older
    version -- is restored without model calls. Same content as the active
    version: no-op."""
    if not new_path.exists():
        raise FileNotFoundError(new_path)

    new_doc = load_document(new_path)
    if not new_doc.text.strip():
        raise ValueError(f"no text could be read from {new_path}; nothing was changed")
    new_hash = hashlib.sha256(new_doc.text.encode("utf-8")).hexdigest()
    new_iri = _document_iri(new_hash)

    async with session_scope() as session:
        row = (await session.execute(
            select(
                Document.id, Document.title, Document.document_hash,
                Document.version, Document.status, Document.extra_metadata,
            ).where(Document.document_identifier == iri)
        )).first()
        if row is None:
            raise ValueError(f"document not found: {iri}")
        old_id, old_title, old_hash, old_version, old_status, old_meta = row
        if await superseded_by_active(session, [old_id]):
            raise ValueError(
                f"{iri} was already replaced by a newer version, which is active. "
                f"Update that one instead (see list-documents).")
        stored = (await session.execute(
            select(Document.id, Document.status).where(Document.document_identifier == new_iri)
        )).first()
        had_fulltext = (await session.execute(select(func.count()).select_from(Chunk).where(
            Chunk.document_id == old_id, Chunk.kind == "fulltext"))).scalar_one() > 0
        had_tables = bool((old_meta or {}).get("tables_pending")) or (await session.execute(
            select(func.count()).select_from(GraphRelationship).where(
                GraphRelationship.source_node_type == "intelligence_artifact",
                GraphRelationship.target_node_id == old_id,
                GraphRelationship.predicate_iri == VIAO_DERIVED_FROM_DOCUMENT))).scalar_one() > 0

    if new_hash == old_hash and old_status == "ACTIVE":
        print(
            f"[update-document] no-op: new file hash matches existing "
            f"(sha={new_hash[:16]}); no write."
        )
        return {
            "action": "no-op",
            "title": old_title,
            "hash": new_hash,
        }

    if new_hash == old_hash:
        async with session_scope() as session:
            restored = await restore_documents(session, [old_id])
            await bump_version(session)
        print(f"[update-document] restored the deleted document {old_title}: {restored}")
        return {"action": "restored", "old_iri": iri, "new_iri": iri, "new_version": old_version,
                "chunks_added": 0, "alias_refresh_failed": not await _refresh_aliases("update-document")}

    async def switch(session: Any, ids: dict[str, Any]) -> None:
        new_id = ids[new_iri]
        if old_status == "ACTIVE":
            await _retire(session, old_id, hard=False)
        # Going back to an older version: it now comes last, so nothing may
        # still name it as the one it replaced (that would be a loop).
        await session.execute(sql_update(Document).where(
            Document.supersedes_document_id == new_id).values(supersedes_document_id=None))
        await session.execute(sql_update(Document).where(Document.id == new_id).values(
            version=old_version + 1, supersedes_document_id=old_id))

    if stored is not None:
        new_id, status = stored
        async with session_scope() as session:
            if status != "ACTIVE":
                await restore_documents(session, [new_id])
            await switch(session, {new_iri: new_id})
            await bump_version(session)
        print(f"[update-document] {new_path.name}: this content was already stored; "
              f"{'restored' if status != 'ACTIVE' else 'kept'} without model calls")
        added, failed = 0, not await _refresh_aliases("update-document")
    else:
        # The same kinds of content the old version had.
        summary = await ingest_documents(
            [new_doc], full_text_chunks=had_fulltext, extract_tables=had_tables, in_transaction=switch)
        added, failed = summary.chunks_inserted, summary.alias_refresh_failed
        if not summary.docs_inserted:
            raise RuntimeError(f"{new_path} could not be stored; the old version is still active")

    return {
        "action": "updated",
        "old_iri": iri,
        "new_iri": new_iri,
        "new_version": old_version + 1,
        "chunks_added": added,
        "alias_refresh_failed": failed,
    }


async def list_documents(
    *, status: str | None = None, limit: int | None = None
) -> list[dict[str, Any]]:
    """Return a list of doc summaries. Optionally filter by status."""
    async with session_scope() as session:
        stmt = (
            select(
                Document.document_identifier,
                Document.title,
                Document.status,
                Document.version,
                Document.created_at,
                func.count(Chunk.id).label("chunk_count"),
            )
            .outerjoin(Chunk, Chunk.document_id == Document.id)
            .group_by(Document.id)
            .order_by(Document.created_at.desc())
        )
        if status is not None:
            stmt = stmt.where(Document.status == status)
        if limit is not None:
            stmt = stmt.limit(limit)

        result = await session.execute(stmt)
        rows = result.all()

    return [
        {
            "iri": iri,
            "title": title,
            "status": status_,
            "version": version,
            "created_at": created_at.isoformat(),
            "chunks": chunk_count,
        }
        for iri, title, status_, version, created_at, chunk_count in rows
    ]
