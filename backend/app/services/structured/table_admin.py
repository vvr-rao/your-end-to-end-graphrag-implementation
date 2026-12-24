"""Data tables in the graph: list them, show one's metadata, say what deleting
it changes, and delete it with its metadata.

A data table is the Postgres table `graphrag."<name>"` loaded from a CSV, JSON
or Parquet file, plus its `TableMetadata` node (description, columns, stored
queries) and the node's links to classes, entities, dates and places. Deleting
removes all of that. The file is never touched, and the profiling cache keeps
its entry, so loading the same file again makes no model calls for profiling.
Entities are never removed with a table: structured data does not create them.
Saved answers that cite the table keep the answer; the source is shown as
deleted (as for a deleted document)."""

from __future__ import annotations

import os
from typing import Any

from sqlalchemy import text

from backend.app.db.graph_version import bump_version
from backend.app.db.session import session_scope
from backend.app.services.structured.db_load import table_exists
from backend.app.services.structured.md_io import to_markdown
from backend.app.services.structured.metadata import selectable_items
from backend.app.services.structured.table_facts import SCHEMA, q, registered_tables


async def list_tables() -> list[dict[str, Any]]:
    async with session_scope() as session:
        found = await registered_tables(session)
        created = dict((await session.execute(text(
            "SELECT extra_metadata->>'table_name', created_at FROM graphrag.intelligence_artifacts "
            "WHERE artifact_type = 'TableMetadata' AND status = 'ACTIVE'"))).all())
        out = []
        for name, t in sorted(found.items()):
            meta = t["meta"]
            exists, _ = await table_exists(session, name)
            out.append({
                "name": name, "source": t["rel_path"], "rows": meta.get("row_count"),
                "columns": len(meta.get("columns") or []), "queries": len(selectable_items(meta)[0]),
                "description": (meta.get("description") or "").strip()[:500], "loaded": exists,
                "created_at": created.get(name)})
    return out


async def _node(session: Any, name: str) -> dict[str, Any]:
    found = (await registered_tables(session)).get(name)
    if found is None:
        raise ValueError(f"There is no data table {name}.")
    return found


async def table_markdown(name: str) -> str:
    async with session_scope() as session:
        return to_markdown((await _node(session, name))["meta"])


_LINKS = """
SELECT relationship_type, count(*) FROM graphrag.graph_relationships
 WHERE (source_node_type = 'intelligence_artifact' AND source_node_id = ANY(:ids))
    OR (target_node_type = 'intelligence_artifact' AND target_node_id = ANY(:ids))
 GROUP BY 1 ORDER BY 1
"""


async def _nodes_named(session: Any, name: str) -> list[Any]:
    """Every metadata node of the table, also those a reload made STALE."""
    return [i for (i,) in (await session.execute(text(
        "SELECT id FROM graphrag.intelligence_artifacts WHERE artifact_type = 'TableMetadata' "
        "AND extra_metadata->>'table_name' = :n"), {"n": name})).all()]


async def deletion_impact(name: str) -> dict[str, Any]:
    """What deleting the table changes. Reads only."""
    async with session_scope() as session:
        node = await _node(session, name)
        ids = await _nodes_named(session, name)
        links = dict((await session.execute(text(_LINKS), {"ids": ids})).all())
        saved = (await session.execute(text(
            "SELECT count(*) FROM graphrag.retrieval_evidence WHERE evidence_uuid = ANY(:ids)"), {"ids": ids})).scalar_one()
    meta = node["meta"]
    n_links = sum(links.values())
    return {
        "name": name, "source": node["rel_path"], "rows": meta.get("row_count"),
        "queries": len(selectable_items(meta)[0]), "links": links, "saved_answers": saved,
        "effects": [
            f"The table and its {meta.get('row_count', '?')} rows are removed from the graph database.",
            f"Its metadata and {len(selectable_items(meta)[0])} stored queries are removed; answers no longer use it.",
            f"{n_links} links to classes, entities, dates and places are removed; the entities themselves stay "
            "(tables never create them).",
            f"{saved} saved answers that cite it keep the answer; the source is shown as deleted.",
            "The file itself is not touched. Loading it again reuses the profile already made (no profiling cost).",
        ]}


async def delete_table(name: str) -> dict[str, Any]:
    from backend.app.services.saved_sources import finish_deletions

    async with session_scope() as session:
        node = await _node(session, name)
        ids = await _nodes_named(session, name)
        exists, _ = await table_exists(session, name)
        if exists:
            await session.execute(text(f"DROP TABLE {SCHEMA}.{q(name)}"))
        links = (await session.execute(text("""
            DELETE FROM graphrag.graph_relationships
             WHERE (source_node_type = 'intelligence_artifact' AND source_node_id = ANY(:ids))
                OR (target_node_type = 'intelligence_artifact' AND target_node_id = ANY(:ids))
                OR source_artifact_id = ANY(:ids)"""), {"ids": ids})).rowcount
        # Saved answers that cite it: recorded like a deleted document's sources.
        await session.execute(text("""
            INSERT INTO graphrag.deleted_documents (document_identifier, title, evidence_ids, evidence_iris)
            SELECT 'table:' || :n, :n, coalesce(array_agg(id), '{}'), coalesce(array_agg(artifact_identifier), '{}')
              FROM graphrag.intelligence_artifacts WHERE id = ANY(:ids)"""), {"n": name, "ids": ids})
        await session.execute(text("DELETE FROM graphrag.intelligence_artifacts WHERE id = ANY(:ids)"), {"ids": ids})
        version = await bump_version(session)
    emptied = 0 if os.environ.get("YEGI_WORKING_COPY") else await finish_deletions()
    return {"name": name, "source": node["rel_path"], "dropped": exists, "links": links,
            "saved_sources_emptied": emptied, "graph_version": version}
