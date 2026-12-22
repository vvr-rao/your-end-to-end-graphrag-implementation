"""Builds the small test graph with the hand-written replies, the same steps as
backend/tests/baseline/test_small_graph_build_and_question. CI runs it inside
the INGESTION container (the tests folder is mounted there), against the fake
OpenAI server on the host, so the image's own code builds the graph.

    python -m backend.tests.containers.build_graph --documents DIR --output DIR

Prints the graph's counts as JSON. Needs DATABASE_URL, OPENAI_BASE_URL,
OPENAI_API_KEY and MODELS_CONFIG_PATH (models_for_fake) in the environment.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from backend.tests.baseline.support import DATA


async def build(documents: Path, output: Path) -> dict[str, int]:
    from backend.app.db.session import session_scope
    from backend.app.services import pipeline_llm
    from backend.app.services.db_document_ingest import ingest_documents_folder
    from backend.app.services.db_entity_extract import extract_entities_streamed
    from backend.app.services.db_ontology_import import import_ontology_folder
    from backend.app.services.db_temporal_enrich import enrich_temporal
    from backend.app.services.pipeline import run_merge
    from backend.tests.baseline.support import graph_summary

    merged = run_merge(input_ontologies=[DATA / "trials_ontology.zip"], output_root=output)
    built = await pipeline_llm.expand_only_full_async(
        input_folder=merged, documents_dir=documents, output_root=output, max_hops=1, max_cost_usd=1.0,
        dry_run=False, compact_descriptions=False)
    await import_ontology_folder(built)
    await ingest_documents_folder(documents, mine_aliases=False)
    await extract_entities_streamed(batch_size=2, max_cost_usd=1.0, relationship_gap_pass=False)
    await enrich_temporal()
    async with session_scope() as s:
        return await graph_summary(s)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--documents", type=Path, default=DATA / "texts")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(asyncio.run(build(a.documents, a.output)), default=str))


if __name__ == "__main__":
    main()
