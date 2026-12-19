"""CHAT must work without the modules that build a graph."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

SERVICES = Path(__file__).resolve().parents[2] / "app" / "services"
CHAT = """retrieval retrieval_ranking retrieval_sql keyword_search fulltext_bridge concept_areas question_places
    bracket_links db_conversation embeddings llm_router text_utils time_identifiers structured.retrieval_step
    structured.table_facts structured.additivity structured.column_stats structured.filter_effect
    structured.form_query structured.listing_stats structured.metadata structured.preview structured.query_builder
    structured.reshape structured.sql_exec structured.sql_guard structured.sql_reader structured.units
    structured.value_domains""".split()
BUILD = set("""db_artifact_gen db_artifact_rollup db_document_ingest db_entity_extract db_geo_enrich db_ontology_import
    db_relationship_embed db_temporal_enrich evaluated_summarizer pipeline pipeline_llm corpus_selection table_extract
    structured.analysis structured.cache structured.concepts structured.db_load structured.graph_links
    structured.profiler structured.profiling structured.refine structured.verify structured.wide_profile""".split())


@pytest.mark.parametrize("module", CHAT)
def test_chat_module_imports_no_build_module(module: str) -> None:
    tree = ast.parse((SERVICES / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):  # also imports inside functions
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("backend.app.services"):
            base = node.module.removeprefix("backend.app.services").lstrip(".")
            found |= {base, *(f"{base}.{a.name}".lstrip(".") for a in node.names)} & BUILD
    assert not found
