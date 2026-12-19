"""One small build from start to finish, with invented model replies: merge,
expand, load, register, extract, dates, question. Records the counts, the
evidence and the citations as they are today.

Needs ONTOLOGY_BUILD_TEST_DSN (a migrated database named ``*_test``); its graph
tables are emptied. CI runs it on Linux."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.tests.baseline.support import DATA, check_snapshot

TRIALS = "https://example.org/yegi-test/trials"
QUESTION = "Which organization sponsors the Lumen-1 trial?"



async def _build_ontology(tmp_path: Path, expand: bool) -> Path:
    from backend.app.services import pipeline_llm
    from backend.app.services.pipeline import run_merge

    merged = run_merge(input_ontologies=[DATA / "trials_ontology.zip"], output_root=tmp_path)
    run = pipeline_llm.expand_only_full_async if expand else pipeline_llm.prune_and_expand_async
    return await run(input_folder=merged, documents_dir=DATA / "texts", output_root=tmp_path, max_hops=1,
                     max_cost_usd=1.0, dry_run=False, compact_descriptions=False)


def _summary(folder: Path) -> dict:
    d = json.loads((folder / "merged.json").read_text(encoding="utf-8"))

    def short(iri: str) -> str:
        return iri.replace(TRIALS + "/", "").rsplit("/", 1)[-1]

    return {k: sorted(short(i) for i in d[k]) for k in (
        "classes_dict", "object_properties_dict", "data_properties_dict", "instances_dict")}


@pytest.mark.parametrize("operation", ["expand-only", "prune-expand"])
async def test_small_ontology_build(scripted, tmp_path: Path, operation: str) -> None:
    out = await _build_ontology(tmp_path, expand=operation == "expand-only")
    assert not scripted.unexpected, scripted.unexpected[0]
    check_snapshot("ontology_" + operation.replace("-", "_"), _summary(out))


async def _counts(session_scope) -> dict:
    from sqlalchemy import text

    out: dict[str, object] = {}
    async with session_scope() as s:
        for t in ("ontology_classes", "ontology_object_properties", "ontology_data_properties", "ontology_instances",
                  "documents", "chunks", "entities", "time_instances", "intelligence_artifacts"):
            out[t] = (await s.execute(text(f"SELECT count(*) FROM graphrag.{t}"))).scalar()
        out["relationships"] = {f"{r[0]}/{r[1]}": r[2] for r in (await s.execute(text(
            "SELECT relationship_source, relationship_type, count(*) FROM graphrag.graph_relationships GROUP BY 1, 2"))).all()}
        out["entity_edges"] = sorted(f"{a} | {p} | {b}" for a, p, b in (await s.execute(text(
            "SELECT a.name, r.predicate_label, b.name FROM graphrag.graph_relationships r "
            "JOIN graphrag.entities a ON a.id = r.source_node_id JOIN graphrag.entities b ON b.id = r.target_node_id "
            "WHERE r.source_node_type = 'entity' AND r.target_node_type = 'entity'"))).all())
        out["entities_by_class"] = sorted(f"{n} ({c})" for n, c in (await s.execute(text(
            "SELECT e.name, c.label FROM graphrag.entities e JOIN graphrag.ontology_classes c ON c.id = e.class_id"))).all())
        out["dates"] = sorted(r[0] for r in (await s.execute(text(
            "SELECT time_identifier FROM graphrag.time_instances"))).all())
    return out


async def test_small_graph_build_and_question(scripted, db, tmp_path: Path) -> None:
    from backend.app.services.db_conversation import add_turn, replay_conversation, start_conversation
    from backend.app.services.db_document_ingest import ingest_documents_folder
    from backend.app.services.db_entity_extract import extract_entities_streamed
    from backend.app.services.db_ontology_import import import_ontology_folder
    from backend.app.services.db_temporal_enrich import enrich_temporal
    from backend.app.services.retrieval import retrieve_and_answer

    await import_ontology_folder(await _build_ontology(tmp_path, expand=True))
    await ingest_documents_folder(DATA / "texts", mine_aliases=False)
    await extract_entities_streamed(batch_size=2, max_cost_usd=1.0, relationship_gap_pass=False)
    await enrich_temporal()
    assert not scripted.unexpected, scripted.unexpected[0]
    check_snapshot("graph", await _counts(db))

    res = await retrieve_and_answer(QUESTION, mode="simple_qa", use_structured_data=False)
    assert not scripted.unexpected, scripted.unexpected[0]
    check_snapshot("question", {
        "answer": res.answer, "invalid_citations": res.invalid_citations,
        "evidence": sorted(f"{e.get('kind')}: {(e.get('text') or '')[:60]}" for e in res.evidence)})

    conv = await start_conversation()
    turn = await add_turn(conversation_iri=conv["iri"], question=QUESTION, mode="simple_qa")
    saved = await replay_conversation(conv["iri"])
    assert turn and saved["turns"][0]["answer"] == res.answer
    # A changed prompt shows up here, so its scripted replies get a second look.
    check_snapshot("system_prompts", scripted.system_prompts)


async def test_table_queries(db) -> None:
    """The CSV files loaded as tables, and stored-query definitions run on them."""
    from backend.app.services.structured.db_load import _create_and_fill, drop_data_tables
    from backend.app.services.structured.discovery import discover_tables
    from backend.app.services.structured.profiling import profile_table
    from backend.app.services.structured.query_builder import build_sql
    from backend.app.services.structured.sql_exec import run_sql

    metas, columns = {}, {}
    async with db() as s:
        await drop_data_tables(s)
        for src in discover_tables(DATA / "tables").tables:
            meta = {**profile_table(src).to_dict(), "source": {"rel_path": src.rel_path}}
            metas[src.table_name] = meta
            columns[src.table_name] = {c["name"]: c["type"] for c in meta["columns"]}
            await _create_and_fill(s, src, meta)
    out = {}
    for name, spec, params in (
        ("total_by_site", {"select": ["site_id", {"agg": "sum", "column": "participants", "as": "total"}],
                           "order_by": [{"column": "total", "dir": "desc"}]}, {}),
        ("one_site", {"select": ["month", "participants"], "where": [{"column": "site_id", "op": "=", "param": "site"}],
                      "order_by": [{"column": "month", "dir": "asc"}]}, {"site": "S02"}),
    ):
        built = build_sql(spec, "enrollment", columns)
        res = await run_sql(built.sql, params, set(metas), max_rows=10)
        assert res.error is None, res.error
        out[name] = {"sql": built.sql, "rows": json.loads(json.dumps(res.rows, default=str))}
    check_snapshot("table_queries", out)
    async with db() as s:
        await drop_data_tables(s)
