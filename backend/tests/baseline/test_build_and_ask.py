"""One small build from start to finish, with invented model replies: merge,
expand, load, register, extract, dates, question. Records the counts, the
evidence and the citations as they are today.

Needs ONTOLOGY_BUILD_TEST_DSN (a migrated database named ``*_test``); its graph
tables are emptied. CI runs it on Linux."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from backend.tests.baseline.support import DATA, check_snapshot, graph_summary

TRIALS = "https://example.org/yegi-test/trials"
QUESTION = "Which organization sponsors the Lumen-1 trial?"



async def _build_ontology(tmp_path: Path, expand: bool, documents: Path = DATA / "texts") -> Path:
    from backend.app.services import pipeline_llm
    from backend.app.services.pipeline import run_merge

    merged = run_merge(input_ontologies=[DATA / "trials_ontology.zip"], output_root=tmp_path)
    run = pipeline_llm.expand_only_full_async if expand else pipeline_llm.prune_and_expand_async
    return await run(input_folder=merged, documents_dir=documents, output_root=tmp_path, max_hops=1,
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


@pytest.mark.skipif(sys.platform == "win32", reason="links and file permissions differ on Windows")
async def test_the_manifest_lists_only_the_documents_read(scripted, tmp_path: Path) -> None:
    """A subfolder, hidden and unsupported files, and a link to a file outside
    the approved folders: the manifest lists the three documents, and the file
    outside is never opened (it cannot be read: opening it would fail)."""
    docs = tmp_path / "docs"
    shutil.copytree(DATA / "texts", docs)
    (docs / "notes").mkdir()
    (docs / "notes" / "readme.md").write_text("Not a document.", encoding="utf-8")
    (docs / ".hidden.txt").write_text("Hidden.", encoding="utf-8")
    secret = tmp_path / "private" / "diary.txt"
    secret.parent.mkdir()
    secret.write_text("Private notes that must never be read.", encoding="utf-8")
    secret.chmod(0)
    (docs / "diary.txt").symlink_to(secret)
    try:
        out = await _build_ontology(tmp_path / "out", expand=True, documents=docs)
    finally:
        secret.chmod(0o600)
    assert not scripted.unexpected, scripted.unexpected[0]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert sorted(d["name"] for d in manifest["input_documents"]) == sorted(p.name for p in (DATA / "texts").iterdir())
    assert all(d["sha256"] for d in manifest["input_documents"])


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
    async with db() as s:
        check_snapshot("graph", await graph_summary(s))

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
