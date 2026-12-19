"""Defects known today, written as the behaviour we want. Each is an expected
failure; ``strict`` makes a fixed one fail the suite until its mark is removed.
``raises`` keeps a broken test from counting as the defect."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from backend.tests.baseline.support import DATA


def defect(milestone: str, reason: str):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"{milestone}: {reason}")


ZIP = DATA / "trials_ontology.zip"
GEN = "https://example.org/yegi-test/trials/general.owl"


def _merge(tmp_path: Path, *files: Path) -> Path:
    from backend.app.services.pipeline import run_merge

    return run_merge(input_ontologies=[ZIP, *files], output_root=tmp_path)


def _json(folder: Path) -> dict:
    return json.loads((folder / "merged.json").read_text(encoding="utf-8"))


# --- ontology files ---------------------------------------------------------

def _reimport(folder: Path) -> dict:
    from backend.app.services.ontology_io import enumerate_inputs, load_ontology_files

    with enumerate_inputs([folder / "merged.owl"]) as bundle:
        return json.loads(json.dumps(load_ontology_files(bundle.sources, stamp_provenance=True), default=str))


def test_owl_round_trip_keeps_every_item_and_parent(tmp_path: Path) -> None:
    """What an export to OWL and back does keep today."""
    folder = _merge(tmp_path)
    before, after = _json(folder), _reimport(folder)
    for kind in before:
        assert set(before[kind]) == set(after[kind]), kind

    def parents(d: dict) -> dict:
        return {i: sorted(p.get("iri") or "" for p in c["superclasses"]) for i, c in d["classes_dict"].items()}

    assert parents(before) == parents(after)


@defect("M1", "an export to OWL and back changes the ontology")
def test_owl_round_trip_is_identical(tmp_path: Path) -> None:
    folder = _merge(tmp_path)
    assert _reimport(folder) == _json(folder)


@defect("M1", "fields that exist only in merged.json are lost")
def test_owl_round_trip_keeps_short_descriptions(tmp_path: Path) -> None:
    from backend.app.services import folder_io, ontology_export

    folder = _merge(tmp_path)
    data = _json(folder)
    data["classes_dict"][f"{GEN}#TRL0002"]["compact_description"] = "A human."
    folder_io.write_merged_json(folder, data)
    ontology_export.write_owl(data, folder / "merged.owl")
    assert _reimport(folder)["classes_dict"][f"{GEN}#TRL0002"].get("compact_description") == "A human."


def _edit_owl(folder: Path, edit: str) -> None:
    import rdflib
    from rdflib.namespace import OWL, RDF, RDFS

    path, g = folder / "merged.owl", rdflib.Graph()
    g.parse(str(path), format="xml")
    person, archive = rdflib.URIRef(f"{GEN}#TRL0002"), rdflib.URIRef(f"{GEN}#TRL0007")
    if edit == "add":
        new = rdflib.URIRef(f"{GEN}#Reviewer")
        g.add((new, RDF.type, OWL.Class))
        g.add((new, RDFS.label, rdflib.Literal("Reviewer")))
        g.add((new, RDFS.subClassOf, person))
    elif edit == "rename":
        for label in list(g.objects(person, RDFS.label)):
            g.remove((person, RDFS.label, label))
        g.add((person, RDFS.label, rdflib.Literal("Human")))
    else:
        g.remove((archive, None, None))
    g.serialize(str(path), format="xml")


def _edit_is_present(folder: Path, edit: str) -> bool:
    classes = _json(folder)["classes_dict"]
    if edit == "add":
        return f"{GEN}#Reviewer" in classes
    if edit == "rename":
        return classes[f"{GEN}#TRL0002"]["labels"] == ["Human"]
    return f"{GEN}#TRL0007" not in classes


@defect("M1", "edits to merged.owl are ignored, with or without --use-owl")
@pytest.mark.parametrize("use_owl", [False, True])
@pytest.mark.parametrize("edit", ["add", "rename", "delete"])
async def test_ontology_edit_reaches_the_next_step(scripted, tmp_path: Path, edit: str, use_owl: bool) -> None:
    from backend.app.services import pipeline_llm

    folder = _merge(tmp_path)
    _edit_owl(folder, edit)
    out = await pipeline_llm.expand_only_full_async(
        input_folder=folder, documents_dir=DATA / "texts", output_root=tmp_path, max_hops=1, max_cost_usd=1.0,
        dry_run=False, compact_descriptions=False, use_owl=use_owl)
    assert _edit_is_present(out, edit)


async def _run_with_fake_compaction(monkeypatch, scripted, tmp_path: Path, **kw) -> tuple[Path, Path]:
    from backend.app.services import pipeline_llm

    async def compact(*, classes_dict, **_):
        scripted.calls.append("compact_description")
        for c in classes_dict.values():
            c["compact_description"] = "Short."
        return {"classes_summarized": len(classes_dict), "classes_total": len(classes_dict), "classes_skipped": 0,
                "llm_calls": 1, "cost_usd": 0.0}

    monkeypatch.setattr(pipeline_llm, "summarize_class_descriptions_async", compact)
    folder = _merge(tmp_path)
    shutil.copytree(folder, tmp_path / "reviewed")
    await pipeline_llm.prune_and_expand_async(
        input_folder=folder, documents_dir=DATA / "texts", output_root=tmp_path, max_hops=1, max_cost_usd=1.0,
        dry_run=False, **kw)
    return folder, tmp_path / "reviewed"


@defect("M1", "compaction rewrites the folder it reads")
async def test_reviewed_folder_is_not_changed(monkeypatch, scripted, tmp_path: Path) -> None:
    folder, reviewed = await _run_with_fake_compaction(monkeypatch, scripted, tmp_path)
    for f in ("merged.json", "merged.owl"):
        assert (folder / f).read_bytes() == (reviewed / f).read_bytes(), f"{f} changed"


@defect("M2", "paid compaction runs before the subset preview")
async def test_subset_preview_comes_first(monkeypatch, scripted, tmp_path: Path) -> None:
    from backend.app.services import corpus_selection

    async def labels(labels, router, task=""):
        return {x: x for x in labels}

    async def label(*_a, **_k):
        scripted.calls.append("document_type_label")
        return "report", "report"

    monkeypatch.setattr(corpus_selection, "consolidate_labels", labels)
    monkeypatch.setattr(corpus_selection, "_label_document", label)
    await _run_with_fake_compaction(monkeypatch, scripted, tmp_path, select_subset=True, selection_yes=False)
    assert "document_type_label" in scripted.calls or pytest.fail("preview did not run")
    assert "compact_description" not in scripted.calls


@defect("M1", "an ontology file that cannot be read is skipped and the merge succeeds")
def test_unreadable_ontology_file_stops_the_merge(tmp_path: Path) -> None:
    bad = tmp_path / "mine.owl"
    bad.write_text("<rdf:RDF this is not XML", encoding="utf-8")
    try:
        _merge(tmp_path / "out", bad)
    except Exception:
        return
    raise AssertionError("the merge succeeded without the user's file")


@defect("M1", "an unclosed quote in a CSV swallows the following rows without a warning")
def test_malformed_csv_is_reported(capsys) -> None:
    from backend.app.services.structured.discovery import discover_tables
    from backend.app.services.structured.profiling import profile_table

    (src,) = discover_tables(DATA / "bad_tables").tables  # two data rows
    try:
        rows = profile_table(src).row_count
    except Exception:
        return
    assert rows == 2 or "malformed.csv" in "".join(capsys.readouterr())


# --- money, keys, caches ----------------------------------------------------

@defect("M1", "the BioPortal key is part of the address that is printed")
def test_download_does_not_print_the_key(monkeypatch, capsys, tmp_path: Path) -> None:
    import importlib.util

    from backend.tests.baseline.support import ROOT

    spec = importlib.util.spec_from_file_location("dl_onto", ROOT / "source_ontologies" / "download_ontology.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class Reply:
        status_code, headers = 200, {}

        def __init__(self, url):
            self.url = url

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size):
            yield b"x"

    monkeypatch.setattr(mod.requests, "get", lambda url, **_: Reply(url))
    mod.download_ontology("https://example.org/o/download?apikey=SECRET-KEY", str(tmp_path), filename="o.rdf")
    assert "SECRET-KEY" not in capsys.readouterr().out


@defect("M2", "a build selects its documents again instead of using the approved selection.json")
async def test_build_uses_the_approved_selection(monkeypatch, scripted, tmp_path: Path) -> None:
    """The selection step picks another document the second time, as it can after
    a file is added. The build must still use what the user approved."""
    from backend.app.services import corpus_selection, pipeline_llm

    async def labels(labels, router, task=""):
        return {x: x for x in labels}

    async def label(*_a, **_k):
        return "report", "report"

    picks = iter(["trial_report.txt", "safety_note.txt"])

    def pick(profiles, *, cfg, skipped=None):
        path = {p.path.name: p.path for p in profiles}[next(picks)]
        return corpus_selection.SelectionResult(
            profiles=profiles, selected=[path], k=1, reasons={path: ["cluster-representative"]}, skipped=skipped or [])

    monkeypatch.setattr(corpus_selection, "consolidate_labels", labels)
    monkeypatch.setattr(corpus_selection, "_label_document", label)
    monkeypatch.setattr(corpus_selection, "select_representatives", pick)
    merged = _merge(tmp_path)
    chosen = []
    for approved in (False, True):
        out = await pipeline_llm.prune_and_expand_async(
            input_folder=merged, documents_dir=DATA / "texts", output_root=tmp_path, max_hops=1, max_cost_usd=1.0,
            dry_run=False, compact_descriptions=False, select_subset=True, selection_yes=approved)
        report = json.loads((out / "selection.json").read_text(encoding="utf-8"))
        chosen.append([d["name"] for d in report["documents"] if d["selected"]])
    assert not scripted.unexpected or pytest.fail(scripted.unexpected[0])
    assert chosen[0] == ["trial_report.txt"] or pytest.fail("the preview did not run as set up")
    assert chosen[1] == chosen[0]


@defect("M2", "the document-type merge is paid for on every preview")
async def test_second_preview_makes_no_paid_call(monkeypatch, tmp_path: Path) -> None:
    from types import SimpleNamespace

    from backend.app.services.corpus_selection import consolidate_labels

    monkeypatch.setenv("GRAPHRAG_CACHE_ROOT", str(tmp_path))
    calls = []

    class Router:
        async def chat(self, task, **_):
            calls.append(task)
            return SimpleNamespace(text='{"annual report": "report", "report": "report"}')

    for _ in range(2):
        assert await consolidate_labels(["report", "annual report"], Router()) == {
            "annual report": "report", "report": "report"}
    assert len(calls) == 1


@defect("M3", "a model with no listed price is reported as free")
def test_unknown_price_is_not_zero() -> None:
    from backend.app.services.llm_router import _estimate_cost

    assert _estimate_cost("a-model-without-a-price", 1000, 1000) != 0.0


@defect("M1", "saved summaries are keyed on the rental, so a second rental pays for them again")
def test_summaries_are_reused_by_the_next_rental(monkeypatch, tmp_path: Path) -> None:
    from backend.app.services import evaluated_summarizer

    monkeypatch.setenv("GRAPHRAG_CACHE_ROOT", str(tmp_path))
    first, second = (evaluated_summarizer._cache_key("Same text.", f"user/rental-{n}", 3, 12000, 1200) for n in (1, 2))
    assert first == second


@defect("M1", "an interrupted write damages the saved PDF tables")
def test_pdf_table_cache_survives_an_interrupted_write(monkeypatch, tmp_path: Path) -> None:
    from backend.app.services import table_cache

    def save(tables):
        table_cache.save(tmp_path, "k", doc_sha="d", doc_path=None, tables=tables)

    save([{"n": 1}])
    real = Path.write_text

    def killed(self, data, *a, **kw):
        real(self, data[: len(data) // 2], *a, **kw)
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "write_text", killed)
    with pytest.raises(KeyboardInterrupt):
        save([{"n": 2}])
    monkeypatch.undo()
    hit = table_cache.load(tmp_path, "k")
    assert hit is not None and hit.tables == [{"n": 1}]


@defect("Phase 2", "a refused request has no CORS headers, so the browser reports a network failure")
def test_wrong_token_reply_can_be_read_by_the_browser() -> None:
    from fastapi.testclient import TestClient

    from backend.app.core.config import get_settings
    from backend.app.main import app

    r = TestClient(app).get("/documents", headers={
        "Authorization": "Bearer wrong", "Origin": get_settings().frontend_origins[0]})
    assert r.status_code == 401 or pytest.fail("expected 401")
    assert "access-control-allow-origin" in r.headers


# --- ontology downloads (a made-up file stands in for the bundled copy) ------

@pytest.fixture
def fetcher(monkeypatch, tmp_path: Path):
    """fetch_ontology with an empty source folder and downloads that fail."""
    import sys

    from backend.tests.baseline.support import ROOT

    monkeypatch.syspath_prepend(str(ROOT / "source_ontologies"))
    sys.modules.pop("fetch_ontology", None)
    import fetch_ontology as mod

    def refused(url, *_a, **_k):
        raise OSError(f"401 Client Error for url: {url}")

    bundled = tmp_path / "src" / mod.REGISTRY["pharma"]["vendored"]
    bundled.parent.mkdir(parents=True)
    bundled.write_bytes(b"the bundled copy")
    monkeypatch.setattr(mod, "HERE", tmp_path / "src")
    monkeypatch.setattr(mod, "download_ontology", refused)
    monkeypatch.delenv("BIOPORTAL_API_KEY", raising=False)
    yield mod
    sys.modules.pop("fetch_ontology", None)


@defect("M1", "the download step succeeds with the bundled OCRe copy when nothing was downloaded")
@pytest.mark.parametrize("key", [None, "SECRET-KEY"], ids=["no-key", "download-fails"])
def test_failed_ocre_download_is_not_replaced_by_the_bundled_copy(fetcher, tmp_path: Path, key) -> None:
    try:
        out = fetcher.fetch("pharma", dest_root=tmp_path / "out", apikey=key)
    except (SystemExit, Exception):
        return
    assert out.read_bytes() != b"the bundled copy"


@defect("M1", "a failed BioPortal download prints the address with the key")
def test_failed_download_does_not_print_the_key(fetcher, tmp_path: Path, capsys) -> None:
    try:
        fetcher.fetch("pharma", dest_root=tmp_path / "out", apikey="SECRET-KEY")
    except (SystemExit, Exception):
        pass
    assert "SECRET-KEY" not in "".join(capsys.readouterr())


# --- rented GPUs (fake command and clients; nothing is called) ---------------

@pytest.fixture
def gpu(monkeypatch, tmp_path: Path):
    """The two GPU scripts with every outside effect replaced."""
    from types import SimpleNamespace

    from backend.app.core import config
    from backend.tests.baseline.support import ROOT

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import _skillutil
    import deepinfra_deploy
    import modal_gpu

    def no_call(*a, **_k):
        pytest.fail(f"unexpected outside call: {a[:2]}")

    ledger = tmp_path / "ledger.jsonl"
    for mod in (deepinfra_deploy, modal_gpu):
        monkeypatch.setattr(mod, "DEFAULT_LEDGER", ledger)
    monkeypatch.setattr(modal_gpu, "_modal_env", lambda: {})
    monkeypatch.setattr(modal_gpu, "_render_models", lambda: None)
    monkeypatch.setattr(modal_gpu.subprocess, "run", no_call)
    monkeypatch.setattr(deepinfra_deploy, "_call", no_call)
    monkeypatch.setattr(_skillutil, "set_env_values", no_call)
    monkeypatch.setattr(config, "get_settings", lambda: SimpleNamespace(modal_llm_api_key="test"))
    return SimpleNamespace(modal=modal_gpu, deepinfra=deepinfra_deploy, ledger=ledger)


@defect("M4", "a failed stop is recorded as stopped, so a GPU that still bills looks released")
def test_failed_modal_stop_stays_open_in_the_ledger(gpu, monkeypatch) -> None:
    from types import SimpleNamespace

    gpu.deepinfra.ledger(gpu.ledger, {"event": "create", "deploy_id": "modal:fc-1", "usd_hr": 9.98, "label": "test"})
    commands = []

    def failing(cmd, **_k):
        commands.append(cmd)
        return SimpleNamespace(returncode=1, stdout="", stderr="could not reach Modal")

    monkeypatch.setattr(gpu.modal.subprocess, "run", failing)
    assert gpu.modal.down([]) != 0 or pytest.fail("the failed stop reported success")
    assert [c[2:5] for c in commands] == [["modal", "app", "stop"]] or pytest.fail("the stop command was not sent")
    (row,) = gpu.deepinfra.gpu_hours(gpu.ledger)
    assert row["hours"] is None


@defect("M4", "a Modal GPU is started before anything is recorded")
def test_modal_rental_is_recorded_before_it_starts(gpu, monkeypatch) -> None:
    import sys
    from types import SimpleNamespace

    recorded = []

    class Call:
        object_id = "fc-1"

        def get(self, timeout):
            return None  # the server ended at once

    class Function:
        @staticmethod
        def from_name(_app, name):
            def spawn(**_k):
                recorded.append(gpu.ledger.exists() and bool(gpu.ledger.read_text(encoding="utf-8").strip()))
                return Call()

            return SimpleNamespace(remote=lambda *_a: None, spawn=spawn)

    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(
        Function=Function, Dict=SimpleNamespace(from_name=lambda *_a, **_k: {})))
    monkeypatch.setattr(gpu.modal.subprocess, "run", lambda *_a, **_k: SimpleNamespace(returncode=0, stdout="", stderr=""))
    gpu.modal.up(["--yes", "--from-sizing", str(gpu.ledger.parent / "none.json")])
    assert len(recorded) == 1 or pytest.fail("the GPU start was not reached")
    assert recorded == [True]


@defect("M4", "a DeepInfra GPU is created before anything is recorded")
def test_deepinfra_rental_is_recorded_before_it_is_created(gpu, monkeypatch) -> None:
    recorded = []

    def call(method, path, body=None):
        assert (method, path) == ("POST", "/deploy/llm") or pytest.fail(f"unexpected {method} {path}")
        recorded.append(gpu.ledger.exists() and bool(gpu.ledger.read_text(encoding="utf-8").strip()))
        return {"deploy_id": "d-1"}

    monkeypatch.setattr(gpu.deepinfra, "_call", call)
    sizing = gpu.ledger.parent / "sizing.json"
    sizing.write_text(json.dumps({
        "repo": "Qwen/Qwen3.8-27B-FP8", "max_batch_size": 8, "concurrency": {}, "fallbacks": [],
        "option": {"label": "1x H100", "gpu": "H100-80GB", "num_gpus": 1, "instances": 1, "usd_hr": 2.9}}),
        encoding="utf-8")
    gpu.deepinfra.main(["create", "--from-sizing", str(sizing), "--ledger", str(gpu.ledger), "--yes", "--no-wait",
                        "--skip-availability"])
    assert len(recorded) == 1 or pytest.fail("the create call was not reached")
    assert recorded == [True]


# --- documents in the database ----------------------------------------------

async def _status(session_scope) -> list[tuple[str, str, int]]:
    """(file name, status, number of active chunks) per stored document."""
    from sqlalchemy import text

    async with session_scope() as s:
        return sorted(tuple(r) for r in (await s.execute(text(
            "SELECT d.file_name, d.status, count(c.id) FILTER (WHERE c.status = 'ACTIVE') FROM graphrag.documents d "
            "LEFT JOIN graphrag.chunks c ON c.document_id = d.id GROUP BY d.id, d.file_name, d.status"))).all())


async def _add(folder: Path) -> None:
    from backend.app.services.db_document_ingest import ingest_documents_folder

    await ingest_documents_folder(folder, mine_aliases=False)


async def _iri(session_scope, **where) -> str:
    from sqlalchemy import text

    async with session_scope() as s:
        return (await s.execute(text(
            "SELECT document_identifier FROM graphrag.documents WHERE status = :status"), where)).scalar_one()


@pytest.fixture
def inbox(tmp_path: Path, monkeypatch, scripted) -> Path:
    from backend.app.services import db_document_ingest

    async def no_aliases(tag):
        return None

    monkeypatch.setattr(db_document_ingest, "_refresh_aliases", no_aliases)
    d = tmp_path / "inbox"
    d.mkdir()
    (d / "note.txt").write_text("Zelorin can cause headache.", encoding="utf-8")
    return d


@defect("M1", "a document saved without its chunks is skipped for ever")
async def test_interrupted_registration_is_completed(db, inbox, monkeypatch) -> None:
    from backend.app.services import db_document_ingest

    class Killed(BaseException):
        pass

    def killed(*_a, **_k):
        raise Killed

    with monkeypatch.context() as m:
        m.setattr(db_document_ingest, "_chunk_iri", killed)
        with pytest.raises(Killed):
            await _add(inbox)
    await _add(inbox)
    assert await _status(db) == [("note.txt", "ACTIVE", 1)]


@defect("M1", "update-document removes the old version before the new one is saved")
async def test_failed_update_keeps_the_old_version(db, inbox, tmp_path, monkeypatch) -> None:
    from backend.app.services import db_document_lifecycle as life

    await _add(inbox)
    iri = await _iri(db, status="ACTIVE")
    new = tmp_path / "new"
    new.mkdir()
    (new / "note.txt").write_text("Zelorin can cause headache and nausea.", encoding="utf-8")

    async def fail(*_a, **_k):
        raise ConnectionError("lost")

    monkeypatch.setattr(life, "ingest_documents_folder", fail)
    with pytest.raises(ConnectionError):
        await life.update_document(iri, new / "note.txt")
    assert await _status(db) == [("note.txt", "ACTIVE", 1)]


@defect("M1", "update-document also adds every other file in the folder")
async def test_update_adds_only_the_named_file(db, inbox, tmp_path) -> None:
    from backend.app.services.db_document_lifecycle import update_document

    await _add(inbox)
    new = tmp_path / "new"
    new.mkdir()
    (new / "note.txt").write_text("Zelorin can cause headache and nausea.", encoding="utf-8")
    (new / "private.txt").write_text("Not meant to be added.", encoding="utf-8")
    await update_document(await _iri(db, status="ACTIVE"), new / "note.txt")
    assert [r[0] for r in await _status(db) if r[1] == "ACTIVE"] == ["note.txt"]


@defect("M1", "a deleted document cannot be added again")
async def test_deleted_document_can_be_added_again(db, inbox) -> None:
    from backend.app.services.db_document_lifecycle import delete_document

    await _add(inbox)
    await delete_document(await _iri(db, status="ACTIVE"), hard=False)
    await _add(inbox)
    assert await _status(db) == [("note.txt", "ACTIVE", 1)]


@defect("M1", "returning to an older version leaves no active version")
async def test_update_back_to_an_older_version(db, inbox) -> None:
    from backend.app.services.db_document_lifecycle import update_document

    note = inbox / "note.txt"
    first = note.read_text(encoding="utf-8")
    await _add(inbox)
    for body in ("Zelorin can cause headache and nausea.", first):
        iri = await _iri(db, status="ACTIVE")
        note.write_text(body, encoding="utf-8")
        await update_document(iri, note)
    assert sorted(s for _, s, _ in await _status(db)) == ["ACTIVE", "DELETED"]


@defect("M1", "register-documents reports success when the alias refresh fails")
def test_failed_alias_refresh_is_reported(monkeypatch, db_url, scripted, tmp_path: Path) -> None:
    from backend.app.cli.main import main
    from backend.app.services import alias_mining

    async def fail(*_a, **_k):
        raise RuntimeError("no alias table")

    monkeypatch.setattr(alias_mining, "mine_aliases", fail)
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "n.txt").write_text(f"Note {tmp_path.name}.", encoding="utf-8")
    assert main(["register-documents", "--input", str(tmp_path / "in")]) != 0


# --- graph ------------------------------------------------------------------

@defect("M1", "the database accepts the same relationship twice")
async def test_identical_relationship_is_refused(db) -> None:
    from sqlalchemy import text
    from sqlalchemy.exc import IntegrityError

    row = ("INSERT INTO graphrag.graph_relationships (source_node_type, source_node_id, target_node_type, "
           "target_node_id, predicate_iri, relationship_type, relationship_source, graph_version) VALUES "
           "('entity', '00000000-0000-0000-0000-000000000001', 'entity', '00000000-0000-0000-0000-000000000002', "
           "'https://example.org/p', 'p', 'DOCUMENT_EXTRACTION', 1)")
    try:
        async with db() as s:
            await s.execute(text(row))
            await s.execute(text(row))
    except IntegrityError:
        return
    raise AssertionError("stored twice")


@defect("M1", "db-init keeps a class that was removed from the ontology")
async def test_unused_deleted_class_leaves_the_database(db, scripted, tmp_path: Path) -> None:
    from sqlalchemy import text

    from backend.app.services.db_ontology_import import import_ontology_folder
    from backend.app.services.folder_io import write_merged_json

    folder, gone = _merge(tmp_path), f"{GEN}#TRL0007"
    await import_ontology_folder(folder)
    data = _json(folder)
    del data["classes_dict"][gone]
    write_merged_json(folder, data)
    await import_ontology_folder(folder)
    async with db() as s:
        n = (await s.execute(text("SELECT count(*) FROM graphrag.ontology_classes WHERE iri = :i"), {"i": gone})).scalar()
    assert n == 0


@defect("M2", "a saved answer keeps only 500 characters of each source")
async def test_saved_answer_keeps_the_whole_cited_text(db) -> None:
    from sqlalchemy import text

    from backend.app.services import retrieval

    body = "Zelorin. " * 100
    res = retrieval.RetrievalResult(answer="a", mode="simple_qa", resolved_query="q")
    res.evidence = [{"kind": "chunk", "chunk_id": "00000000-0000-0000-0000-000000000001", "iri": "https://example.org/c",
                     "text": body, "score": 1.0, "rank": 1}]
    await retrieval._persist_run(res, mode="simple_qa", resolved_query="q", matched_classes=[], matched_entities=[],
                                 matched_times=[], graph_hops=1, conversation_turn_id=None)
    async with db() as s:
        saved = (await s.execute(text("SELECT snippet FROM graphrag.retrieval_evidence"))).scalar_one()
    assert saved == body


@defect("M2", "CHAT answers from an update that is still running")
async def test_chat_does_not_read_an_unfinished_update(db, inbox, scripted) -> None:
    """A finished graph, then an update that stops after its documents are saved
    and before entities are extracted. Until it finishes, CHAT must find exactly
    what it found before."""
    from backend.app.services.db_entity_extract import extract_entities_streamed
    from backend.app.services.db_ontology_import import import_ontology_folder
    from backend.app.services.retrieval import retrieve_and_answer

    async def ask() -> list[str]:
        res = await retrieve_and_answer("Which organization sponsors the Lumen-1 trial?", mode="simple_qa",
                                        use_structured_data=False)
        assert not scripted.unexpected or pytest.fail(scripted.unexpected[0])
        return sorted(e["iri"] for e in res.evidence)

    await import_ontology_folder(_merge(inbox.parent))
    (inbox / "note.txt").unlink()
    shutil.copy(DATA / "texts" / "trial_report.txt", inbox)
    await _add(inbox)
    await extract_entities_streamed(batch_size=2, max_cost_usd=1.0, relationship_gap_pass=False)
    before = await ask()
    assert before or pytest.fail("nothing found before the update")
    shutil.copy(DATA / "texts" / "safety_note.txt", inbox)
    await _add(inbox)  # extract-entities has not run yet
    assert await ask() == before
