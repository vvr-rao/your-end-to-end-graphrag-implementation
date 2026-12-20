"""Pipeline integration test against a small synthetic ontology zip with mocked LLM responses.

Verifies the full prune-expand wiring without making any real LLM calls.
The router is monkey-patched to return deterministic JSON for each task.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from backend.app.services import pipeline_llm
from backend.app.services.llm_router import ChatResult
from backend.app.services.pipeline import run_merge

REPO_ROOT = Path(__file__).resolve().parents[3]
# Invented for these tests (tests/fixtures/baseline/generate.py). Committed, so a
# missing file must fail the test, never skip it.
TRIALS_ZIP = REPO_ROOT / "backend" / "tests" / "fixtures" / "baseline" / "trials_ontology.zip"


def _stub_chat_factory():
    """Return an async `chat` that picks a deterministic response per task."""

    async def stub_chat(self, task: str, *, system: str, user: str) -> ChatResult:
        if task == "chunk_classification":
            # Return one arbitrary IRI so Stage 2 fires for the chunk.
            # (After the "skip empty Stage 1" optimization, an empty
            # relevant_iris list would cause Stage 2 to be skipped, which
            # this test specifically wants to exercise.)
            payload = {"relevant_iris": ["https://example.org/yegi-test/trials/general.owl#TrialThing"]}
        elif task == "class_proposal":
            payload = {
                "MATCHES FOUND": [],
                "MATCH NOT FOUND": [
                    {"LABEL": "MockedNewConcept", "DESCRIPTION": "Mock new class from documents."},
                    {"LABEL": "MockedSecondConcept", "DESCRIPTION": "Mock target class for the relation."},
                ],
                "MATCH NOT FOUND RELATIONS": [
                    {"LABEL": "mockedRelatesTo", "DESCRIPTION": "Mock relation between the two new classes.",
                     "DOMAIN": "MockedNewConcept", "RANGE": "MockedSecondConcept"},
                ],
            }
        elif task == "match_dedup":
            payload = json.loads(user.split("INPUT:\n", 1)[1].split("\n\nReturn", 1)[0])
        elif task == "compact_description":
            iris = re.findall(r'"iri": "([^"]+)"', user)
            payload = {"results": [{"iri": i, "compact_description": "Mock short text."} for i in iris]}
        else:
            payload = {}
        return ChatResult(
            text=json.dumps(payload),
            model="mock",
            provider="mock",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=0.0,
        )

    return stub_chat


@pytest.fixture(autouse=True)
def _scripted_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pair-by-pair duplicate check embeds class names when its database is
    reachable; these tests must not depend on that, nor call a provider."""
    from backend.tests.baseline.support import use_word_vectors

    use_word_vectors(monkeypatch)


@pytest.mark.asyncio
async def test_build_pipeline_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "sample.txt").write_text(
        "Clinical trials use randomized controlled designs to evaluate intervention safety and efficacy.\n\n"
        "Adverse events must be tracked throughout the study period to ensure participant safety."
    )

    # Patch the router's chat method to deterministic responses.
    from backend.app.services.llm_router import LLMRouter

    monkeypatch.setattr(LLMRouter, "chat", _stub_chat_factory())

    out_root = tmp_path / "out"
    out_root.mkdir()

    # Step 1: deterministic merge (no LLM)
    merged_dir = run_merge(input_ontologies=[TRIALS_ZIP], output_root=out_root)
    assert (merged_dir / "merged.owl").exists()

    # Step 2: prune-expand with mocked LLM
    result_dir = await pipeline_llm.prune_and_expand_async(
        input_folder=merged_dir,
        documents_dir=docs_dir,
        output_root=out_root,
        max_hops=1,
        max_cost_usd=10.0,
        dry_run=False,
    )

    assert (result_dir / "merged.owl").exists()
    assert (result_dir / "merged.json").exists()
    manifest = json.loads((result_dir / "manifest.json").read_text())
    assert manifest["operation"] == "prune-expand"
    assert manifest["parent_version"] == str(merged_dir.resolve())

    stats = json.loads((result_dir / "stats.json").read_text())
    assert "before" in stats and "after" in stats

    # The audit log should have at least the dedup record + chunk records.
    audit_lines = (result_dir / "llm_audit.jsonl").read_text().splitlines()
    assert len(audit_lines) >= 1

    # The mocked LLM proposed two classes + one relation; verify both
    # classes were created AND the relation now lives in the
    # object_properties_dict with domain/range resolving to those classes.
    merged = json.loads((result_dir / "merged.json").read_text())
    classes = merged["classes_dict"]
    obj_props = merged["object_properties_dict"]
    mocked_class_iris = [
        iri for iri, c in classes.items()
        if any(lbl in ("MockedNewConcept", "MockedSecondConcept") for lbl in c.get("labels", []))
    ]
    assert len(mocked_class_iris) == 2, mocked_class_iris
    mocked_props = [
        iri for iri, p in obj_props.items()
        if "mockedRelatesTo" in p.get("labels", [])
    ]
    assert len(mocked_props) == 1, mocked_props
    rel = obj_props[mocked_props[0]]
    domain_iris = {d.get("iri") for d in rel["domain"]}
    range_iris = {r.get("iri") for r in rel["range"]}
    assert domain_iris & set(mocked_class_iris)
    assert range_iris & set(mocked_class_iris)


@pytest.mark.asyncio
@pytest.mark.parametrize("compact", [True, False])
async def test_prune_expand_compacts_descriptions_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compact: bool,
) -> None:
    """summarize-descriptions is a default step of prune-expand. The result has
    the short texts, the input folder never changes, and the next run from the
    same merge takes them from the cache."""
    from backend.app.services.llm_router import LLMRouter

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "sample.txt").write_text("Clinical trials evaluate intervention safety and efficacy.")
    monkeypatch.setattr(LLMRouter, "chat", _stub_chat_factory())
    out_root = tmp_path / "out"
    out_root.mkdir()
    merged_dir = run_merge(input_ontologies=[TRIALS_ZIP], output_root=out_root)
    before = {f.name: f.read_bytes() for f in merged_dir.iterdir()}
    asked: list[str] = []
    stub = LLMRouter.chat

    async def counting(self, task, **kw):
        asked.append(task)
        return await stub(self, task, **kw)

    monkeypatch.setattr(LLMRouter, "chat", counting)
    for run in (1, 2):
        out = await pipeline_llm.expand_only_full_async(  # keeps every class
            input_folder=merged_dir, documents_dir=docs_dir, output_root=out_root,
            max_hops=1, max_cost_usd=10.0, dry_run=False, compact_descriptions=compact,
        )
        classes = json.loads((out / "merged.json").read_text())["classes_dict"]
        texts = {c["compact_description"] for c in classes.values() if c.get("compact_description")}
        assert texts == ({"Mock short text."} if compact else set())
        assert ("compact_description" in asked) is (compact and run == 1), f"run {run}"
        asked.clear()
    assert {f.name: f.read_bytes() for f in merged_dir.iterdir()} == before


@pytest.mark.asyncio
async def test_expand_only_keeps_every_source_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """expand-only = prune-expand without the prune: every source class of the
    merge survives (prune-expand drops the ones the corpus never matched), and
    the new classes are still added."""
    from backend.app.services.llm_router import LLMRouter

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "sample.txt").write_text(
        "Clinical trials use randomized controlled designs to evaluate intervention safety."
    )
    monkeypatch.setattr(LLMRouter, "chat", _stub_chat_factory())
    out_root = tmp_path / "out"
    out_root.mkdir()
    merged_dir = run_merge(input_ontologies=[TRIALS_ZIP], output_root=out_root)
    source = json.loads((merged_dir / "merged.json").read_text())["classes_dict"]

    eo_dir = await pipeline_llm.expand_only_full_async(
        input_folder=merged_dir, documents_dir=docs_dir, output_root=out_root,
        max_hops=1, max_cost_usd=10.0, dry_run=False,
    )
    pe_dir = await pipeline_llm.prune_and_expand_async(
        input_folder=merged_dir, documents_dir=docs_dir, output_root=out_root,
        max_hops=1, max_cost_usd=10.0, dry_run=False,
    )

    assert eo_dir.name.endswith("-expand-only")
    assert json.loads((eo_dir / "manifest.json").read_text())["operation"] == "expand-only"
    eo = json.loads((eo_dir / "merged.json").read_text())["classes_dict"]
    pe = json.loads((pe_dir / "merged.json").read_text())["classes_dict"]

    assert set(source) <= set(eo), "expand-only must keep every source class"
    assert len(pe) < len(eo), "prune-expand prunes; expand-only does not"
    new = [i for i, c in eo.items() if "MockedNewConcept" in (c.get("labels") or [])]
    assert len(new) == 1
