"""Opt-in heading context for the evidence gate (relationship_extract
`evidence_context: heading`, set only in the DeepInfra preset).

Bullet-list summaries name a section's subject once, in the heading; the
bullets under it do not repeat it. With the flag, an end named only in the
chunk's [Document: ...] line or the nearest heading above the quote counts.
Without it the gate is unchanged. Synthetic names only."""
from __future__ import annotations

import asyncio
import contextlib
import json
from types import SimpleNamespace

from backend.app.services import db_entity_extract as dee

PROD = "https://x#Product"
PART = "https://x#Part"
HAS = "https://x#hasPart"
MENU = [{"iri": HAS, "label": "hasPart", "domain_label": "Product",
         "range_label": "Part", "domain_iris": [PROD], "range_iris": [PART]}]
TEXT = ("[Document: Zorvix widget -- maintenance guide]\n"
        "**Zorvix Widget Overview**\n"
        "- **Components:** Kelvar spring, Tamsin gear.\n"
        "**Quillon Widget Overview**\n"
        "- **Components:** Brask valve.\n")
KEPT = [{"canonical_name": n, "short_name": n, "class_iri": c} for n, c in
        (("Zorvix", PROD), ("Quillon", PROD), ("Kelvar spring", PART),
         ("Tamsin gear", PART), ("Brask valve", PART))]


def _claim(s, o, ev):
    return {"subject": s, "predicate_iri": HAS, "object": o, "evidence": ev}


class Router:
    def __init__(self, replies, evidence_context=None):
        self.replies, self.ctx = replies, evidence_context

    def task_spec(self, task):
        return {"evidence_context": self.ctx} if task == "relationship_extract" and self.ctx else {}

    async def chat(self, task, *, system, user, **kw):
        return SimpleNamespace(text=json.dumps(self.replies[task].pop(0)))


def _run(monkeypatch, claims, ctx):
    @contextlib.asynccontextmanager
    async def _scope():
        yield None

    async def _menu(session, iris):
        return MENU, {HAS: (PROD, PART)}, {PROD: {PROD}, PART: {PART}}

    monkeypatch.setattr(dee, "session_scope", _scope)
    monkeypatch.setattr(dee, "_candidate_predicates", _menu)
    drops = {k: 0 for k in ("unresolved", "bad_predicate", "domain_range", "self_loop",
             "no_evidence", "overlong_evidence", "one_sided_evidence", "unsupported",
             "reversed", "no_relation_phrase")}
    repairs = {"direction_swapped": 0, "rescued": 0, "predicate_recovered": 0,
               "type_swapped": 0}
    router = Router({"relationship_extract": [{"relationships": claims}]}, ctx)
    rels = asyncio.run(dee._relationships_for_chunk(
        router, TEXT, KEPT, {PROD: "Product", PART: "Part"}, "chunk#1",
        rel_drops=drops, rel_repairs=repairs, pass_stats={}, orphan_flags=[],
        gap_pass=False, orphan_check=False, verify=False))
    return rels, drops, repairs


BULLET = "- **Components:** Kelvar spring, Tamsin gear."


def test_heading_context_finds_document_line_and_nearest_heading():
    ctx = dee._heading_context(TEXT, "Brask valve.")
    assert "[Document: Zorvix" in ctx and "Quillon Widget Overview" in ctx
    assert "Zorvix Widget Overview" not in ctx  # only the NEAREST heading
    assert dee._heading_context(TEXT, "text that is not in the chunk") == ""


def test_without_flag_the_gate_is_unchanged(monkeypatch):
    rels, drops, _ = _run(monkeypatch, [_claim("Zorvix", "Kelvar spring", BULLET)], None)
    assert rels == [] and drops["one_sided_evidence"] == 1


def test_with_flag_an_end_named_in_the_heading_counts(monkeypatch):
    rels, drops, repairs = _run(monkeypatch, [
        _claim("Zorvix", "Kelvar spring", BULLET),
        _claim("Zorvix", "Tamsin gear", BULLET),
    ], "heading")
    assert [(r["subject"], r["object"]) for r in rels] == [
        ("Zorvix", "Kelvar spring"), ("Zorvix", "Tamsin gear")]
    assert drops["one_sided_evidence"] == 0 and repairs["heading_context"] == 2
    assert rels[0]["evidence"] == BULLET  # evidence stays the verbatim quote


def test_with_flag_the_section_heading_and_the_document_line_both_count(monkeypatch):
    # Nearest heading above the quote names Quillon -> accepted.
    rels, _, _ = _run(monkeypatch, [
        _claim("Quillon", "Brask valve", "- **Components:** Brask valve."),
    ], "heading")
    assert [(r["subject"], r["object"]) for r in rels] == [("Quillon", "Brask valve")]
    # The [Document: ...] line names Zorvix: also passes the gate; the
    # relationship verifier (sees the whole chunk) is what rejects it.
    rels, _, _ = _run(monkeypatch, [
        _claim("Zorvix", "Brask valve", "- **Components:** Brask valve."),
    ], "heading")
    assert len(rels) == 1


def test_with_flag_an_end_named_nowhere_is_still_dropped(monkeypatch):
    rels, drops, _ = _run(monkeypatch, [_claim("Quillon", "Kelvar spring", BULLET)], "heading")
    assert rels == [] and drops["one_sided_evidence"] == 1


def test_only_the_deepinfra_preset_turns_heading_context_on():
    import pathlib

    import yaml

    cfg = pathlib.Path(__file__).resolve().parents[3] / "config"
    for p in sorted(cfg.glob("models*.example.yaml")):
        doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        spec = (doc.get("tasks") or doc).get("relationship_extract") or {}
        want = "heading" if p.name == "models.deepinfra.example.yaml" else None
        assert spec.get("evidence_context") == want, p.name


def test_rescued_claim_carries_its_heading_and_the_verifier_sees_it(monkeypatch):
    from backend.app.services.prompts_qwen import qwen_relationship_verify

    seen = {}

    class VRouter(Router):
        def task_spec(self, task):
            if task == "relationship_verify":
                return {"prompt_set": "qwen"}
            return super().task_spec(task)

        async def chat(self, task, *, system, user, **kw):
            if task == "relationship_verify":
                seen["system"], seen["user"] = system, user
                return SimpleNamespace(text=json.dumps(
                    {"verdicts": [{"index": 0, "verdict": "supported"},
                                  {"index": 1, "verdict": "supported"}]}))
            return await super().chat(task, system=system, user=user, **kw)

    @contextlib.asynccontextmanager
    async def _scope():
        yield None

    async def _menu(session, iris):
        return MENU, {HAS: (PROD, PART)}, {PROD: {PROD}, PART: {PART}}

    monkeypatch.setattr(dee, "session_scope", _scope)
    monkeypatch.setattr(dee, "_candidate_predicates", _menu)
    router = VRouter({"relationship_extract": [{"relationships": [
        _claim("Zorvix", "Kelvar spring", BULLET),
        _claim("Quillon", "Brask valve", "**Quillon Widget Overview**\n- **Components:** Brask valve."),
    ]}]}, "heading")
    drops = {k: 0 for k in ("unresolved", "bad_predicate", "domain_range", "self_loop",
             "no_evidence", "overlong_evidence", "one_sided_evidence", "unsupported",
             "reversed", "no_relation_phrase")}
    rels = asyncio.run(dee._relationships_for_chunk(
        router, TEXT, KEPT, {PROD: "Product", PART: "Part"}, "chunk#1",
        rel_drops=drops, rel_repairs={}, pass_stats={}, orphan_flags=[],
        gap_pass=False, orphan_check=False, verify=True))
    assert len(rels) == 2
    assert "Zorvix Widget Overview" in rels[0]["evidence_context"]
    assert "evidence_context" not in rels[1]  # quote named both ends itself
    assert '[SECTION: [Document: Zorvix' in seen["user"]
    assert seen["user"].count("[SECTION:") == 1
    assert "SECTION HEADINGS" in seen["system"]
    # Claims without a context render exactly as in the shared prompt.
    from backend.app.services.prompts import relationship_verify
    plain = [{"subject": "A", "object": "B", "predicate_label": "p", "evidence": "A p B"}]
    assert qwen_relationship_verify("A p B", plain)[1] == relationship_verify("A p B", plain)[1]


def test_only_the_deepinfra_preset_uses_the_qwen_verify_prompt():
    import pathlib

    import yaml

    cfg = pathlib.Path(__file__).resolve().parents[3] / "config"
    for p in sorted(cfg.glob("models*.example.yaml")):
        doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        spec = (doc.get("tasks") or doc).get("relationship_verify") or {}
        want = "qwen" if p.name == "models.deepinfra.example.yaml" else None
        assert spec.get("prompt_set") == want, p.name
