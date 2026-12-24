"""The trade-off text behind the GUIDED choices in the web app comes from the
run-prune-expand skill (Steps 1e, 1f and 2). The sentences it copies must still
be in the skill, so a change to one shows up as a change to the other."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GUIDANCE = ROOT / "frontend" / "src" / "pages" / "ingest" / "guidance.ts"
SKILL = ROOT / ".claude" / "skills" / "run-prune-expand" / "SKILL.md"


def _copied() -> dict[str, list[str]]:
    text = GUIDANCE.read_text(encoding="utf-8").split("export const GUIDANCE", 1)[1]
    out: dict[str, list[str]] = {}
    for key, block in re.findall(r"\n  (\w+): \{(.*?)\n  \},", text, flags=re.S):
        lists = re.findall(r"skill: \[(.*?)\]", block, flags=re.S)
        assert len(lists) == 1, f"{key} has no `skill` list"
        out[key] = re.findall(r'"((?:[^"\\]|\\.)*)"', lists[0])
    return out


def test_every_choice_has_its_trade_offs() -> None:
    assert set(_copied()) == {"ontology_mode", "corpus", "pdf_tables", "financial"}
    page = (GUIDANCE.parent / "NewRunPage.tsx").read_text(encoding="utf-8")
    for key in _copied():
        assert f"GUIDANCE.{key}" in page, f"the {key} choice has no More link"


def test_the_copied_sentences_are_still_in_the_skill() -> None:
    skill = SKILL.read_text(encoding="utf-8")
    for key, sentences in _copied().items():
        assert sentences, key
        for s in sentences:
            assert s in skill, f"{key}: {s!r} is no longer in the run-prune-expand skill; update guidance.ts"
