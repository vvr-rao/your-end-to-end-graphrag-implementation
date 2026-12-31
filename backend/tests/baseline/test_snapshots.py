"""What users and other programs rely on, as it is today: presets, cache keys,
CLI flags, REST routes and MCP tools. A change here must be deliberate."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import re
from pathlib import Path

import pytest
import yaml

from backend.tests.baseline.support import DATA, ROOT, check_snapshot

PRESETS = ["models.example.yaml", "models.openai.example.yaml", "models.anthropic.example.yaml",
           "models.groq.example.yaml"]


def _dedicated():
    spec = importlib.util.spec_from_file_location("_dedicated", ROOT / "scripts" / "_dedicated.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _preset_text(name: str) -> str:
    return (ROOT / "config" / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("name", PRESETS)
def test_preset(name: str) -> None:
    check_snapshot("preset_" + name.split(".")[1].replace("example", "default"), yaml.safe_load(_preset_text(name)))


@pytest.mark.parametrize("backend", ["deepinfra", "modal"])
def test_preset_deepinfra_resolved(backend: str) -> None:
    """The DeepInfra preset after the rented model's name is filled in."""
    text = _dedicated().render(_preset_text("models.deepinfra.example.yaml"), backend=backend, flash="user/rental-1")
    check_snapshot(f"preset_deepinfra_on_{backend}", yaml.safe_load(text))


def test_cache_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cache keys for fixed inputs. A changed key makes every user pay again for
    saved work, so OpenAI, Anthropic, Groq and serverless keys must not move."""
    from backend.app.services import corpus_selection, evaluated_summarizer, pipeline_llm, table_cache
    from backend.app.services import source_class_relations as scr
    from backend.app.services import table_ontology_mining as tom
    from backend.app.services.structured import cache as structured_cache
    from backend.app.services.structured import wide_profile

    class _Src:
        file_sha = "f" * 64

    models = {"openai": "gpt-6-luna", "anthropic": "claude-haiku-5-5", "groq": "llama-3.3-70b-versatile",
              "serverless": "Qwen/Qwen3.8-27B", "rental_1": "user/rental-1", "rental_2": "user/rental-2",
              "modal": "modal/qwen27b"}
    text, items = "Cached text é", [{"iri": "x#A", "label": "A"}]
    keys: dict[str, object] = {}
    for who, m in models.items():
        keys[who] = {
            "evaluated_summary": evaluated_summarizer._cache_key(text, m, 3, 12000, 1200),
            "single_pass_summary": pipeline_llm._doc_summary_cache_key(text, m),
            "classification_audit": pipeline_llm._classification_audit_cache_key(items, m),
            "source_class_decision": scr._decision_cache_path(m, "rule", {"a": 1, "b": 2}).name,
            "wide_table_checkpoint": wide_profile._fingerprint(_Src, m, 40),
        }
    keys["corpus_profile"] = corpus_selection._profile_cache_key(text, "text-embedding-3-small", 8000)
    keys["source_class_vectors"] = scr._vector_cache_path("text-embedding-3-small", ["a", "b"]).name
    keys["table_metadata"] = structured_cache.table_key("f" * 64)
    keys["table_lookups"] = structured_cache.lookups_key(["b", "a"])
    keys["table_grouping"] = tom._grouping_cache_key("table-1")
    for who, name in {"default": PRESETS[0], "anthropic": PRESETS[2], "deepinfra": "models.deepinfra.example.yaml"}.items():
        tasks = yaml.safe_load(_preset_text(name))["tasks"]
        crop = tasks.get("table_extract_vision") or {}
        page = tasks.get("table_extract_page_vision") or crop
        tag = "|".join(f"{(t.get('provider') or 'openai').lower()}:{t.get('model') or ''}" for t in (crop, page))
        monkeypatch.setattr(table_cache, "vision_models_tag", lambda tag=tag: tag)
        keys[f"pdf_tables_{who}"] = table_cache.doc_cache_key(b"pdf bytes")
    check_snapshot("cache_keys", keys)


def _parser_tree(p: argparse.ArgumentParser) -> dict:
    out: dict[str, object] = {}
    for a in p._actions:
        if isinstance(a, argparse._SubParsersAction):
            out["commands"] = {n: _parser_tree(sp) for n, sp in a.choices.items()}
        elif not isinstance(a, argparse._HelpAction):
            default = str(a.default).replace(str(ROOT), "<root>").replace("\\", "/")
            out["/".join(a.option_strings) or a.dest] = {
                "action": type(a).__name__.strip("_"), "required": a.required, "nargs": str(a.nargs),
                "default": default, "choices": [str(c) for c in a.choices] if a.choices else None}
    return out


def test_cli_flags() -> None:
    from backend.app.cli.main import build_parser

    check_snapshot("cli_flags", _parser_tree(build_parser()))


def test_mcp_tools_and_rest_routes() -> None:
    from backend.app.main import app, mcp

    tools = {t.name: {"description": t.description, "input": t.inputSchema} for t in mcp.tools}
    check_snapshot("mcp_tools", {
        n: {"parameters": sorted(t["input"].get("properties", {})), "required": sorted(t["input"].get("required", [])),
            "description_sha": hashlib.sha256((t["description"] or "").encode()).hexdigest()[:16]}
        for n, t in tools.items()})
    routes = sorted(f"{m.upper()} {path} -> {op.get('operationId')}"
                    for path, ops in app.openapi()["paths"].items() for m, op in ops.items())
    check_snapshot("rest_routes", routes)


def test_unreadable_and_unsupported_files_are_skipped() -> None:
    from backend.app.services.document_io import load_documents

    assert [d.path.name for d in load_documents(DATA / "pdfs")] == ["enrollment_table.pdf", "follow_up.pdf"]
    assert list(load_documents(DATA / "bad")) == []


def test_csv_profiles() -> None:
    from backend.app.services.structured.discovery import discover_tables
    from backend.app.services.structured.profiling import profile_table

    check_snapshot("csv_profiles", {s.table_name: profile_table(s).to_dict() for s in discover_tables(DATA / "tables").tables})


def _skill_code(text: str) -> list[str]:
    """The commands of a skill: lines of fenced blocks and inline `code` spans."""
    out, fenced = [], False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            fenced = not fenced
            continue
        out += [line] if fenced else re.findall(r"`([^`]+)`", line)
    return out


def test_every_flag_named_in_a_skill_exists() -> None:
    """Skills are followed word for word, so a renamed command or flag breaks
    them: every `backend.app.cli <command>` and every `ingest <command>` (the
    INGESTION engine's, in any form: docker compose exec / run, uv) with its
    options must exist in the CLI."""
    from backend.app.cli.main import build_parser

    commands = _parser_tree(build_parser())["commands"]
    engine = commands["ingest"]["commands"]
    seen, engine_seen, missing = 0, 0, []

    def check(where: str, tree: dict, cmd: str, rest: str) -> None:
        known = {o for k in tree.get(cmd, {}) for o in k.split("/")}
        if cmd not in tree:
            missing.append(f"{where}: {cmd}")
        missing.extend(f"{where}: {cmd} {f}" for f in re.findall(r"(?<![\w-])--[a-z][a-z-]+", rest) if f not in known)

    for skill in sorted((ROOT / ".claude" / "skills").glob("*/SKILL.md")):
        text = skill.read_text(encoding="utf-8")
        for cmd, rest in re.findall(r"backend\.app\.cli ([a-z][a-z-]+)([^`\n#|]*)", text):
            if cmd != "ingest":  # checked below, against the engine's own commands
                seen += 1
                check(skill.parent.name, commands, cmd, rest)
        for line in _skill_code(text):
            for cmd, rest in re.findall(r"(?<![\w.-])ingest ([a-z][a-z-]+)([^`\n#|]*)", line):
                engine_seen += 1
                check(f"{skill.parent.name} (ingest)", engine, cmd, rest)
    assert engine_seen > 30, "the skills drive the engine with `ingest` commands"
    assert seen + engine_seen > 40
    assert not missing


def test_a_wrong_ingest_command_in_a_skill_is_caught(tmp_path: Path) -> None:
    """The check above finds a renamed command and a flag of another command."""
    from backend.app.cli.main import build_parser

    engine = _parser_tree(build_parser())["commands"]["ingest"]["commands"]
    lines = _skill_code("```\ndocker compose exec ingestion ingest strat --dry-run\n```\n"
                        "Then `ingest approve <run> --max-cost-usd 3`.")
    found = [m for line in lines for m in re.findall(r"(?<![\w.-])ingest ([a-z][a-z-]+)([^`\n#|]*)", line)]
    assert [c for c, _ in found] == ["strat", "approve"]
    assert "strat" not in engine
    assert "--max-cost-usd" not in {o for k in engine["approve"] for o in k.split("/")}
