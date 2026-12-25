"""M7d: the remaining Settings (budget warnings, step limits, the GPU wait during
a review, log level, models per task, keyword search and table limits) and a
GUIDED run's own values. No database: the control database is faked."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi import HTTPException

from backend.app.services import ui_settings

CONFIG = {"qa": {"keyword_search": True, "structured_max_rows": 50}, "concurrency": {"summarization": 8},
          "ingestion": {"warn_at": [0.5, 0.8], "gpu": {"review_idle_seconds": 300}}}
MODELS = {"tasks": {
    "class_proposal": {"provider": "openai", "model": "gpt-6.1-terra", "reasoning_effort": "none", "max_tokens": 32000},
    "entity_extract": {"provider": "openai", "model": "gpt-4o-mini", "timeout": 120},
    "embeddings": {"provider": "openai", "model": "text-embedding-3-small"},
    "relationship_extract": {"provider": "deepinfra", "model": "deepseek-ai/DeepSeek-V4.1-Flash",
                             "prompt_set": "deepseek"},
    "alias_judge": {"provider": "deepinfra", "model": "__DEEPINFRA_FLASH_MODEL__"},
    "table_extract_vision": {"provider": "deepinfra", "model": "Qwen/Qwen3-VL-235B-A22B-Instruct"},
}}


def _check(changes: dict[str, Any]) -> dict[str, Any]:
    return ui_settings.validate((ui_settings.INGESTION,), CONFIG, changes, MODELS)


def test_budget_warnings_and_step_limits_are_checked_and_normalised() -> None:
    assert _check({"ingestion.warn_at": "0.8, 0.5, 0.8"}) == {"ingestion.warn_at": [0.5, 0.8]}
    assert _check({"ingestion.warn_at": [1]}) == {"ingestion.warn_at": [1.0]}
    for bad in ("0, 0.5", "1.5", "a, b", "0.1,0.2,0.3,0.4,0.5,0.6", []):
        with pytest.raises(ValueError, match="Spending warnings"):
            _check({"ingestion.warn_at": bad})
    got = _check({"ingestion.stage_limits_usd": "register-documents=2, test: extract-entities=0.5"})
    assert got == {"ingestion.stage_limits_usd": {"register-documents": 2.0, "test: extract-entities": 0.5}}
    for bad, why in (("no-such-step=1", "not a step"), ("extract-entities", "step=USD"),
                     ("extract-entities=0", "0.01"), ("extract-entities=x", "number")):
        with pytest.raises(ValueError, match=why):
            _check({"ingestion.stage_limits_usd": bad})


def test_gpu_wait_and_log_level_reach_the_run_config() -> None:
    got = _check({"ingestion.gpu.review_idle_seconds": 0, "ingestion.log_level": "DEBUG"})
    config = ui_settings.effective_config(CONFIG, got)
    assert config["ingestion"]["gpu"]["review_idle_seconds"] == 0 and config["ingestion"]["log_level"] == "DEBUG"
    assert config["ingestion"]["warn_at"] == [0.5, 0.8]  # untouched values stay
    with pytest.raises(ValueError):
        _check({"ingestion.gpu.review_idle_seconds": 3601})
    with pytest.raises(ValueError):
        _check({"ingestion.log_level": "TRACE"})


def test_only_priced_models_of_the_same_provider_are_offered_per_task() -> None:
    keys = {s.key: s for s in ui_settings.catalogue((ui_settings.INGESTION,), CONFIG, MODELS)}
    assert "models.task.embeddings" not in keys  # the database is stamped with its embedding model
    assert "models.task.alias_judge" not in keys  # a rented GPU's model
    proposal = keys["models.task.class_proposal"].options
    assert "gpt-4.1-mini" in proposal and not any(m.startswith(("claude", "llama")) or "embedding" in m for m in proposal)
    assert all("-VL-" in m for m in keys["models.task.table_extract_vision"].options)
    assert not any("-VL-" in m for m in keys["models.task.relationship_extract"].options)
    with pytest.raises(ValueError):
        _check({"models.task.class_proposal": "claude-opus-5-5"})
    described = {d["key"]: d for d in ui_settings.describe((ui_settings.INGESTION,), CONFIG, {}, MODELS)}
    assert described["models.task.class_proposal"]["default"] == "gpt-6.1-terra"


def test_a_task_model_change_keeps_the_task_and_drops_what_the_new_model_refuses() -> None:
    text = yaml.safe_dump(MODELS, sort_keys=False)
    assert ui_settings.apply_task_models(text, {}) == (text, [])  # nothing chosen: byte for byte the same
    out, notes = ui_settings.apply_task_models(text, {"models.task.class_proposal": "gpt-4.1",
                                                      "models.task.relationship_extract": "zai-org/GLM-5.3"})
    tasks = yaml.safe_load(out)["tasks"]
    assert tasks["class_proposal"] == {"provider": "openai", "model": "gpt-4.1", "max_tokens": 32000}
    assert tasks["relationship_extract"] == {"provider": "deepinfra", "model": "zai-org/GLM-5.3"}
    assert tasks["entity_extract"] == MODELS["tasks"]["entity_extract"]
    assert notes == ["class_proposal: gpt-4.1", "relationship_extract: zai-org/GLM-5.3"]
    out, notes = ui_settings.apply_task_models(text, {"models.task.class_proposal": "gpt-6.2-sol"})
    assert yaml.safe_load(out)["tasks"]["class_proposal"]["reasoning_effort"] == "none"  # Sol takes it
    # A preset that runs the task on another provider: the choice is not used, and it says so.
    other = yaml.safe_dump({"tasks": {"class_proposal": {"provider": "anthropic", "model": "claude-sonnet-5-5"}}})
    out, notes = ui_settings.apply_task_models(other, {"models.task.class_proposal": "gpt-4.1"})
    assert yaml.safe_load(out)["tasks"]["class_proposal"]["model"] == "claude-sonnet-5-5"
    assert notes == ["class_proposal: gpt-4.1 not used: this preset runs the task on anthropic"]


class _Control:
    def __init__(self, stored: dict[str, Any]) -> None:
        self.stored = stored

    async def all(self, sql: str, **kw: Any) -> list[dict[str, Any]]:
        return [{"key": k, "value": v} for k, v in self.stored.items()] if "FROM settings" in sql else []

    async def close(self) -> None:
        pass


@pytest.fixture
def launch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import backend.app.ingestion.api as api

    stored = {"concurrency.summarization": 16, "ingestion.log_level": "INFO"}

    async def opened() -> _Control:
        return _Control(stored)

    monkeypatch.setattr(api.Control, "open", staticmethod(opened))
    monkeypatch.setattr(api, "_runs_dir", lambda: tmp_path)
    monkeypatch.setattr(api, "_base_config", lambda: CONFIG)
    monkeypatch.setattr(api, "_models_text", lambda _stored: yaml.safe_dump(MODELS, sort_keys=False))

    def go(mode: str, overrides: dict[str, Any]) -> tuple[dict, dict, dict]:
        env = asyncio.run(api._launch_files("t", mode, overrides))
        config = yaml.safe_load(Path(env["APP_CONFIG_PATH"]).read_text(encoding="utf-8"))
        models = yaml.safe_load(Path(env["MODELS_CONFIG_PATH"]).read_text(encoding="utf-8"))
        used = json.loads((tmp_path / "ui" / "t" / "settings-used.json").read_text(encoding="utf-8"))
        return config, models, used

    return go


def test_a_guided_run_uses_its_own_values_and_settings_stay(launch) -> None:
    config, models, used = launch("guided", {"concurrency.summarization": 4, "ingestion.log_level": None,
                                             "models.task.entity_extract": "gpt-4.1-mini"})
    assert config["concurrency"]["summarization"] == 4
    assert "log_level" not in config["ingestion"]  # null: this run uses the default, not the saved INFO
    assert models["tasks"]["entity_extract"]["model"] == "gpt-4.1-mini"
    assert used["this_run"]["concurrency.summarization"] == 4 and used["notes"] == ["entity_extract: gpt-4.1-mini"]
    config, models, used = launch("guided", {})  # the next run: the saved settings again
    assert config["concurrency"]["summarization"] == 16 and config["ingestion"]["log_level"] == "INFO"
    assert models["tasks"]["entity_extract"]["model"] == "gpt-4o-mini" and used["this_run"] == {}


def test_values_for_one_run_are_guided_only_and_checked(launch) -> None:
    with pytest.raises(HTTPException) as refused:
        launch("choose-for-me", {"concurrency.summarization": 4})
    assert refused.value.status_code == 400
    with pytest.raises(HTTPException) as bad:
        launch("guided", {"concurrency.summarization": 0, "no.such.key": 1})
    assert bad.value.status_code == 422 and "no.such.key" in bad.value.detail


def test_a_chat_request_sets_its_own_keyword_search_and_table_limits() -> None:
    from backend.app.services import retrieval

    before = (retrieval._qa_cfg("keyword_search", True), retrieval._qa_cfg("keyword_bridge", "config"))
    with retrieval.qa_request_values({"keyword_search": False, "structured_max_rows": 7, "keyword_bridge": None}):
        assert retrieval._qa_flag("keyword_search", True) is False
        assert retrieval._qa_cfg("structured_max_rows", 50) == 7
        assert retrieval._qa_cfg("keyword_bridge", "config") == before[1]  # null: the config value
    assert retrieval._qa_cfg("keyword_search", True) == before[0]

    async def answer(rows: int) -> int:  # two answers at once each see only their own values
        with retrieval.qa_request_values({"structured_max_rows": rows}):
            await asyncio.sleep(0.01)
            return retrieval._qa_cfg("structured_max_rows", 50)

    async def both() -> list[int]:
        return await asyncio.gather(answer(3), answer(9))

    assert asyncio.run(both()) == [3, 9]


def test_the_qa_route_passes_the_request_values_to_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.api import qa
    from backend.app.services import retrieval

    seen: dict[str, Any] = {}

    async def fake(question: str, **kw: Any) -> Any:
        seen.update(keyword=retrieval._qa_flag("keyword_search", True), tables=retrieval._qa_cfg("structured_max_tables", 3))
        raise RuntimeError("stop here")

    monkeypatch.setattr(qa, "retrieve_and_answer", fake)
    req = qa.QARequest(question="q", mode="simple_qa", keyword_search=False, structured_max_tables=2)
    with pytest.raises(RuntimeError):
        asyncio.run(qa.qa_ask(req))
    assert seen == {"keyword": False, "tables": 2}
    assert retrieval.QA_REQUEST.get() == {}


def test_log_level_is_set_only_when_a_run_asks(monkeypatch: pytest.MonkeyPatch) -> None:
    import logging

    from backend.app.cli import main

    calls: list[Any] = []
    monkeypatch.setattr(logging, "basicConfig", lambda **kw: calls.append(kw["level"]))
    monkeypatch.delenv("YEGI_LOG_LEVEL", raising=False)
    main._log_level_from_env()
    assert calls == []
    monkeypatch.setenv("YEGI_LOG_LEVEL", "debug")
    main._log_level_from_env()
    assert calls == [logging.DEBUG]
