"""DeepInfra mode: Modal fallback for the dedicated GPU (no network, no Modal SDK)."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from backend.app.services import deepinfra_dedicated
from backend.app.services.llm_router import ModalProvider, context_window_for

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import _dedicated
import deepinfra_deploy as deploy
import gpu_provision
import modal_gpu

PRESET = Path(__file__).resolve().parents[3] / "config" / "models.deepinfra.example.yaml"


# --------------------------------------------------------------------------- #
# DeepInfra refusal is detected, nothing is left running
# --------------------------------------------------------------------------- #

def _sizing(tmp_path: Path) -> Path:
    def entry(gpu, cp):
        return {"option": {"gpu": gpu, "num_gpus": 2, "instances": 1, "repo": "Qwen/Qwen3.8-27B-FP8",
                           "usd_hr": 5.0, "label": f"2x {gpu}"},
                "estimate": {"hours": 1, "usd": 5}, "concurrency": {"class_proposal": cp}, "max_batch_size": cp}
    sp = tmp_path / "sizing.json"
    sp.write_text(json.dumps({**entry("B200-180GB", 96), "fallbacks": [entry("H200-141GB", 48)]}))
    return sp


def test_deployments_disabled_503_exits_4_without_trying_the_rest(tmp_path, monkeypatch) -> None:
    posts = []

    def fake_call(method, path, body=None):
        if method == "POST":
            posts.append(body["gpu"])
            raise deploy.DeployHTTPError(method, path, 503,
                                         '{"detail":"New custom LLM deployments are temporarily disabled"}')
        return {}

    monkeypatch.setattr(deploy, "_call", fake_call)
    led = tmp_path / "l.jsonl"
    rc = deploy.main(["create", "--from-sizing", str(_sizing(tmp_path)), "--yes", "--skip-availability", "--ledger", str(led)])
    assert rc == deploy.EXIT_DISABLED == 4
    assert posts == ["B200-180GB"]          # a platform-wide refusal: no point walking the chain
    assert not led.exists()                 # nothing created, nothing billed


def test_no_capacity_anywhere_exits_3(tmp_path, monkeypatch) -> None:
    def fake_call(method, path, body=None):
        raise deploy.DeployHTTPError(method, path, 409, '{"error":"GPU is currently unavailable"}')

    monkeypatch.setattr(deploy, "_call", fake_call)
    rc = deploy.main(["create", "--from-sizing", str(_sizing(tmp_path)), "--yes", "--skip-availability",
                      "--ledger", str(tmp_path / "l.jsonl")])
    assert rc == deploy.EXIT_NO_CAPACITY == 3


def test_other_http_errors_still_stop(tmp_path, monkeypatch) -> None:
    def fake_call(method, path, body=None):
        raise deploy.DeployHTTPError(method, path, 422, '{"detail":"bad gpu enum"}')

    monkeypatch.setattr(deploy, "_call", fake_call)
    with pytest.raises(deploy.DeployHTTPError):
        deploy.main(["create", "--from-sizing", str(_sizing(tmp_path)), "--yes", "--skip-availability",
                     "--ledger", str(tmp_path / "l.jsonl")])


def test_wont_start_is_terminal() -> None:
    assert deploy.wait_until_running("d", 10, state=lambda d: ("wont-start", "x"),
                                     sleep=lambda s: None) == ("wont-start", "x")


@pytest.mark.parametrize("rc,choice", [(0, "deepinfra"), (3, "modal"), (4, "modal"), (1, "stop"), (2, "stop")])
def test_fallback_only_on_refusal(rc, choice) -> None:
    assert gpu_provision.decide(rc) == choice


def test_provision_falls_back_to_modal(tmp_path, monkeypatch) -> None:
    ran = []

    def fake_run(script, args):
        ran.append((script, args[0]))
        return 4 if script == "deepinfra_deploy.py" else 0

    monkeypatch.setattr(gpu_provision, "_run", fake_run)
    rc = gpu_provision.up(["--from-sizing", str(_sizing(tmp_path)), "--yes"])
    assert rc == 0
    assert ran == [("deepinfra_deploy.py", "create"), ("modal_gpu.py", "up")]


def test_provision_does_not_fall_back_on_other_errors(tmp_path, monkeypatch) -> None:
    ran = []
    monkeypatch.setattr(gpu_provision, "_run", lambda s, a: ran.append(s) or 1)
    assert gpu_provision.up(["--from-sizing", str(_sizing(tmp_path)), "--yes"]) == 1
    assert ran == ["deepinfra_deploy.py"]


def test_deepinfra_model_id_uses_the_deploy_id() -> None:
    assert gpu_provision.deepinfra_model_id({"active": {"deploy_id": "abc"}}) == "deploy_id:abc"
    assert gpu_provision.deepinfra_model_id({"active": {"backend": "modal", "deploy_id": "modal:x"}}) is None


def test_modal_reuses_the_sized_single_instance_option(tmp_path) -> None:
    sz = json.loads(_sizing(tmp_path).read_text())
    assert modal_gpu.sized_option(sz, "H200", 2)["max_batch_size"] == 48
    assert modal_gpu.sized_option(sz, "H100", 2) is None
    assert modal_gpu.sized_option(None, "H200", 2) is None


# --------------------------------------------------------------------------- #
# Preset rendering: only the dedicated tasks move
# --------------------------------------------------------------------------- #

def test_modal_render_moves_exactly_the_dedicated_tasks() -> None:
    text = PRESET.read_text(encoding="utf-8")
    before = yaml.safe_load(text)["tasks"]
    after = yaml.safe_load(_dedicated.render(text, backend="modal", flash=None))["tasks"]
    dedicated = {t for t, v in before.items() if v.get("model") == _dedicated.PLACEHOLDER}
    assert {"class_proposal", "entity_extract", "table_profile", "table_verify", "alias_judge"} <= dedicated
    for t, v in after.items():
        if t in dedicated:
            assert (v["provider"], v["model"]) == ("modal", _dedicated.MODAL_SERVED_MODEL), t
        else:
            assert v == before[t], t        # retrieval, judges, embeddings, vision untouched
    assert after["alias_judge"]["fallback_model"] == "Qwen/Qwen3.8-27B"
    assert after["alias_judge"]["fallback_provider"] == "deepinfra"
    assert after["table_query_select"]["provider"] == "deepinfra"


def test_deepinfra_render_is_the_old_substitution() -> None:
    text = PRESET.read_text(encoding="utf-8")
    assert _dedicated.render(text, backend="deepinfra", flash="me/x") == text.replace(_dedicated.PLACEHOLDER, "me/x")
    assert _dedicated.render(text, backend="deepinfra", flash=None) == text
    with pytest.raises(ValueError):
        _dedicated.render(text, backend="aws", flash=None)


def test_rendered_modal_preset_loads_in_the_router(monkeypatch, tmp_path) -> None:
    """thinking/stream/etc. validation accepts provider modal."""
    from backend.app.services import llm_router

    out = tmp_path / "models.yaml"
    out.write_text(_dedicated.render(PRESET.read_text(encoding="utf-8"), backend="modal", flash=None),
                   encoding="utf-8")
    monkeypatch.setenv("MODELS_CONFIG_PATH", str(out))
    from backend.app.core.config import get_settings

    settings = get_settings().model_copy(update={
        "deepinfra_api_key": "k", "modal_llm_base_url": "https://x.modal.host/v1", "modal_llm_api_key": "k2"})
    router = llm_router.LLMRouter(settings=settings)
    assert isinstance(router._providers["modal"], ModalProvider)
    assert router.task_spec("class_proposal")["provider"] == "modal"


def test_select_llm_mode_renders_modal_backend(tmp_path, monkeypatch) -> None:
    import select_llm_mode as sel

    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "models.deepinfra.example.yaml").write_text(
        "tasks:\n  a:\n    provider: deepinfra\n    model: __DEEPINFRA_FLASH_MODEL__\n")
    monkeypatch.setattr(sel, "ROOT", tmp_path)
    vals = {"DEDICATED_BACKEND": "modal", "MODAL_LLM_BASE_URL": "https://x/v1"}
    monkeypatch.setattr(sel, "env_value_nonsecret", lambda k: vals.get(k))
    monkeypatch.setattr(sel, "env_present", lambda k: k != "DEEPINFRA_FLASH_MODEL")
    monkeypatch.setattr(sel.build_state, "record_step", lambda *a, **k: None)
    assert sel.main(["deepinfra"]) == 0      # no DEEPINFRA_FLASH_MODEL needed on Modal
    doc = yaml.safe_load((tmp_path / "config" / "models.yaml").read_text(encoding="utf-8"))
    assert doc["tasks"]["a"] == {"provider": "modal", "model": "modal/qwen27b"}


# --------------------------------------------------------------------------- #
# Router + status
# --------------------------------------------------------------------------- #

class _FakeCompletions:
    def __init__(self, content: str) -> None:
        self.kwargs: dict | None = None
        self._content = content

    async def create(self, **kwargs):
        self.kwargs = kwargs
        usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=100, prompt_tokens_details=None)
        msg = SimpleNamespace(content=self._content)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)


def test_modal_provider_cleans_like_deepinfra_and_costs_zero() -> None:
    p = ModalProvider(api_key="k", base_url="https://x.modal.host/v1")
    assert str(p._client.base_url).startswith("https://x.modal.host/v1")
    fake = _FakeCompletions('<think>hm</think>```json\n{"a": 1}\n```')
    p._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))  # type: ignore[assignment]
    res = asyncio.run(p.chat(system="s", user="u", model="modal/qwen27b", temperature=0.0,
                             max_tokens=100, timeout=10, response_format="json_object"))
    assert res.text == '{"a": 1}' and res.provider == "modal" and res.cost_usd == 0
    assert fake.kwargs["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_dedicated_27b_ids_get_the_real_context_window() -> None:
    assert context_window_for("modal/qwen27b") == 262_144
    assert context_window_for("someone/qwen27b-h200-12061200") == 262_144
    assert context_window_for("someone/other-model") == 128_000


def test_status_of_a_modal_model_asks_the_vllm_server(monkeypatch) -> None:
    monkeypatch.setattr(deepinfra_dedicated, "modal_status", lambda timeout=20.0: "running")
    assert deepinfra_dedicated.dedicated_status("modal/qwen27b") == "running"


def test_alias_judge_fallback_goes_to_deepinfra(monkeypatch) -> None:
    from backend.app.services import alias_judge as aj

    seen = []

    class R:
        async def chat(self, task, *, system, user, model=None, provider_override=None):
            seen.append((model, provider_override))
            return SimpleNamespace(text='{"same": [0], "different": []}')

    spec = {"model": "modal/qwen27b", "fallback_model": "Qwen/Qwen3.8-27B",
            "fallback_provider": "deepinfra", "pairs_per_call": 5}
    items = [{"a": "x", "b": "y", "context": ""}]
    asyncio.run(aj.judge_batches(R(), spec, items, model="Qwen/Qwen3.8-27B", log=lambda m: None))
    asyncio.run(aj.judge_batches(R(), spec, items, model="modal/qwen27b", log=lambda m: None))
    assert seen == [("Qwen/Qwen3.8-27B", "deepinfra"), ("modal/qwen27b", None)]


# --------------------------------------------------------------------------- #
# Qwen-only wide-table capabilities prompt (shared prompt unchanged)
# --------------------------------------------------------------------------- #

def test_qwen_capabilities_prompt_extends_the_shared_one() -> None:
    from backend.app.services.prompts import table_profile_capabilities
    from backend.app.services.prompts_qwen import qwen_table_profile_capabilities

    args = ({"table": "t"}, [{"name": "a"}], {}, [{"id": "cand_x"}, {"id": "cand_y"}], [])
    s0, u0 = table_profile_capabilities(*args)
    s1, u1 = qwen_table_profile_capabilities(*args)
    assert s1 == s0 and u1.startswith(u0)
    assert "cand_x, cand_y" in u1 and u1.rstrip().endswith('{"capabilities": [{"id":')


def test_wide_profile_picks_the_prompt_by_prompt_set() -> None:
    from backend.app.services.structured import wide_profile

    class R:
        def __init__(self, ps):
            self.ps = ps

        def task_spec(self, task):
            return {"prompt_set": self.ps} if self.ps else {}

    assert wide_profile._prompt_set(R("qwen")) == "qwen"
    assert wide_profile._prompt_set(R(None)) is None
    assert wide_profile._prompt_set(object()) is None


# --------------------------------------------------------------------------- #
# DeepInfra availability pre-check (free) before any billed create
# --------------------------------------------------------------------------- #

def test_nothing_available_exits_3_without_a_create(tmp_path, monkeypatch) -> None:
    calls = []

    def fake_call(method, path, body=None):
        calls.append((method, path))
        if path.startswith("/deploy/llm/gpu_availability"):
            return {"gpus": [{"gpu_config": "2xH200-141GB", "usd_per_hour": 6.98, "available": False}]}
        raise AssertionError("no create may be attempted")

    monkeypatch.setattr(deploy, "_call", fake_call)
    rc = deploy.main(["create", "--from-sizing", str(_sizing(tmp_path)), "--yes",
                      "--ledger", str(tmp_path / "l.jsonl")])
    assert rc == deploy.EXIT_NO_CAPACITY
    assert calls == [("GET", "/deploy/llm/gpu_availability?base_model=Qwen%2FQwen3.8-27B")]


def test_only_available_configs_are_tried_at_their_live_price(tmp_path, monkeypatch) -> None:
    posts = []

    def fake_call(method, path, body=None):
        if method == "GET" and "gpu_availability" in path:
            return {"gpus": [{"gpu_config": "2xB200-180GB", "usd_per_hour": 9.78, "available": False},
                             {"gpu_config": "2xH200-141GB", "usd_per_hour": 6.98, "available": True}]}
        if method == "POST":
            posts.append(body)
            return {"deploy_id": "d1"}
        return {}

    monkeypatch.setattr(deploy, "_call", fake_call)
    monkeypatch.setattr(deploy, "wait_until_running", lambda did, minutes: ("running", ""))
    led = tmp_path / "l.jsonl"
    rc = deploy.main(["create", "--from-sizing", str(_sizing(tmp_path)), "--yes", "--ledger", str(led)])
    assert rc == 0
    assert [p["gpu"] for p in posts] == ["H200-141GB"]
    assert posts[0]["base_model"] == "Qwen/Qwen3.8-27B" and "hf" not in posts[0]
    assert json.loads(led.read_text().splitlines()[0])["usd_hr"] == 6.98


def test_filter_available_reprices_per_instance() -> None:
    c = {"option": {"gpu": "H200-141GB", "num_gpus": 2, "instances": 2, "usd_hr": 10.76, "label": "x"}}
    keep, skipped = deploy.filter_available([c], {"2xH200-141GB": {"available": True, "usd_per_hour": 6.98}})
    assert keep[0]["option"]["usd_hr"] == 13.96 and skipped == []
    keep, skipped = deploy.filter_available([c], {})
    assert keep == [] and skipped == ["x"]
