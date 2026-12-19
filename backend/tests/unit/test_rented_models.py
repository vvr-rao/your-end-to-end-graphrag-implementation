"""Saved results are shared between rentals only when the running server
confirmed the exact weights YEGI asked for."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from backend.app.services import evaluated_summarizer, pipeline_llm, rented_models

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
MODEL = "modal/qwen27b"
HUB = "/root/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B"
FP8, FP8_NEW, BF16 = f"{HUB}-FP8/snapshots/{'a' * 40}", f"{HUB}-FP8/snapshots/{'b' * 40}", f"{HUB}/snapshots/{'a' * 40}"


@pytest.fixture(autouse=True)
def _record(monkeypatch, tmp_path):
    monkeypatch.setattr(rented_models, "RECORD", tmp_path / "rented.json")


def _keys(model: str = MODEL) -> tuple[str, ...]:
    return (evaluated_summarizer._cache_key("t", model, 3, 100, 10), pipeline_llm._doc_summary_cache_key("t", model),
            pipeline_llm._classification_audit_cache_key([], model))


def _rent(rental: str, requested=FP8, reported=FP8) -> tuple[str, ...]:
    rented_models.record_rental(MODEL, rental=rental, requested=requested, reported=reported)
    return _keys()


def test_confirmed_rentals_of_the_same_weights_share_results() -> None:
    assert _rent("modal:1") == _rent("modal:2")
    assert rented_models.cache_identity(MODEL) == f"Qwen/Qwen3.8-27B-FP8@{'a' * 40}"


@pytest.mark.parametrize("other", [FP8_NEW, BF16])
def test_other_weights_never_share(other) -> None:
    for a, b in zip(_rent("modal:1"), _rent("modal:2", other, other), strict=True):
        assert a != b


@pytest.mark.parametrize(("requested", "reported"), [
    (FP8, None), (FP8, MODEL), (FP8, BF16), (FP8, FP8_NEW), ("Qwen/Qwen3.8-27B-FP8", "Qwen/Qwen3.8-27B-FP8"), (None, FP8)])
def test_unconfirmed_weights_are_reused_during_that_rental_only(requested, reported) -> None:
    first = _rent("modal:1", requested, reported)
    assert _keys() == first  # after a restart
    for a, b in zip(first, _rent("modal:2", requested, reported), strict=True):
        assert a != b


def test_hosted_models_are_not_affected_by_a_rental() -> None:
    models = ["gpt-6-luna", "claude-sonnet-5-5", "llama-3.3-70b-versatile", "Qwen/Qwen3.8-27B", "deploy_id:abc"]
    before = [_keys(m) for m in models]
    _rent("modal:1")
    assert [_keys(m) for m in models] == before


def test_an_unreadable_record_stops_instead_of_guessing() -> None:
    rented_models.RECORD.write_text("{", encoding="utf-8")
    with pytest.raises(RuntimeError, match="cannot be read"):
        _keys()
    assert _rent("modal:1")  # a new rental replaces it


def test_the_weights_are_read_from_the_running_server(monkeypatch) -> None:
    import _dedicated
    import modal_gpu

    reply = {"data": [{"id": "other", "root": "x"}, {"id": MODEL, "root": FP8}]}
    monkeypatch.setattr(modal_gpu.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(json.dumps(reply).encode()))
    assert modal_gpu.reported_weights("https://x/v1", "k", MODEL) == FP8
    assert modal_gpu.reported_weights("https://x/v1", "k", "absent") is None
    assert modal_gpu.SERVED == _dedicated.MODAL_SERVED_MODEL

    def down(*_a, **_k):
        raise OSError("gone")

    monkeypatch.setattr(modal_gpu.urllib.request, "urlopen", down)
    assert modal_gpu.reported_weights("https://x/v1", "k", MODEL) is None
