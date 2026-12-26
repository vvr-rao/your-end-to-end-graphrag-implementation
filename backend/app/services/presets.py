"""The model presets in plain words, for the first visit and Settings.

The keys each preset needs are read from its models file (services/key_check.py),
not written here, so a changed preset cannot list the wrong keys. Cost and speed
are relative, from the measured runs noted beside each.
"""
from __future__ import annotations

from typing import Any

import yaml

from backend.app.services import key_check, ui_settings

DESCRIPTIONS: dict[str, dict[str, Any]] = {
    "groq-openai": {
        "title": "OpenAI, with Groq for one step",
        "text": "Every step runs on OpenAI except sorting document passages into ontology branches, which runs on "
                "Groq. No GPU is rented.",
        "cost": "Low: the reference cost.", "speed": "Fast.", "gpu": False,
    },
    "openai": {
        "title": "OpenAI only",
        "text": "Every step runs on OpenAI, so one key is enough. No GPU is rented.",
        "cost": "Low: about the same as OpenAI with Groq.", "speed": "Fast.", "gpu": False,
    },
    "anthropic": {
        "title": "Anthropic Claude (OpenAI for embeddings)",
        # Measured 2026-12-04 on the 36-question pharma test: $10.33 vs OpenAI $5.55.
        "text": "Every step runs on Claude models. Anthropic has no embeddings, so the passages' vectors are made by "
                "OpenAI, and an OpenAI key is needed too. No GPU is rented.",
        "cost": "Higher: questions cost about twice as much as with OpenAI in our tests.", "speed": "Fast.",
        "gpu": False,
    },
    "deepinfra": {
        "title": "Open models on DeepInfra (Qwen, DeepSeek), with a rented GPU",
        # Measured 2026-12-06: the GPU took 15-17 min to start; questions cost ~$0.35 vs OpenAI $5.55.
        "text": "Building the graph runs Qwen3.8-27B on a GPU rented for the run (DeepInfra, or Modal when DeepInfra "
                "has none), asked for your approval before it is rented. Questions and some steps run on DeepInfra's "
                "shared models, paid per token.",
        "cost": "Questions: much cheaper than OpenAI. Building: billed per GPU hour while the GPU is rented.",
        "speed": "Slower to start: a rented GPU takes about 15 minutes to be ready.", "gpu": True,
    },
    "configured": {
        "title": "Your own models file",
        "text": "config/models.yaml as it is (the OpenAI with Groq preset when there is none). For a setup made "
                "by hand.",
        "cost": "Depends on the file.", "speed": "Depends on the file.", "gpu": None,
    },
}


def _models_of(name: str) -> dict[str, Any]:
    from backend.app.core.config import config_file, models_config_path

    path = ui_settings.preset_file(name) or config_file(models_config_path())
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}


def keys_of(models_config: dict[str, Any]) -> list[str]:
    """The .env names of the keys a models file needs."""
    return [key_check.PROVIDERS[p]["env"] for p in sorted(key_check.needs(models_config)) if p in key_check.PROVIDERS]


def describe() -> list[dict[str, Any]]:
    out = []
    for name in ui_settings._presets():
        about = DESCRIPTIONS.get(name, {"title": name, "text": "", "cost": "", "speed": "", "gpu": None})
        models = _models_of(name)
        extra = ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"] if about.get("gpu") else []
        out.append({"name": name, **about, "keys": keys_of(models),
                    "optional_keys": extra,  # Modal: only when DeepInfra has no GPU to rent
                    "providers": sorted(key_check.PROVIDERS[p]["name"] for p in key_check.needs(models)
                                        if p in key_check.PROVIDERS)})
    return out
