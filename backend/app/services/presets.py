"""The model presets in plain words, for the first visit and Settings.

The keys each preset needs are read from its models file (services/key_check.py),
not written here, so a changed preset cannot list the wrong keys. Cost, speed and
the measured numbers come from the runs noted beside each.
"""
from __future__ import annotations

from typing import Any

import yaml

from backend.app.services import key_check, ui_settings

# Measured 2026-12-26 on examples/live-small (2 documents, 2 small tables, 3
# questions), each preset on an empty database and cache, on one account.
EXAMPLE = ("Measured on a 2-document example (examples/live-small: 2 documents, 2 small data tables, 3 test "
           "questions) on one account. A real corpus costs and takes more; the plan estimates it before a run.")
RECOMMENDED = "openai"

DESCRIPTIONS: dict[str, dict[str, Any]] = {
    "openai": {
        "title": "OpenAI only (recommended)",
        "text": "Every step runs on OpenAI, so one key is enough. No GPU is rented. The most accurate preset in "
                "our tests, and among the fastest.",
        "cost": "Low.", "speed": "Fast.", "gpu": False,
        "measured": {"usd": 0.61, "expand_seconds": 303, "test": "3 of 3"},
    },
    "groq-openai": {
        "title": "OpenAI, with Groq for two steps",
        "text": "OpenAI, except merging duplicate new classes and finding the links between data tables, which run "
                "on Groq's gpt-oss-120b: the only steps where Groq did as well as OpenAI for less. No GPU is rented.",
        "cost": "About the same as OpenAI only.",
        "speed": "About the same as OpenAI only: Groq's rate limit allows only a few requests at a time.",
        "gpu": False,
        # The run had 16 steps on Groq; the preset keeps 2 there since.
        "measured": {"usd": 0.76, "expand_seconds": 420, "test": "3 of 3",
                     "note": "measured when 16 steps ran on Groq; with 2, expect about the OpenAI numbers"},
    },
    "anthropic": {
        "title": "Anthropic Claude (OpenAI for embeddings)",
        "text": "Every step runs on Claude models. Anthropic has no embeddings, so the passages' vectors are made by "
                "OpenAI, and an OpenAI key is needed too. No GPU is rented.",
        "cost": "About 3 times OpenAI only. Give a run a spending limit of at least $3: one request of the "
                "largest model reserves about $1.50 before it is sent.",
        "speed": "Fast.", "gpu": False,
        "measured": {"usd": 1.79, "expand_seconds": 243, "test": "3 of 3"},
    },
    "deepinfra": {
        "title": "Open models on DeepInfra (Qwen, DeepSeek), with a rented GPU",
        "text": "Building the graph runs Qwen3.8-27B on a GPU rented for the run (DeepInfra, or Modal when DeepInfra "
                "has none), asked for your approval before it is rented. Questions and some steps run on DeepInfra's "
                "shared models, paid per token.",
        "cost": "Per token, much cheaper than OpenAI. Building: billed per GPU hour while the GPU is rented.",
        "speed": "Slower to start: a rented GPU takes about 15 minutes to be ready.", "gpu": True,
        "measured": {"usd": 0.18, "expand_seconds": 113, "test": "2 of 3",
                     "note": "measured with DeepInfra's shared models only, without the rented GPU"},
    },
    "configured": {
        "title": "Your own models file",
        "text": "config/models.yaml as it is (the OpenAI only preset when there is none). For a setup made by hand.",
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
        out.append({"name": name, **about, "recommended": name == RECOMMENDED, "keys": keys_of(models),
                    "optional_keys": extra,  # Modal: only when DeepInfra has no GPU to rent
                    "providers": sorted(key_check.PROVIDERS[p]["name"] for p in key_check.needs(models)
                                        if p in key_check.PROVIDERS)})
    return out
