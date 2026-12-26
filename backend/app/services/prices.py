"""What a model costs, and whether that is known.

USD per million tokens. A model that is missing here can be added under
`prices:` in models.yaml, which also corrects a price that has changed:

    prices:
      some-model: {input: 1.0, output: 5.0, cached_input: 0.05}

A price is never guessed. An unknown one is None, not zero.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Price:
    input: float
    output: float = 0.0
    cached_input: float | None = None  # None: the provider's usual share of `input`
    # Some models cost more once the prompt is longer than this.
    long_prompt: int | None = None
    long_input: float = 1.0  # factors
    long_output: float = 1.0

    def usd(self, tokens_in: float, tokens_out: float, *, cached: float = 0, cached_share: float = 1.0,
            written: float = 0, written_share: float = 1.0) -> float:
        """`tokens_in`: at full price, without the cached and cache-written ones."""
        long = self.long_prompt is not None and tokens_in + cached + written > self.long_prompt
        fin, fout = (self.long_input, self.long_output) if long else (1.0, 1.0)
        per_cached = self.cached_input if self.cached_input is not None else self.input * cached_share
        return ((tokens_in * self.input + cached * per_cached + written * self.input * written_share) * fin
                + tokens_out * self.output * fout) / 1e6


PRICES: dict[str, Price] = {
    # OpenAI. GPT-6 and GPT-5.4: list prices, checked 2026-12-20.
    "gpt-6.2-sol": Price(2.0, 10.0, 0.10),
    "gpt-6.1-terra": Price(1.0, 5.0, 0.05),
    "gpt-6-luna": Price(0.10, 0.50, 0.01),
    "gpt-5.4": Price(2.5, 15.0, 0.25, long_prompt=272_000, long_input=2.0, long_output=1.5),
    "gpt-5.4-mini": Price(0.75, 4.5, 0.075),
    "gpt-4.1": Price(2.5, 10.0),
    "gpt-4.1-mini": Price(0.4, 1.6),
    "gpt-4o": Price(2.5, 10.0),
    "gpt-4o-mini": Price(0.15, 0.60),
    "text-embedding-3-small": Price(0.020),
    # Groq (console.groq.com/pricing, 2026-12-26). llama-3.3-70b-versatile is no
    # longer served (404); kept so old ledgers and configs still price.
    "openai/gpt-oss-120b": Price(0.33, 0.71, 0.17),
    "qwen/qwen3.8-27b": Price(0.80, 4.00),
    "llama-3.3-70b-versatile": Price(0.59, 0.79),
    "llama-3.1-8b-instant": Price(0.05, 0.08),
    # Anthropic
    "claude-opus-5-5": Price(4.0, 20.0),
    "claude-sonnet-5-5": Price(2.0, 10.0),
    "claude-haiku-5-5": Price(0.10, 0.50, long_prompt=100_000, long_input=5.0, long_output=5.0),
    "claude-opus-4-8": Price(5.0, 25.0),
    "claude-sonnet-4-6": Price(3.0, 15.0),
    "claude-haiku-4-5": Price(1.0, 5.0),
    # DeepInfra serverless, from api.deepinfra.com/models/<id>, 2026-10-13 and -17. The 27B
    # rate is the billed one: its page shows $0.20 / $2.50 with a 25% discount.
    "Qwen/Qwen3.8-27B": Price(0.15, 1.875),
    "zai-org/GLM-5.3": Price(0.9, 4.0),
    "zai-org/GLM-5.3-Flash": Price(0.15, 0.5),
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": Price(0.075, 0.2),
    "moonshotai/Kimi-K3": Price(2.85, 14.25),
    "moonshotai/Kimi-K2.6": Price(0.75, 3.5),
    "deepseek-ai/DeepSeek-V4.1-Flash": Price(0.2, 0.6),
    "deepseek-ai/DeepSeek-V4-Pro-0813": Price(1.3, 2.6),
    "deepseek-ai/DeepSeek-V4-Pro": Price(1.3, 2.6),
    "Qwen/Qwen3-VL-30B-A3B-Instruct": Price(0.15, 0.6),
    "Qwen/Qwen3-VL-235B-A22B-Instruct": Price(0.2, 0.88),
    "Qwen/Qwen3-Embedding-8B": Price(0.010),
    "Qwen/Qwen3-Embedding-4B": Price(0.020),
    "Qwen/Qwen3-Embedding-0.6B": Price(0.010),
}

# Rented GPUs are billed by the hour, not by the token: Modal's "modal/<name>",
# and DeepInfra's "<account>/<name>-<gpu>-<time>" (scripts/deepinfra_deploy.py).
# Also the preset's placeholder for the GPU a run of `cli ingest` rents, and the
# "deploy_id:<id>" it is replaced with (backend/app/gpu).
_RENTED = re.compile(r"^modal/|/qwen27b(-|$)|/[^/]+-[abh]\d00-\d{8}$|^deploy_id:|^__DEEPINFRA_FLASH_MODEL__$", re.IGNORECASE)
BY_THE_HOUR = Price(0.0)


def is_rented(model: str) -> bool:
    return bool(_RENTED.search(model))


def price_of(model: str) -> Price | None:
    from backend.app.core.config import config_file, models_config_path

    path = config_file(models_config_path())
    own = _own_prices(str(path), path.stat().st_mtime_ns) if path.exists() else {}
    if model in own:
        return own[model]
    return BY_THE_HOUR if is_rented(model) else PRICES.get(model)


@lru_cache(maxsize=8)
def _own_prices(path: str, changed: int) -> dict[str, Price]:
    given = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("prices") or {}
    return {str(model): Price(**{k: float(v) for k, v in p.items()}) for model, p in given.items()}


def without_price(tasks: dict[str, dict]) -> dict[str, list[str]]:
    """{model: its tasks} for every configured model whose price is not known."""
    out: dict[str, list[str]] = {}
    for task, spec in tasks.items():
        model = str(spec.get("model") or "")
        if model and price_of(model) is None:
            out.setdefault(model, []).append(task)
    return out
