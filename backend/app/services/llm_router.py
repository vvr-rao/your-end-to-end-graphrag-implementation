"""Provider-abstracted LLM dispatcher.

Reads task -> provider/model from `config/models.yaml`, dispatches each task
to the right SDK (OpenAI or Groq today), applies retry/backoff via tenacity,
and tracks rough cost. Designed so a future provider is one new class plus
one line in PROVIDERS — no service-code changes elsewhere.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import anthropic
import groq
import openai
import tenacity
from anthropic import AsyncAnthropic
from groq import AsyncGroq
from openai import AsyncOpenAI

from backend.app.core.config import Settings, get_settings
from backend.app.services import budget, rate_gate, retry_policy, supervised
from backend.app.services.prices import price_of
from backend.app.services.token_budget import count_tokens

log = logging.getLogger("llm_router")


@dataclass
class ChatResult:
    """Single LLM call result. Token counts are best-effort (provider may not
    report them); cost_usd is best-effort given fixed per-model pricing.
    """

    text: str
    model: str
    provider: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
    # Prompt-cache accounting (best-effort; providers that support caching populate
    # these). cache_read_tokens = input tokens served from cache (cheap);
    # cache_write_tokens = input tokens written to cache (small premium).
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    # Why generation stopped: "stop" (complete), "length" (hit max_tokens), or
    # a provider-specific value. Without this, a reply truncated at max_tokens
    # is indistinguishable from a model that returned prose -- both surface as
    # "not parseable JSON", and they have opposite remedies. Cost a 65-minute
    # run to a dedup batch whose true cause could not be named.
    finish_reason: str | None = None
    # Reasoning tokens a provider reports separately. They are PART of
    # completion_tokens on OpenAI (completion_tokens_details.reasoning_tokens),
    # so totals never add them again; visible output = completion - reasoning.
    reasoning_tokens: int | None = None
    # Output cap the caller asked for vs the one sent (clamped to the model's
    # supported output and the context left after the prompt), and the attempt
    # that succeeded (1 = no retry). Filled by LLMRouter.chat.
    requested_max_tokens: int | None = None
    effective_max_tokens: int | None = None
    attempts: int | None = None


class Provider(Protocol):
    """Provider contract. Implementations only need to expose async chat."""

    async def chat(
        self,
        *,
        model: str,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
        response_format: str | None,
        cache_prefix: str | None = None,
        stream: bool = False,
    ) -> ChatResult: ...


# Assumed prefill (input-processing) throughput, tokens/second, used only to
# split an observed latency into "reading the prompt" and "writing the reply".
# Real prefill is far faster than decode and varies by model and load; a low
# constant here credits MORE of the elapsed time to decode, which makes the
# under-budget projection larger and the warning more eager. That is the safe
# direction -- a missed warning is silent, a spurious one is merely noise.
_PREFILL_TOKENS_PER_S = 3_000.0

# Minimum reply length before a decode rate is believable. Below this, elapsed
# time is dominated by time-to-first-token (a fixed per-request cost), so the
# implied "tokens per second" says more about latency than throughput.
_MIN_TOKENS_TO_RATE = 128

# Minimum decode span before the rate is stable. `_FIXED_OVERHEAD_S` is an
# estimate; being wrong about it by a second or two barely moves a rate measured
# over tens of seconds, but swings one measured over a few seconds several fold.
_MIN_DECODE_S = 10.0

# Fixed per-request overhead (connection, queueing, scheduling) subtracted
# before the remainder is attributed to decoding.
_FIXED_OVERHEAD_S = 2.0

def _estimate_cost(
    model: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    *,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_read_mult: float = 0.1,
    cache_write_mult: float = 1.25,
) -> float | None:
    """Cost at list price (services/prices.py); None when it is not known.
    `prompt_tokens` is the FULL-PRICE (uncached) input. A model without its own
    cached-input price uses the provider's usual share (Anthropic: 0.1x read /
    1.25x write; OpenAI: 0.5x read / 1.0x write)."""
    if prompt_tokens is None and completion_tokens is None and not cache_read_tokens and not cache_write_tokens:
        return None
    price = price_of(model)
    if price is None:
        if model not in _UNPRICED:
            _UNPRICED.add(model)
            log.warning("the price of %s is not known, so its cost is not counted; add it under `prices:` in models.yaml", model)
        return None
    return price.usd(prompt_tokens or 0, completion_tokens or 0, cached=cache_read_tokens, cached_share=cache_read_mult,
                     written=cache_write_tokens, written_share=cache_write_mult)


_UNPRICED: set[str] = set()


# Context window per model, in tokens. Used only for the pre-flight size check
# below -- an unlisted model falls back to _DEFAULT_CONTEXT_WINDOW rather than
# blocking the call, so adding a model never requires touching this table.
#
# The check exists because an oversized prompt is a *deterministic* failure that
# was previously discovered only after the request went out: prune-expand stage 3
# sent 1,348,538 tokens at a 1,047,576-token limit, and the resulting 400 was
# caught and swallowed, so the run continued with un-deduplicated results.
_MODEL_CONTEXT_WINDOW = {
    "gpt-4.1": 1_047_576,
    "gpt-4.1-mini": 1_047_576,
    "gpt-5.4": 400_000,
    "gpt-5.4-mini": 400_000,
    "gpt-6.2-sol": 922_000,      # input limit (1.05M total incl. output)
    "gpt-6-luna": 922_000,
    "gpt-6.1-terra": 922_000,    # same family limit assumed (1M class); output cap measured
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "llama-3.3-70b-versatile": 131_072,
    "llama-3.1-8b-instant": 131_072,
    "openai/gpt-oss-120b": 131_072,   # Groq (console.groq.com/docs/models, 2026-12-26)
    "qwen/qwen3.8-27b": 131_072,
    "claude-opus-5-5": 1_000_000,
    "claude-sonnet-5-5": 1_000_000,
    "claude-haiku-5-5": 1_000_000,
    "claude-opus-4-8": 200_000,
    "claude-sonnet-4-6": 200_000,
    "claude-haiku-4-5": 200_000,
    "Qwen/Qwen3.8-27B": 262_144,
    "Qwen/Qwen3.8-Flash-Next": 262_144,
    "zai-org/GLM-5.3": 1_048_576,
    "zai-org/GLM-5.3-Flash": 1_048_576,
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": 128_000,
    "moonshotai/Kimi-K3": 1_048_576,
    "moonshotai/Kimi-K2.6": 262_144,
    "deepseek-ai/DeepSeek-V4.1-Flash": 1_048_576,
    "deepseek-ai/DeepSeek-V4-Pro-0813": 1_048_576,
    "deepseek-ai/DeepSeek-V4-Pro": 1_048_576,
    "Qwen/Qwen3-VL-30B-A3B-Instruct": 262_144,
    "Qwen/Qwen3-VL-235B-A22B-Instruct": 262_144,
}
_DEFAULT_CONTEXT_WINDOW = 128_000

# Maximum OUTPUT tokens per model (documented limits). A requested cap above it
# is clamped (and logged) instead of failing with a 400. Unlisted models are
# not clamped: the API judges. For models whose context entry is an INPUT
# limit, the total window below (input + output) bounds input + output.
_MODEL_MAX_OUTPUT = {
    "gpt-4.1": 32_768,
    "gpt-4.1-mini": 32_768,
    "gpt-4o": 16_384,
    "gpt-4o-mini": 16_384,
    "gpt-5.4": 128_000,
    "gpt-5.4-mini": 128_000,
    "gpt-6.2-sol": 128_000,
    "gpt-6-luna": 128_000,
    "gpt-6.1-terra": 128_000,    # API: "at most 128000 completion tokens" (2026-11-25)
    "claude-opus-5-5": 128_000,
    "claude-sonnet-5-5": 128_000,
    "claude-haiku-5-5": 128_000,
    "claude-opus-4-8": 128_000,
    "claude-sonnet-4-6": 64_000,
    "claude-haiku-4-5": 64_000,
    "llama-3.3-70b-versatile": 32_768,
    "llama-3.1-8b-instant": 32_768,
    "openai/gpt-oss-120b": 65_536,    # Groq model pages, 2026-12-26
    "qwen/qwen3.8-27b": 16_384,
}
# Input + output window where it differs from the input limit above.
_MODEL_TOTAL_WINDOW = {"gpt-6.2-sol": 1_050_000, "gpt-6-luna": 1_050_000, "gpt-6.1-terra": 1_050_000}


def max_output_for(model: str) -> int | None:
    return _MODEL_MAX_OUTPUT.get(model)


def effective_max_tokens(model: str, requested: int, prompt_tokens: int) -> int:
    """The output cap actually sent: the requested cap, at most the model's
    supported output, and at most what the context window leaves after the
    prompt (never below 1)."""
    cap = requested
    limit = max_output_for(model)
    if limit:
        cap = min(cap, limit)
    total = _MODEL_TOTAL_WINDOW.get(model) or context_window_for(model)
    left = total - prompt_tokens
    if left > 0:
        cap = min(cap, left)
    return max(1, cap)


class RateLimitedTooLongError(RuntimeError):
    """The provider refused a request over its rate limit for longer than
    `defaults.retries.rate_limit_patience_seconds`, although fewer were sent.
    `cli ingest` pauses the run on it (never fails it)."""


class PromptTooLargeError(ValueError):
    """The rendered prompt cannot fit the model's context window.

    Raised before the HTTP call. Retrying cannot help -- the same prompt yields
    the same rejection -- so this is deliberately not a retryable error.
    """


# Self-hosted Qwen3.8-27B: DeepInfra dedicated ids "<user>/qwen27b-<gpu>-<stamp>"
# (scripts/deepinfra_deploy.py) and the Modal vLLM server's "modal/qwen27b"
# (served with --max-model-len 262144). Unlisted, they fell to the 128k default.
_DEDICATED_27B = re.compile(r"(^|/)qwen27b(-|$)")


def context_window_for(model: str) -> int:
    if model not in _MODEL_CONTEXT_WINDOW and _DEDICATED_27B.search(model):
        return _MODEL_CONTEXT_WINDOW["Qwen/Qwen3.8-27B"]
    return _MODEL_CONTEXT_WINDOW.get(model, _DEFAULT_CONTEXT_WINDOW)


def _cap_for(spec: dict, model: str) -> int | None:
    """A task's output cap, optionally per model: ``max_tokens_by_model:
    {<model>: N}`` overrides ``max_tokens`` for that model."""
    by_model = spec.get("max_tokens_by_model") or {}
    return by_model.get(model) or spec.get("max_tokens")


# OpenAI GPT-5.x / GPT-6.x and o-series models reject `max_tokens` and non-default
# `temperature`: they require `max_completion_tokens` and omit sampling params.
_OPENAI_COMPLETION_TOKEN_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4")


# Values the OpenAI `reasoning_effort` parameter takes; which ones a given
# model accepts is the API's call (it answers 400 for an unsupported level).
REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh"}


def _openai_uses_completion_tokens(model: str) -> bool:
    return model.startswith(_OPENAI_COMPLETION_TOKEN_PREFIXES)


async def _consume_openai_stream(stream: Any) -> tuple[str, Any, str | None]:
    """Drain an OpenAI chat stream into (text, usage).

    The usage-bearing chunk arrives last and carries no choices, so it must be
    read separately from the content deltas rather than assumed to be on the
    final content chunk. finish_reason arrives on its own earlier chunk, so it
    is latched rather than read from the last one.
    """
    parts: list[str] = []
    usage = None
    finish: str | None = None
    async for chunk in stream:
        if getattr(chunk, "usage", None):
            usage = chunk.usage
        for choice in getattr(chunk, "choices", None) or []:
            if getattr(choice, "finish_reason", None):
                finish = choice.finish_reason
            delta = getattr(choice, "delta", None)
            content = getattr(delta, "content", None) if delta else None
            if content:
                parts.append(content)
    return "".join(parts), usage, finish


class OpenAIProvider:
    provider_name = "openai"
    cache_read_mult = 0.5  # OpenAI cached input is billed at 0.5x

    def __init__(self, api_key: str) -> None:
        # max_retries=0: the SDK defaults to 2 internal retries, which nest
        # inside tenacity's 5 for up to 15 HTTP attempts per logical call. At a
        # 180s timeout that is ~45 minutes spent on one call, invisible from
        # outside because SDK retries are silent -- an `attempt=1/5` log line
        # covered three requests. tenacity is the single retry authority.
        # Every reply's rate-limit headers reach backend/app/services/rate_gate.py.
        self._client = AsyncOpenAI(api_key=api_key, max_retries=0,
                                   http_client=openai.DefaultAsyncHttpxClient(event_hooks=rate_gate.hooks()))

    async def chat(
        self,
        *,
        model: str,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
        response_format: str | None,
        cache_prefix: str | None = None,
        stream: bool = False,
        thinking: bool | None = None,
        reasoning_effort: str | None = None,
    ) -> ChatResult:
        # Tier A -- source-first ordering. OpenAI AUTOMATICALLY caches identical
        # leading prefixes (>=1024 tokens); putting the large stable source before
        # the (varying) task instruction lets that source be reused across a
        # window's calls at 0.5x input price. No explicit cache_control needed.
        sys_content = f"{cache_prefix}\n\n===END SOURCE===\n\n{system}" if cache_prefix else system
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": user},
            ],
            "timeout": timeout,
        }
        if _openai_uses_completion_tokens(model):
            # gpt-5.x / o-series: no `max_tokens`, no non-default temperature.
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["temperature"] = temperature
            kwargs["max_tokens"] = max_tokens
        if response_format == "json_object" and self._json_mode_allowed(thinking):
            kwargs["response_format"] = {"type": "json_object"}
        if reasoning_effort is not None:
            # Only sent when the task sets it; otherwise the model's default applies.
            kwargs["reasoning_effort"] = reasoning_effort
        kwargs.update(self._extra_kwargs(thinking, model))

        if stream:
            # Streaming turns the timeout from a whole-request deadline into a
            # between-chunk one, so a long-but-healthy generation cannot time
            # out. Required for the summarizer tasks, which ask for 8192 output
            # tokens: at typical throughput that alone can exceed a 180s budget,
            # making the call unwinnable and sending it straight to retry.
            #
            # include_usage is mandatory, not an optimisation: without it
            # resp.usage is None on a stream, _estimate_cost returns 0.0, and
            # both cost_report() and --max-cost-usd silently report $0.
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}
            text, usage, finish = await _consume_openai_stream(
                await self._client.chat.completions.create(**kwargs)
            )
        else:
            resp = await self._client.chat.completions.create(**kwargs)
            choice = resp.choices[0]
            text = choice.message.content or ""
            usage = resp.usage
            finish = getattr(choice, "finish_reason", None)
        text = self._clean_text(text, response_format)

        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
        details = getattr(usage, "prompt_tokens_details", None) if usage else None
        cached = (getattr(details, "cached_tokens", 0) or 0) if details is not None else 0
        uncached = (prompt_tokens or 0) - cached
        cdetails = getattr(usage, "completion_tokens_details", None) if usage else None
        reasoning = getattr(cdetails, "reasoning_tokens", None) if cdetails is not None else None
        return ChatResult(
            reasoning_tokens=reasoning if isinstance(reasoning, int) else None,
            finish_reason=finish,
            text=text,
            model=model,
            provider=self.provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_read_tokens=cached,
            cache_write_tokens=0,
            # Cached input is billed at cache_read_mult, no write premium.
            cost_usd=_estimate_cost(
                model, uncached, completion_tokens,
                cache_read_tokens=cached, cache_read_mult=self.cache_read_mult,
                cache_write_tokens=0, cache_write_mult=1.0,
            ),
        )

    def _extra_kwargs(self, thinking: bool | None, model: str = "") -> dict[str, Any]:
        return {}

    def _json_mode_allowed(self, thinking: bool | None) -> bool:
        return True

    def _clean_text(self, text: str, response_format: str | None) -> str:
        return text


class GroqProvider:
    def __init__(self, api_key: str) -> None:
        self._client = AsyncGroq(api_key=api_key, max_retries=0,  # see OpenAIProvider
                                 http_client=groq.DefaultAsyncHttpxClient(event_hooks=rate_gate.hooks()))

    async def chat(
        self,
        *,
        model: str,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
        response_format: str | None,
        cache_prefix: str | None = None,
        stream: bool = False,
        reasoning_effort: str | None = None,
    ) -> ChatResult:
        if stream:
            # The groq SDK (1.2.0) exposes `stream` but has no `stream_options`,
            # so `include_usage` cannot be requested and a streamed response
            # reports no token counts -- cost tracking and --max-cost-usd would
            # silently read $0. Refuse loudly rather than quietly dropping the
            # flag; a silently ignored setting is the failure mode this whole
            # change set exists to remove.
            raise ValueError(
                "stream=true is not supported for provider 'groq': the SDK "
                "cannot request usage on a stream, which would silently zero "
                "out cost tracking. Remove `stream: true` from this task, or "
                "route it to openai/anthropic."
            )
        # Groq has no prompt caching; keep source-first ordering for correctness
        # (harmless -- no cost benefit).
        sys_content = f"{cache_prefix}\n\n===END SOURCE===\n\n{system}" if cache_prefix else system
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": timeout,
        }
        if response_format == "json_object":
            kwargs["response_format"] = {"type": "json_object"}
        extra = groq_reasoning_kwargs(model, reasoning_effort)
        if extra:  # not in the groq SDK's signature: sent in the body as is
            kwargs["extra_body"] = extra
        resp = await self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        text = choice.message.content or ""
        usage = resp.usage
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
        return ChatResult(
            finish_reason=getattr(choice, "finish_reason", None),
            text=text,
            model=model,
            provider="groq",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=_estimate_cost(model, prompt_tokens, completion_tokens),
        )


# Groq reasoning models (console.groq.com/docs/reasoning, 2026-12-26). gpt-oss takes
# low/medium/high and cannot turn reasoning off: `none`/`minimal` are sent as low.
# Its reasoning comes in a separate field; include_reasoning=false leaves it out.
# Qwen 3.x takes none..high; reasoning_format "hidden" keeps any reasoning out of
# the reply (its default "raw" puts <think> in the content, and JSON mode refuses raw).
GROQ_EFFORTS = {
    "openai/gpt-oss-": {"low", "medium", "high"},
    "qwen/qwen3": {"none", "default", "low", "medium", "high"},
}
_GROQ_EFFORT_AS = {"openai/gpt-oss-": {"none": "low", "minimal": "low", "xhigh": "high"}}


def _groq_effort_family(model: str) -> str | None:
    return next((p for p in GROQ_EFFORTS if model.startswith(p)), None)


def groq_reasoning_kwargs(model: str, effort: str | None) -> dict[str, Any]:
    """The reasoning parameters a Groq model takes, from a task's reasoning_effort."""
    family = _groq_effort_family(model)
    if family is None:
        return {}
    out: dict[str, Any] = {}
    if effort is not None:
        effort = _GROQ_EFFORT_AS.get(family, {}).get(effort, effort)
        if effort not in GROQ_EFFORTS[family]:
            raise ValueError(f"{model} takes reasoning_effort {sorted(GROQ_EFFORTS[family])}, not {effort!r}")
        out["reasoning_effort"] = effort
    if family == "openai/gpt-oss-":
        out["include_reasoning"] = False
    else:
        out["reasoning_format"] = "hidden"
    return out


# Anthropic models that REJECT sampling params (temperature/top_p/top_k) with a
# 400. Current-generation Opus (4.6+), Fable, and Mythos are adaptive-thinking
# only. Sonnet/Haiku still accept temperature, so we send it for those.
_ANTHROPIC_NO_SAMPLING_PREFIXES = (
    "claude-opus-4-6",
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-fable",
    "claude-mythos",
    # Claude 5 family: Opus 5/5.5 reject sampling params; Sonnet 5.5 and
    # Haiku 5.5 reject any non-default value (Sonnet 5 removed them).
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5",
)


# Anthropic `output_config.effort` (adaptive-thinking models). Sent only when a
# task sets reasoning_effort; absent = the model's own default.
ANTHROPIC_EFFORTS = {"low", "medium", "high", "xhigh", "max"}
_ANTHROPIC_EFFORT_PREFIXES = (
    "claude-opus-4-6", "claude-opus-4-7", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-4-6", "claude-sonnet-5", "claude-haiku-5", "claude-fable", "claude-mythos",
)


def _anthropic_takes_effort(model: str) -> bool:
    return model.startswith(_ANTHROPIC_EFFORT_PREFIXES)


def _anthropic_accepts_temperature(model: str) -> bool:
    return not model.startswith(_ANTHROPIC_NO_SAMPLING_PREFIXES)


def _strip_json_fences(text: str) -> str:
    """Remove a leading ```json / ``` fence and trailing ``` if present.

    Anthropic has no `response_format: json_object`; we instruct the model to
    emit bare JSON but defensively strip fences so strict `json.loads` callers
    (e.g. class_proposal) don't choke. No-op when there's no fence.
    """
    s = text.strip()
    if s.startswith("```"):
        # Drop the opening fence line (``` or ```json) ...
        first_nl = s.find("\n")
        s = s[first_nl + 1 :] if first_nl != -1 else s[3:]
        # ... and a closing fence if present.
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    return s.strip()


class AnthropicProvider:
    def __init__(self, api_key: str) -> None:
        self._client = AsyncAnthropic(api_key=api_key, max_retries=0,  # see OpenAIProvider
                                      http_client=anthropic.DefaultAsyncHttpxClient(event_hooks=rate_gate.hooks()))

    async def count_tokens(self, *, model: str, text: str) -> int:
        """The model's own token count for ``text`` (free endpoint, no output)."""
        r = await self._client.messages.count_tokens(
            model=model, messages=[{"role": "user", "content": text}])
        return int(r.input_tokens)

    async def chat(
        self,
        *,
        model: str,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
        response_format: str | None,
        cache_prefix: str | None = None,
        stream: bool = False,
        reasoning_effort: str | None = None,
    ) -> ChatResult:
        # Anthropic takes the system prompt as a top-level arg, not a message.
        sys_prompt = system
        if response_format == "json_object":
            sys_prompt = (
                f"{system}\n\nOutput only a single valid JSON object. "
                "Do not include any prose, explanation, or markdown code fences."
            )
        # Tier B -- explicit prompt caching. Anthropic has NO automatic cache, so
        # place the large stable source as a leading system block with
        # cache_control; the (varying) task instruction is a second, uncached
        # block AFTER the breakpoint, so the cached [source] prefix hits across a
        # window's calls (summarize / question-gen / revise) within the 5-min TTL.
        if cache_prefix:
            kwargs_system: Any = [
                {"type": "text", "text": cache_prefix, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": sys_prompt},
            ]
        else:
            kwargs_system = sys_prompt
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "system": kwargs_system,
            "messages": [{"role": "user", "content": user}],
            "timeout": timeout,
        }
        # Only send temperature where the model accepts it (Sonnet/Haiku).
        # Opus 4.6+/Fable/Mythos 400 on sampling params.
        if _anthropic_accepts_temperature(model):
            kwargs["temperature"] = temperature
        if reasoning_effort:
            kwargs["output_config"] = {"effort": reasoning_effort}

        if stream:
            # Unlike OpenAI, Anthropic needs no include_usage equivalent: usage
            # is native to the event stream (message_start carries input_tokens,
            # message_delta carries cumulative output + cache tokens). The SDK's
            # .stream() helper reassembles those into a final Message with the
            # same shape as a non-streamed response, so everything below is
            # unchanged.
            async with self._client.messages.stream(**kwargs) as s:
                resp = await s.get_final_message()
        else:
            resp = await self._client.messages.create(**kwargs)
        text = "".join(
            block.text for block in resp.content if getattr(block, "type", None) == "text"
        )
        if response_format == "json_object":
            text = _strip_json_fences(text)
        usage = resp.usage
        # Anthropic reports uncached input separately from cache read/write.
        prompt_tokens = getattr(usage, "input_tokens", None) if usage else None
        completion_tokens = getattr(usage, "output_tokens", None) if usage else None
        cache_write = (getattr(usage, "cache_creation_input_tokens", 0) or 0) if usage else 0
        cache_read = (getattr(usage, "cache_read_input_tokens", 0) or 0) if usage else 0
        return ChatResult(
            # Anthropic says "max_tokens" where OpenAI says "length"; normalise
            # so callers test one value.
            finish_reason=(
                "length" if getattr(resp, "stop_reason", None) == "max_tokens"
                else getattr(resp, "stop_reason", None)
            ),
            text=text,
            model=model,
            provider="anthropic",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            # Anthropic: read 0.1x, write 1.25x (the _estimate_cost defaults).
            cost_usd=_estimate_cost(
                model, prompt_tokens, completion_tokens,
                cache_read_tokens=cache_read, cache_write_tokens=cache_write,
            ),
        )


DEEPINFRA_BASE_URL = "https://api.deepinfra.com/v1/openai"

_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def _strip_thinking(text: str) -> str:
    """Drop Qwen `<think>...</think>` reasoning from a reply.

    With thinking disabled the server should emit none, but a reply truncated
    mid-reasoning or a template that ignores the flag would otherwise hand a
    strict `json.loads` caller a reasoning trace. An unterminated `<think>`
    (reply cut off while still reasoning) leaves no answer at all -> "".
    """
    s = _THINK_BLOCK.sub("", text)
    # Qwen chat templates OPEN the think block inside the prompt, so a
    # thinking reply carries only the closing tag: "<reasoning>\n</think>\n\n<answer>".
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1]
    if "<think>" in s:
        s = s.split("<think>", 1)[0]
    return s.strip()


class DeepInfraProvider(OpenAIProvider):
    """DeepInfra's OpenAI-compatible endpoint -- serverless models and
    dedicated deployments alike (a deployment is addressed by its model id).

    Qwen3.8 models think by default. Every structured task here expects a
    bare answer, so thinking is OFF unless the task sets `thinking: true`;
    reasoning tokens would otherwise be billed (serverless) or burn GPU time
    (dedicated) and can leak into the content.
    """

    provider_name = "deepinfra"
    # Serverless cached input: $0.038 vs $0.15 per 1M.
    cache_read_mult = 0.25

    def __init__(self, api_key: str) -> None:
        self._client = AsyncOpenAI(
            api_key=api_key, base_url=DEEPINFRA_BASE_URL, max_retries=0,
        )

    def _extra_kwargs(self, thinking: bool | None, model: str = "") -> dict[str, Any]:
        if model.startswith("zai-org/GLM") and not thinking:
            # GLM always reasons. Sent ALONE, `thinking: disabled` moves that
            # reasoning to the separate reasoning_content field (streamed or
            # not), leaving `content` clean. Combined with chat_template_kwargs
            # enable_thinking=false, GLM writes the reasoning INTO `content` as
            # untagged prose (measured 2026-10-13) -- so never send both.
            return {"extra_body": {"thinking": {"type": "disabled"}}}
        return {"extra_body": {"chat_template_kwargs": {"enable_thinking": bool(thinking)}}}

    def _json_mode_allowed(self, thinking: bool | None) -> bool:
        # Measured 2026-10-13: JSON mode constrains decoding from the first
        # token, so a thinking request returns NO reasoning at all. With
        # thinking on, rely on the prompt's JSON instruction + fence stripping.
        return not thinking

    def _clean_text(self, text: str, response_format: str | None) -> str:
        text = _strip_thinking(text)
        if response_format == "json_object":
            text = _strip_json_fences(text)
        return text


class ModalProvider(DeepInfraProvider):
    """The DeepInfra mode's dedicated Qwen model self-hosted on Modal (vLLM's
    OpenAI-compatible server, scripts/modal_vllm_app.py) -- used only when
    DeepInfra refuses to create a dedicated deployment. Same chat template,
    so the same thinking switch and reply cleaning as DeepInfra. Billed per
    GPU-second by Modal, not per token: the router records $0 (the model id
    has no pricing row) and the GPU ledger holds the real cost."""

    provider_name = "modal"
    cache_read_mult = 0.0

    def __init__(self, api_key: str, base_url: str) -> None:
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=0)


def _build_providers(settings: Settings) -> dict[str, Provider]:
    providers: dict[str, Provider] = {}
    if settings.openai_api_key:
        providers["openai"] = OpenAIProvider(api_key=settings.openai_api_key)
    if settings.groq_api_key:
        providers["groq"] = GroqProvider(api_key=settings.groq_api_key)
    if settings.anthropic_api_key:
        providers["anthropic"] = AnthropicProvider(api_key=settings.anthropic_api_key)
    if settings.deepinfra_api_key:
        providers["deepinfra"] = DeepInfraProvider(api_key=settings.deepinfra_api_key)
    if settings.modal_llm_base_url:
        providers["modal"] = ModalProvider(
            api_key=settings.modal_llm_api_key or "none", base_url=settings.modal_llm_base_url,
        )
    return providers


# GRAPHRAG_COST_REPORT_DIR: when set, every router's cost_report() is written
# there at process exit. Prune-expand already persists cost.json; the Phase-2
# commands (register/extract/artifacts/query) otherwise print a total and
# forget the per-task split, which benchmarking and GPU sizing both need.
_live_routers: list[LLMRouter] = []


def _register_for_cost_dump(router: LLMRouter) -> None:
    if not os.environ.get("GRAPHRAG_COST_REPORT_DIR"):
        return
    if not _live_routers:
        atexit.register(_dump_cost_reports)
    _live_routers.append(router)


def _dump_cost_reports() -> None:
    out = Path(os.environ["GRAPHRAG_COST_REPORT_DIR"]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    cmd = next((a for a in sys.argv[1:] if not a.startswith("-")), "run")
    cmd = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(cmd).name) or "run"  # a path arg must not become subdirs
    for i, r in enumerate(_live_routers):
        rep = r.cost_report()
        if rep["total_calls"]:
            (out / f"{stamp}-{os.getpid()}-{cmd}-{i}.json").write_text(json.dumps(rep, indent=2))


# Used only when the provider's token count fails: measured on Stage-2
# proposal JSON (claude-sonnet-5-5 1.72-1.94 tokens per tiktoken token).
_FALLBACK_TOKEN_RATIO = {"anthropic": 2.0}


def _wait_as_told(usual: Any) -> Any:
    """The usual backoff, or longer when the provider's Retry-After says so."""
    def wait(state: tenacity.RetryCallState) -> float:
        exc = state.outcome.exception() if state.outcome else None
        return max(usual(state), retry_policy.retry_after(exc))
    return wait


def _used(r: ChatResult) -> budget.Used:
    # Anthropic counts cached input apart from `prompt_tokens`; the others inside it.
    apart = (r.cache_read_tokens or 0) + (r.cache_write_tokens or 0) if r.provider == "anthropic" else 0
    return budget.Used(r.cost_usd, (r.prompt_tokens or 0) + apart, r.completion_tokens or 0, r.cache_read_tokens or 0)


class LLMRouter:
    """Single entry point for all chat calls. Caller supplies a task name
    (one of the keys in config/models.yaml::tasks); the router picks the
    right provider + model and applies retry/backoff."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._providers = _build_providers(self._settings)
        mc = self._settings.models_config
        self._tasks = mc.get("tasks", {})
        self._retry = mc.get("defaults", {}).get("retries", {})
        self.reset_counters()
        self._validate_stream_support()
        self._validate_thinking()
        self._validate_reasoning_effort()
        _register_for_cost_dump(self)

    def reset_counters(self) -> None:
        """Initialise every per-run accumulator.

        Kept separate from __init__ because tests build bare routers via
        `LLMRouter.__new__(LLMRouter)` to avoid needing real config, and then
        hand-set the fields `chat()` touches. Every new counter used to break
        those tests with an AttributeError from deep in the hot path; now they
        call this instead and new counters cost nothing.
        """
        self._total_cost_usd = 0.0
        # Prompt-cache accounting across all calls (see cache_hit_rate).
        self._cache_read_tokens = 0     # input served from cache
        self._cache_write_tokens = 0    # input written to cache
        self._input_full_tokens = 0     # uncached, full-price input
        # Per-task spend, so a run can report WHERE the money went, not just a
        # total. Only ~$0.64 of a ~$10 prune-expand was previously recoverable
        # after the fact (a couple of tasks self-report into llm_audit.jsonl);
        # everything else vanished with the terminal scrollback.
        self._cost_by_task: dict[str, float] = {}
        self.unpriced: dict[str, str] = {}  # task -> model whose price is not known
        self._calls_by_task: dict[str, int] = {}
        # Observed completion length per task. `max_tokens` and `timeout` are
        # both sized against the LARGEST reply a task may produce, and until now
        # that number was assumed rather than known -- which is how ~25 tasks
        # per preset ended up on a timeout that assumed a decode rate nobody had
        # measured. Recording it makes the next sizing pass evidence-based.
        self._out_tokens_by_task: dict[str, list[int]] = {}
        # Input tokens and wall seconds per task. A dedicated (GPU-hour)
        # deployment reports $0 per call, so tokens and time are the only
        # record of where its capacity went -- and what sizing projects from.
        self._in_tokens_by_task: dict[str, int] = {}
        self._seconds_by_task: dict[str, float] = {}
        # Per task: reasoning tokens (subset of out tokens), finish reasons,
        # retried attempts, requested vs effective output caps.
        self._reasoning_by_task: dict[str, int] = {}
        self._finish_by_task: dict[str, dict[str, int]] = {}
        self._retries_by_task: dict[str, int] = {}
        self._caps_by_task: dict[str, dict[str, int]] = {}

    def _validate_stream_support(self) -> None:
        """Fail at config load, not mid-run, on an unsupportable `stream: true`.

        Only groq is affected (its SDK cannot request usage on a stream). This
        runs over the whole task map so switching presets surfaces the problem
        immediately rather than hours into a paid run.
        """
        bad = [
            name
            for name, spec in self._tasks.items()
            if spec.get("stream") and spec.get("provider") == "groq"
        ]
        if bad:
            raise ValueError(
                f"tasks {sorted(bad)} set `stream: true` with provider 'groq', "
                "whose SDK cannot report token usage on a stream -- cost "
                "tracking and --max-cost-usd would silently read $0. Route "
                "these tasks to openai/anthropic or drop `stream`."
            )

    def _validate_thinking(self) -> None:
        """`thinking` is a Qwen chat-template switch; only deepinfra (and its
        Modal fallback, same template) reads it."""
        bad = [
            name
            for name, spec in self._tasks.items()
            if "thinking" in spec and spec.get("provider") not in ("deepinfra", "modal")
        ]
        if bad:
            raise ValueError(
                f"tasks {sorted(bad)} set `thinking` but are not routed to "
                "provider 'deepinfra' -- only DeepInfra/Qwen supports it."
            )

    def _validate_reasoning_effort(self) -> None:
        """`reasoning_effort` (optional, per task): OpenAI reasoning models
        (gpt-5.x / gpt-6.x / o-series: none..xhigh) and Anthropic adaptive-
        thinking models (sent as output_config.effort: low..max). Absent = the
        model's own default (nothing is sent)."""
        bad = []
        for name, spec in self._tasks.items():
            if spec.get("reasoning_effort") is None:
                continue
            effort = str(spec["reasoning_effort"]).lower()
            model = str(spec.get("model") or "")
            if spec.get("provider") == "openai" and _openai_uses_completion_tokens(model):
                allowed = REASONING_EFFORTS
            elif spec.get("provider") == "anthropic" and _anthropic_takes_effort(model):
                allowed = ANTHROPIC_EFFORTS
            elif spec.get("provider") == "groq" and _groq_effort_family(model):
                family = _groq_effort_family(model)
                allowed = GROQ_EFFORTS[family] | set(_GROQ_EFFORT_AS.get(family, {}))
            else:
                bad.append(f"{name} (only OpenAI reasoning models, Anthropic adaptive-thinking "
                           "models and Groq's gpt-oss / Qwen 3 take reasoning_effort)")
                continue
            if effort not in allowed:
                bad.append(f"{name} ({effort!r} is not one of {sorted(allowed)})")
        if bad:
            raise ValueError("invalid reasoning_effort: " + "; ".join(bad))

    @property
    def total_cost_usd(self) -> float:
        return self._total_cost_usd

    @property
    def cost_by_task(self) -> dict[str, float]:
        """Spend per task name, descending. Empty until calls are made."""
        return dict(sorted(self._cost_by_task.items(), key=lambda kv: -kv[1]))

    @property
    def calls_by_task(self) -> dict[str, int]:
        """Successful call count per task name."""
        return dict(self._calls_by_task)

    def cost_report(self) -> dict[str, Any]:
        """Serializable spend summary for persisting alongside a run's outputs."""
        by_task = self.cost_by_task
        # Zero-cost tasks (dedicated deployments) still belong in the report.
        for t in self._calls_by_task:
            by_task.setdefault(t, 0.0)
        return {
            "total_cost_usd": round(self._total_cost_usd, 6),
            # not in the total, and None below: never read as free
            "unknown_cost_tasks": dict(self.unpriced),
            "total_calls": sum(self._calls_by_task.values()),
            "prompt_cache": {
                "cache_read_tokens": self._cache_read_tokens,
                "cache_write_tokens": self._cache_write_tokens,
                "full_price_input_tokens": self._input_full_tokens,
                "total_input_tokens": self.total_input_tokens,
                "cache_hit_rate": round(self.cache_hit_rate, 4),
            },
            "by_task": {
                t: {
                    "cost_usd": None if t in self.unpriced else round(c, 6),
                    "calls": self._calls_by_task.get(t, 0),
                    "model": self._tasks.get(t, {}).get("model"),
                    "provider": self._tasks.get(t, {}).get("provider"),
                    "in_tokens": self._in_tokens_by_task.get(t, 0),
                    "out_tokens": sum(self._out_tokens_by_task.get(t, [])),
                    "call_seconds": round(self._seconds_by_task.get(t, 0.0), 1),
                    # reasoning is INCLUDED in out_tokens (provider semantics)
                    "reasoning_tokens": self._reasoning_by_task.get(t, 0),
                    "finish_reasons": dict(self._finish_by_task.get(t, {})),
                    "retries": self._retries_by_task.get(t, 0),
                    **({"caps": self._caps_by_task[t]} if t in self._caps_by_task else {}),
                    **self._output_stats(t),
                }
                for t, c in by_task.items()
            },
        }

    def _output_stats(self, task: str) -> dict[str, Any]:
        """Observed vs configured output size for one task.

        `headroom` is configured max_tokens divided by the largest reply seen.
        A large value means the task is budgeted for output it never produces --
        which inflates the decode rate its timeout implicitly demands, for no
        benefit. A value near 1 means replies are brushing the cap and may be
        getting truncated.
        """
        seen = self._out_tokens_by_task.get(task)
        if not seen:
            return {}
        ordered = sorted(seen)
        configured = int(self._tasks.get(task, {}).get("max_tokens") or 0)
        stats: dict[str, Any] = {
            "out_tokens_max": ordered[-1],
            "out_tokens_p95": ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))],
            "out_tokens_mean": round(sum(ordered) / len(ordered), 1),
            "max_tokens_configured": configured or None,
        }
        if configured and ordered[-1]:
            stats["headroom"] = round(configured / ordered[-1], 1)
        return stats

    @property
    def cache_read_tokens(self) -> int:
        return self._cache_read_tokens

    @property
    def cache_write_tokens(self) -> int:
        return self._cache_write_tokens

    @property
    def total_input_tokens(self) -> int:
        """All input tokens processed = uncached + cache-read + cache-write."""
        return self._input_full_tokens + self._cache_read_tokens + self._cache_write_tokens

    @property
    def cache_hit_rate(self) -> float:
        """Fraction of input tokens served from the prompt cache (0.0-1.0)."""
        tot = self.total_input_tokens
        return (self._cache_read_tokens / tot) if tot else 0.0

    async def token_ratio(self, task: str, sample: str) -> float:
        """Model tokens per local (tiktoken) token for text like ``sample``.

        Budgets are counted locally with tiktoken, but a reply is capped in the
        MODEL's tokens. For JSON proposals Claude counts 1.7-1.9x tiktoken, so
        a batch sized locally overran a 64k reply cap (8 of 30 dedup replies
        cut off in an 80-document run). Order: the task's ``token_ratio``
        setting; the provider's own count of ``sample`` (Anthropic: free
        endpoint); 1.0 when neither is available. Never below 1.0."""
        spec = self.task_spec(task)
        if spec.get("token_ratio"):
            return max(1.0, float(spec["token_ratio"]))
        prov = (getattr(self, "_providers", None) or {}).get(spec.get("provider"))
        counter = getattr(prov, "count_tokens", None)
        if counter is None or not sample:
            return 1.0
        cache = self.__dict__.setdefault("_token_ratio_cache", {})
        key = (spec.get("provider"), spec.get("model"))
        if key in cache:
            return cache[key]
        from backend.app.services.token_budget import count_tokens

        local = count_tokens(sample)
        try:
            ratio = max(1.0, await counter(model=spec["model"], text=sample) / max(1, local))
        except Exception as exc:     # a sizing aid, never fatal
            ratio = _FALLBACK_TOKEN_RATIO.get(spec.get("provider"), 1.0)
            print(f"[router] {task}: token count unavailable ({type(exc).__name__}); "
                  f"assuming {ratio:.2f} model tokens per local token")
        cache[key] = ratio
        return ratio

    def task_spec(self, task: str) -> dict[str, Any]:
        if task not in self._tasks:
            raise KeyError(f"Unknown task: {task}. Available: {sorted(self._tasks)}")
        return self._tasks[task]

    async def chat(
        self, task: str, *, system: str, user: str, cache_prefix: str | None = None,
        model: str | None = None, max_tokens: int | None = None,
        provider_override: str | None = None,
    ) -> ChatResult:
        """`model` overrides the task's model for this call only (same
        settings) -- e.g. a dedicated deployment with a serverless fallback,
        chosen by the caller at run time. `provider_override` sends that call
        to another provider too (a Modal-hosted dedicated model whose
        serverless fallback lives on DeepInfra)."""
        spec = self.task_spec(task)
        provider_name = provider_override or spec["provider"]
        if provider_name not in self._providers:
            raise RuntimeError(
                f"Provider '{provider_name}' for task '{task}' not configured. "
                f"Check that {provider_name.upper()}_API_KEY is set."
            )
        provider = self._providers[provider_name]
        model = model or spec["model"]
        requested = int(max_tokens or _cap_for(spec, model) or 4096)
        prompt_est = count_tokens(system) + count_tokens(user) + (count_tokens(cache_prefix) if cache_prefix else 0)
        max_tokens = effective_max_tokens(model, requested, prompt_est)
        if max_tokens != requested:
            log.info("task=%s model=%s output cap: requested %d, effective %d (model limit %s, "
                     "prompt ~%d tokens)", task, model, requested, max_tokens, max_output_for(model), prompt_est)
        caps = self._caps_by_task.setdefault(task, {"requested": requested, "effective": max_tokens})
        caps["requested"], caps["effective"] = max(caps["requested"], requested), max(caps["effective"], max_tokens)
        timeout = int(spec.get("timeout", 120))
        # a per-call larger output budget brings its own time budget (the
        # same tokens/20 floor the task configs follow)
        timeout = max(timeout, max_tokens // 20)

        self._preflight_size(
            task, model, system=system, user=user,
            cache_prefix=cache_prefix, max_tokens=max_tokens,
        )

        kwargs: dict[str, Any] = dict(
            model=model,
            system=system,
            user=user,
            temperature=float(spec.get("temperature", 0.0)),
            max_tokens=max_tokens,
            timeout=timeout,
            response_format=spec.get("response_format"),
            cache_prefix=cache_prefix,
            stream=bool(spec.get("stream", False)),
            # Only sent when the task sets it, so non-deepinfra calls
            # are unchanged (_validate_thinking rejects it elsewhere).
            **({"thinking": bool(spec["thinking"])} if "thinking" in spec else {}),
            # Only sent when the task sets it (validated to OpenAI
            # reasoning models by _validate_reasoning_effort).
            **({"reasoning_effort": str(spec["reasoning_effort"]).lower()}
               if spec.get("reasoning_effort") is not None else {}),
        )
        quote = budget.Quote(provider_name, model, task, tokens_in=prompt_est, tokens_out=max_tokens,
                             writes_cache=bool(cache_prefix))
        started = time.monotonic()

        gate = rate_gate.gate(provider_name, model)

        async def once() -> ChatResult:
            # Fewer at once while the provider is near its rate limit (rate_gate.py).
            async with gate:
                mark = rate_gate.CURRENT.set(gate)
                sent = time.monotonic()
                try:
                    reply = await budget.charged(quote, lambda: provider.chat(**kwargs), _used)
                    # How long a request takes and what it uses: the gate sends more at once
                    # while the limits have room, and the next plan starts from it.
                    gate.measured(task, time.monotonic() - sent, reply.prompt_tokens, reply.completion_tokens)
                except Exception as exc:
                    if rate_gate.is_rate_limited(exc):
                        gate.rate_limited(retry_policy.retry_after(exc))
                    elif rate_gate.is_timeout(exc):
                        gate.timed_out()  # a rented GPU queues instead of refusing
                    raise
                finally:
                    rate_gate.CURRENT.reset(mark)
            gate.recover()
            return reply

        async def send() -> ChatResult:
            nonlocal started
            try:
                async for attempt in self._make_retryer(task, provider_name, model):
                    with attempt:
                        started = time.monotonic()
                        reply = await once()
                        reply.attempts = attempt.retry_state.attempt_number
                        return reply
            except Exception as exc:
                if rate_gate.is_rate_limited(exc):
                    raise RateLimitedTooLongError(
                        f"{provider_name}/{model} kept refusing requests over its rate limit for "
                        f"{self._retry.get('rate_limit_patience_seconds', 3600)} s ({task})") from exc
                raise
            raise RuntimeError(f"LLM call for task '{task}' exhausted retries")

        # In a run of `cli ingest`, a reply this run already paid for is used again.
        request = {"task": task, "provider": provider_name, **{k: v for k, v in kwargs.items() if k != "timeout"}}
        result: ChatResult = await supervised.paid_call(
            request, send, pack=asdict,
            unpack=lambda saved: ChatResult(**{**saved, "cost_usd": 0.0}))
        elapsed = time.monotonic() - started
        result.requested_max_tokens = requested
        result.effective_max_tokens = max_tokens
        if result.reasoning_tokens:
            self._reasoning_by_task[task] = self._reasoning_by_task.get(task, 0) + result.reasoning_tokens
        fin = self._finish_by_task.setdefault(task, {})
        fin[str(result.finish_reason)] = fin.get(str(result.finish_reason), 0) + 1
        if result.attempts and result.attempts > 1:
            self._retries_by_task[task] = self._retries_by_task.get(task, 0) + result.attempts - 1
        # A call sitting near its deadline is the signal that precedes a
        # timeout-and-retry spiral. Without it, a healthy-but-slow run is
        # indistinguishable from a deadlocked one from the outside --
        # which is exactly how a working run got killed after an hour.
        self._warn_if_near_deadline(
            task=task, provider_name=provider_name, model=model,
            elapsed=elapsed, timeout=timeout, max_tokens=max_tokens,
            result=result,
        )
        if result.cost_usd is None:
            self.unpriced[task] = model
        if result.cost_usd:
            self._total_cost_usd += result.cost_usd
            self._cost_by_task[task] = self._cost_by_task.get(task, 0.0) + result.cost_usd
        self._calls_by_task[task] = self._calls_by_task.get(task, 0) + 1
        self._in_tokens_by_task[task] = (
            self._in_tokens_by_task.get(task, 0) + (result.prompt_tokens or 0)
        )
        self._seconds_by_task[task] = self._seconds_by_task.get(task, 0.0) + elapsed
        if result.completion_tokens:
            self._out_tokens_by_task.setdefault(task, []).append(
                result.completion_tokens
            )
        # Prompt-cache accounting. OpenAI reports prompt_tokens INCLUDING
        # the cached portion; Anthropic reports input_tokens EXCLUDING it.
        read = result.cache_read_tokens or 0
        write = result.cache_write_tokens or 0
        prompt = result.prompt_tokens or 0
        # DeepInfra is OpenAI-compatible: prompt_tokens includes cached.
        full = (prompt - read) if result.provider in ("openai", "deepinfra", "modal") else prompt
        self._cache_read_tokens += read
        self._cache_write_tokens += write
        self._input_full_tokens += max(0, full)
        return result

    def _warn_if_near_deadline(
        self,
        *,
        task: str,
        provider_name: str,
        model: str,
        elapsed: float,
        timeout: int,
        max_tokens: int,
        result: ChatResult,
    ) -> None:
        """Warn when a call is at genuine risk of timing out on a later attempt.

        The first version of this compared `elapsed > timeout * 0.5` and nothing
        else. That is output-blind, and it produced BOTH kinds of error:

        * False alarms on input-heavy tasks. `summary_evaluate` reached 59% of
          its budget while emitting only a few hundred tokens -- the time went
          into prefilling a large prompt, not into slow decoding. Nothing was
          wrong, but it looked identical to the pathology that cost 45 minutes.
        * Silence on the case that actually matters. A task that returns a SHORT
          reply quickly can still be one long reply away from its deadline. At
          25% of a 60s budget for 200 tokens, a full 8,192-token reply would
          need ~20 minutes -- the flat rule says nothing.

        So split elapsed into prefill and decode, measure the decode rate that
        was actually achieved, and project what a MAXIMUM-length reply would
        have cost at that rate. Warn when the projection exceeds the timeout --
        i.e. when this task, on this model, right now, cannot reliably produce
        the output it is configured to be allowed to produce.

        Prefill is estimated rather than measured (no provider reports the
        split). The constant is deliberately conservative: overestimating
        prefill throughput attributes more time to decode, which makes the
        projection larger and the warning more eager. Erring toward a spurious
        warning is the right trade -- the failure this guards against is silent.
        """
        if not timeout:
            return

        prompt_tokens = result.prompt_tokens or 0
        completion_tokens = result.completion_tokens or 0

        # No usage reported (some providers/paths omit it) -- fall back to the
        # old flat rule rather than skipping the check entirely.
        if not completion_tokens:
            if elapsed > timeout * 0.5:
                log.warning(
                    "slow call task=%s provider=%s model=%s took %.0fs "
                    "(%.0f%% of its %ds timeout; no usage reported)",
                    task, provider_name, model, elapsed,
                    100.0 * elapsed / timeout, timeout,
                )
            return

        prefill_s = min(prompt_tokens / _PREFILL_TOKENS_PER_S, elapsed * 0.9)
        overhead_s = min(_FIXED_OVERHEAD_S, max(elapsed - prefill_s - 1e-3, 0.0))
        decode_s = max(elapsed - prefill_s - overhead_s, 1e-3)

        # Is this sample big enough to extrapolate from? Two independent ways it
        # can fail, and both were hit in practice:
        #
        #  * Too few tokens. A short reply is mostly TIME-TO-FIRST-TOKEN --
        #    connection, queueing, scheduling -- a FIXED cost, not a per-token
        #    one. Live: table_concept_grouping returned 67 tokens in 7s and was
        #    reported as "10 tok/s, needs 200s" for a task needing 13.7 tok/s
        #    that clears it several times over.
        #  * Too little decode time. `_FIXED_OVERHEAD_S` is an estimate, not a
        #    measurement. When decoding only spans a few seconds, being wrong
        #    about it by a couple of seconds swings the computed rate several
        #    fold; over tens of seconds the same error is a few percent.
        #
        # Skipping both costs nothing. A task whose replies stay short is not at
        # risk of a LENGTH-driven timeout, and the first reply long enough to
        # matter is also long enough to measure -- the check self-activates
        # exactly when output size becomes the thing worth checking.
        if completion_tokens < _MIN_TOKENS_TO_RATE or decode_s < _MIN_DECODE_S:
            return

        decode_rate = completion_tokens / decode_s
        projected = prefill_s + overhead_s + (max_tokens / decode_rate)

        if projected <= timeout:
            return

        log.warning(
            "task=%s provider=%s model=%s is under-budgeted: took %.0fs for "
            "%d in / %d out (%.0f tok/s decode). A full %d-token reply would "
            "need ~%.0fs, over the %ds timeout -- raise timeout to >=%d or "
            "lower max_tokens.",
            task, provider_name, model, elapsed,
            prompt_tokens, completion_tokens, decode_rate,
            max_tokens, projected, timeout, int(projected * 1.2) + 1,
        )

    def _preflight_size(
        self,
        task: str,
        model: str,
        *,
        system: str,
        user: str,
        cache_prefix: str | None,
        max_tokens: int,
    ) -> None:
        """Reject a prompt that cannot fit, before spending a request on it.

        Sizing is the caller's job -- batch the payload -- but when a caller
        gets it wrong this turns a provider 400 (which the dedup stage caught
        and swallowed, silently emitting un-deduplicated results) into a typed,
        non-retryable error naming the task and the overage.
        """
        window = context_window_for(model)
        budget = window - max_tokens
        if budget <= 0:  # max_tokens misconfigured above the window; let the API judge
            return
        prompt_tokens = count_tokens(system) + count_tokens(user)
        if cache_prefix:
            prompt_tokens += count_tokens(cache_prefix)
        if prompt_tokens > budget:
            raise PromptTooLargeError(
                f"task '{task}' prompt is {prompt_tokens:,} tokens but {model} "
                f"allows {budget:,} (context {window:,} minus max_tokens "
                f"{max_tokens:,}). Batch the payload before calling."
            )

    def _make_retryer(
        self, task: str = "", provider: str = "", model: str = ""
    ) -> tenacity.AsyncRetrying:
        max_attempts = int(self._retry.get("max_attempts", 5))
        # A refusal for the rate limit is not a failure of the request: it is
        # tried again (more slowly, see rate_gate.py) for up to
        # `rate_limit_patience_seconds`, and does not count towards max_attempts.
        patience = float(self._retry.get("rate_limit_patience_seconds", 3600))
        failures = {"other": 0, "limited_since": None}

        def _log_retry(retry_state: tenacity.RetryCallState) -> None:
            # Surface otherwise-silent transient failures + backoff — especially
            # provider 429 rate limits (e.g. Anthropic RateLimitError) that made a
            # run look "stuck" with no visibility. `before_sleep` fires only when a
            # retry is scheduled. WARNING level so it shows without explicit logging
            # config (Python's last-resort handler prints WARNING+ to stderr).
            exc = retry_state.outcome.exception() if retry_state.outcome else None
            sleep_s = getattr(retry_state.next_action, "sleep", 0.0)
            if rate_gate.is_rate_limited(exc):
                log.warning("rate limited task=%s provider=%s model=%s try=%d wait=%.1fs (sending fewer at once; "
                            "not counted as a failed attempt)", task, provider, model, retry_state.attempt_number,
                            sleep_s)
                return
            log.warning(
                "retry task=%s provider=%s model=%s attempt=%d/%d err=%s wait=%.1fs",
                task, provider, model, failures["other"], max_attempts,
                (f"{type(exc).__name__}: {exc}"[:160] if exc else "?"), sleep_s,
            )


        def _stop(retry_state: tenacity.RetryCallState) -> bool:
            exc = retry_state.outcome.exception() if retry_state.outcome else None
            if rate_gate.is_rate_limited(exc):
                since = failures["limited_since"] = failures["limited_since"] or time.monotonic()
                return time.monotonic() - since >= patience
            failures["limited_since"] = None
            failures["other"] += 1
            return failures["other"] >= max_attempts

        return tenacity.AsyncRetrying(
            stop=_stop,
            wait=_wait_as_told(tenacity.wait_exponential(
                multiplier=float(self._retry.get("initial_wait_seconds", 1)),
                max=float(self._retry.get("max_wait_seconds", 30)),
            )),
            # Retrying a deterministic failure cannot succeed, it only
            # multiplies the time spent discovering that: a 400
            # context_length_exceeded was observed burning all five attempts.
            # PromptTooLargeError is ours and is equally deterministic.
            retry=tenacity.retry_if_exception(
                lambda exc: not isinstance(exc, PromptTooLargeError)
                and retry_policy.is_retryable(exc)
            ),
            reraise=True,
            before_sleep=_log_retry,
        )
