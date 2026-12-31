"""Are the keys a model preset needs set, accepted, and offered every model it uses?

Each provider is asked with its free list-models request (no tokens). A key is
never shown, logged or returned, not even partly: results carry only the
provider, a status and the models the key is not offered. The SHA-256 of a key
is kept (never the key) so that a Resume can tell the container still has the
key that was refused before: `.env` is read when a container is created, so a
key edited there reaches the service only after `docker compose up -d`.

Statuses: ``missing`` (no key in the container), ``refused`` (the provider
rejects the key), ``no_access`` (accepted, but a model the preset uses is not
offered to it), ``unreachable`` (no answer; nothing is known), ``ok``.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from backend.app.services.prices import is_rented

# What each provider's key is called in .env, and its free model list.
PROVIDERS: dict[str, dict[str, str]] = {
    "openai": {"env": "OPENAI_API_KEY", "attr": "openai_api_key", "name": "OpenAI",
               "url": "https://api.openai.com/v1/models"},
    "anthropic": {"env": "ANTHROPIC_API_KEY", "attr": "anthropic_api_key", "name": "Anthropic",
                  "url": "https://api.anthropic.com/v1/models?limit=1000"},
    "groq": {"env": "GROQ_API_KEY", "attr": "groq_api_key", "name": "Groq",
             "url": "https://api.groq.com/openai/v1/models"},
    # /v1/models answers a key without the models:read scope as an anonymous caller,
    # so the key itself is checked with /v1/me (scope account:read).
    "deepinfra": {"env": "DEEPINFRA_API_KEY", "attr": "deepinfra_api_key", "name": "DeepInfra",
                  "url": "https://api.deepinfra.com/v1/models", "account": "https://api.deepinfra.com/v1/me"},
}

# Every message about a key ends with this: the container reads .env when it is created.
HOW_TO_FIX = "Edit .env, run `docker compose up -d`, then press Check again (or Resume for a paused run)."
STALE = ("This service still has the same key that was refused before. If you already changed it in .env, the "
         "container still has the old value: run `docker compose up -d`, then press Check again (or Resume).")

Get = Callable[[str, dict[str, str]], Awaitable[tuple[int, Any]]]


@dataclass
class KeyStatus:
    provider: str
    status: str
    message: str
    models: list[str] = field(default_factory=list)  # the preset's models on this provider
    not_offered: list[str] = field(default_factory=list)
    fingerprint: str = ""  # SHA-256 of the key; never sent to the browser

    def public(self) -> dict[str, Any]:
        out = asdict(self)
        out.pop("fingerprint")
        return out


# The tasks a question can use (services/retrieval.py, structured/retrieval_step.py,
# conversations): CHAT needs the keys of these only, not those of building a graph.
CHAT_TASKS = ("question_parse", "question_relations", "concept_expansion", "query_decompose", "retrieval_rounds_plan",
              "entity_probes", "answer_simple_qa", "answer_deep_research", "follow_up_resolution",
              "answer_conversation_turn", "table_query_select")


def missing(models_config: dict[str, Any], settings: Any, tasks: tuple[str, ...]) -> list[str]:
    """The names of the keys these tasks (and embeddings) need that are not set. A
    provider whose fallback has a key is not needed. Asks nobody."""
    def unset(provider: Any) -> bool:
        info = PROVIDERS.get(str(provider))
        value = str(getattr(settings, info["attr"], None) or "") if info else "not one this check knows"
        return not value.strip() or is_placeholder(value)

    every = models_config.get("tasks") or {}
    specs = [every[t] for t in tasks if isinstance(every.get(t), dict) and every[t].get("enabled") is not False]
    specs.append(models_config.get("embeddings") or {"provider": "openai"})
    return sorted({PROVIDERS[s["provider"]]["env"] for s in specs if s.get("provider") in PROVIDERS
                   and unset(s["provider"]) and (not s.get("fallback_provider") or unset(s["fallback_provider"]))})


def needs(models_config: dict[str, Any]) -> dict[str, set[str]]:
    """The providers a preset uses, with the models it asks each for. Rented GPU
    models (a dedicated DeepInfra deployment, Modal) are not in any list before the
    rental: their provider's key is checked, not the model."""
    out: dict[str, set[str]] = {}

    def add(spec: Any) -> None:
        if not isinstance(spec, dict) or spec.get("enabled") is False:
            return
        provider, model = spec.get("provider"), spec.get("model")
        if provider == "modal" or not provider:
            return  # Modal's key is made when the GPU is rented
        out.setdefault(str(provider), set())
        if model and not is_rented(str(model)) and not str(model).startswith("__"):
            out[str(provider)].add(str(model))
        if spec.get("fallback_provider"):
            out.setdefault(str(spec["fallback_provider"]), set())

    for spec in (models_config.get("tasks") or {}).values():
        add(spec)
    add(models_config.get("embeddings") or {"provider": "openai", "model": "text-embedding-3-small"})
    return out


def is_placeholder(key: str) -> bool:
    """An example value, not a key: "sk-...", "gsk_...", "<your key>", "changeme"."""
    k = key.strip()
    return (k.endswith("...") or k.endswith("…") or (k.startswith("<") and k.endswith(">"))
            or k.lower() in {"changeme", "your-key", "your_key", "xxx", "none", "todo"})


def fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


async def _httpx_get(url: str, headers: dict[str, str]) -> tuple[int, Any]:
    import httpx

    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.get(url, headers=headers)
    try:
        body = response.json()
    except ValueError:
        body = None
    return response.status_code, body


# The SDKs' own base-URL variables: a test (or a proxy) points every request elsewhere.
BASE_URL_ENV = {"openai": ("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                "anthropic": ("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
                "groq": ("GROQ_BASE_URL", "https://api.groq.com")}


def _url(provider: str, kind: str = "url") -> str:
    url = PROVIDERS[provider][kind]
    if provider in BASE_URL_ENV and (base := os.environ.get(BASE_URL_ENV[provider][0])):
        url = base.rstrip("/") + url.removeprefix(BASE_URL_ENV[provider][1])
    return url


def _headers(provider: str, key: str) -> dict[str, str]:
    if provider == "anthropic":
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}
    return {"Authorization": f"Bearer {key}"}


async def _listed(provider: str, key: str, get: Get) -> tuple[int, set[str]]:
    """(HTTP status, model ids offered). Anthropic's list comes in pages."""
    url, ids = _url(provider), set()
    for _ in range(20):
        code, body = await get(url, _headers(provider, key))
        if code != 200 or not isinstance(body, dict):
            return code, ids
        ids |= {str(m.get("id")) for m in body.get("data") or [] if isinstance(m, dict)}
        if provider != "anthropic" or not body.get("has_more") or not body.get("last_id"):
            break
        url = f"{_url(provider)}&after_id={body['last_id']}"
    return 200, ids


async def check_one(provider: str, key: str | None, models: set[str], *, get: Get = _httpx_get) -> KeyStatus:
    info = PROVIDERS.get(provider)
    name = info["name"] if info else provider
    wanted = sorted(models)
    if info is None:
        return KeyStatus(provider, "ok", f"{name}: not checked (no free model list).", wanted)
    if not key or is_placeholder(key):
        what = "is still the example value from .env.example" if key else "is not set in this service"
        return KeyStatus(provider, "missing", f"{name}: {info['env']} {what}. {HOW_TO_FIX}", wanted)
    mark = fingerprint(key)
    try:
        if "account" in info:
            code, _ = await get(info["account"], _headers(provider, key))
            # 403 here names a missing account:read scope: the key itself was accepted.
            if code == 401:
                return KeyStatus(provider, "refused", f"{name} refused {info['env']}. {HOW_TO_FIX}", wanted,
                                 fingerprint=mark)
        code, offered = await _listed(provider, key, get)
    except Exception as exc:  # network: nothing is known about the key
        return KeyStatus(provider, "unreachable", f"{name} did not answer ({type(exc).__name__}). Check this "
                         "computer's internet connection, then press Check again.", wanted, fingerprint=mark)
    if code in (401, 403):
        return KeyStatus(provider, "refused", f"{name} refused {info['env']}. {HOW_TO_FIX}", wanted,
                         fingerprint=mark)
    if code != 200:
        return KeyStatus(provider, "unreachable", f"{name} answered {code} to its model list; nothing is known "
                         "about the key. Press Check again later.", wanted, fingerprint=mark)
    missing = [m for m in wanted if m not in offered]
    if missing:
        return KeyStatus(provider, "no_access", f"{name} accepts {info['env']} but does not offer it "
                         f"{', '.join(missing)}. Use a key with access, or another preset. {HOW_TO_FIX}",
                         wanted, missing, mark)
    return KeyStatus(provider, "ok", f"{name}: the key works and is offered every model the preset uses.",
                     wanted, fingerprint=mark)


async def check(models_config: dict[str, Any], settings: Any, *, get: Get = _httpx_get) -> list[KeyStatus]:
    wanted = needs(models_config)
    rows = await asyncio.gather(*(check_one(p, getattr(settings, PROVIDERS[p]["attr"], None) if p in PROVIDERS
                                            else None, m, get=get) for p, m in sorted(wanted.items())))
    return list(rows)


def refusal(rows: list[KeyStatus], before: dict[str, str] | None = None) -> str | None:
    """Why a run may not plan, start or resume; None when every key is OK. `before`:
    provider -> fingerprint of a key refused at an earlier check (Resume)."""
    bad = [r for r in rows if r.status != "ok"]
    if not bad:
        return None
    lines = [r.message for r in bad]
    if before and not any(STALE in line for line in lines) and any(
            r.status == "refused" and before.get(r.provider) == r.fingerprint for r in bad):
        lines.append(STALE)
    return "The model preset's keys are not all usable:\n" + "\n".join(f"  {line}" for line in lines)


def mark_stale(rows: list[KeyStatus], before: dict[str, str]) -> None:
    """A key refused again with the same fingerprint: the container was not
    recreated after .env changed (or the key in .env is still the refused one)."""
    for r in rows:
        if r.status == "refused" and r.fingerprint and before.get(r.provider) == r.fingerprint:
            r.message = f"{r.message} {STALE}"


def main() -> int:
    """`python -m backend.app.services.key_check`: the keys of the models file in use,
    without a database (the setup command checks them before the stack starts)."""
    from backend.app.core.config import get_settings

    settings = get_settings()
    rows = asyncio.run(check(settings.models_config, settings))
    for row in rows:
        print(row.message.split(HOW_TO_FIX)[0].strip() if row.status != "ok" else row.message)
    return 1 if any(row.status != "ok" for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
