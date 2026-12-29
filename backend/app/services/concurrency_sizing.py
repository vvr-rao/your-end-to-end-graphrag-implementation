"""Sizing the number of requests a stage sends at once, from the provider's
rate limits: one tiny probe request per model reads the limit headers, and each
stage's tasks (their typical request and reply sizes) turn that into a number.

Moved from scripts/tpm_check.py (which still prints the same report) so that
`cli ingest` sizes every run itself: see backend/app/ingestion/concurrency.py.

Reads only whether keys are present, never their values.
"""
from __future__ import annotations

import inspect
import time

from backend.app.core.config import get_settings
from backend.app.services.llm_router import _openai_uses_completion_tokens

# Stay well under the ceiling: bursts, retries and other traffic share the bucket.
TARGET_UTILISATION = 0.25


def _num(v) -> int | None:
    if v is None:
        return None
    s = str(v).strip()
    try:
        return int(s)
    except ValueError:
        pass
    mult = {"k": 1_000, "m": 1_000_000}
    if s and s[-1].lower() in mult:
        try:
            return int(float(s[:-1]) * mult[s[-1].lower()])
        except ValueError:
            return None
    return None


# Every concurrency knob that bounds LLM calls, and the models.yaml tasks that
# run under it. A stage is sized by the TIGHTEST of its tasks: one semaphore
# covers all of them, so a mini-model stage that also makes gpt-4.1 calls
# (extract-entities' orphan check; generate-artifacts' Insight / rollup) can
# only go as wide as gpt-4.1 allows.
#
# test_tpm_check.py asserts every task listed here exists in the shipped
# models presets, and that every task the stage's own modules call is listed.
STAGE_TASKS: dict[str, tuple[str, ...]] = {
    "summarization": (
        "evaluated_summary_chunk", "summary_question_gen", "summary_evaluate",
        "summary_revise", "document_subject",
    ),
    "chunk_classification": ("chunk_classification",),
    "class_proposal": ("class_proposal",),
    "dedup": ("match_dedup", "class_synonym_judge"),
    "table_mining": ("table_concept_grouping",),
    # prune-expand / extract-entities --structured-data: the table_profile
    # semaphore (concurrency.table_profile). table_refine / table_verify /
    # table_concept_map run one table at a time after loading -- no knob.
    "table_profile": ("table_profile", "table_lookups"),
    # extract-entities --structured-data / table-metadata-refine: tables refined
    # and verified at once (concurrency.table_refine); each makes its calls in turn.
    "table_refine": ("table_refine", "table_verify"),
    "entity_extraction": (
        "entity_extract", "concept_extract", "entity_validate",
        "relationship_extract", "relationship_verify",
        "relationship_orphan_check", "relationship_repair",
    ),
    "artifact_generation": (
        "artifact_chunk_extract", "artifact_chunk_extract_with_entities",
        "artifact_document_summary", "insight_gen",
        "artifact_merge", "artifact_merge_evaluate", "artifact_merge_revise",
        "summary_merge", "summary_merge_evaluate", "summary_merge_revise",
    ),
    # evaluate-queries and eval-questions: questions traced at once.
    "evaluation": (
        "judge_comprehensiveness", "judge_no_hallucination",
        "judge_gap_detection", "judge_consistency",
        "question_parse", "question_relations", "query_decompose", "entity_probes",
        "answer_simple_qa", "answer_deep_research", "table_query_select",
    ),
    # Building a prebuilt ontology: fresh descriptions of the kept classes.
    "class_descriptions": ("class_definition_writer",),
    # Search vectors: every step that embeds (documents, relationships, class
    # labels, questions). Its own model, so its own limits and gate.
    "embeddings": ("embeddings",),
}

# Every `concurrency:` setting: the stages above, the judges of a rented GPU,
# data-table queries (database only) and PDF table workers (memory only).
CONCURRENCY_KNOBS: tuple[str, ...] = (*STAGE_TASKS, "class_judges", "table_sql", "table_extraction",
                                      "table_page_vision")

# Stages that touch Postgres. They are sized by TPM/RPM like the rest; the DB
# only bounds the POOL (see db_pool_report), except for `_POOL_BOUND_STAGES`.
PHASE2_STAGES = ("entity_extraction", "artifact_generation", "evaluation")

# The rough input side of one call (a source window plus the prompt).
INPUT_TOKENS_PER_CALL = 12_000
# A task's typical reply when nothing better is known.
OUTPUT_TOKENS_PER_CALL = 3_000
MAX_SUGGESTION = 128
# Typical (input, output) tokens per call, rounded up from the per-task cost
# reports of the GPT-6 and Claude 5.5 runs of 2026-11-25/26 (router
# `by_task` in_tokens / out_tokens means; replies include thinking). Sizing
# uses min(max_tokens, typical output): `max_tokens` is a CEILING -- the
# Claude 5.5 preset sets 64,000 on every chat task because thinking counts
# against it -- and sizing on the ceiling suggested 1-3 workers for every
# Anthropic stage. A task missing here uses INPUT/OUTPUT_TOKENS_PER_CALL.
TYPICAL_CALL_TOKENS: dict[str, tuple[int, int]] = {
    "class_proposal": (28_000, 12_000),
    "match_dedup": (20_000, 12_000),
    "table_profile": (10_000, 10_000),
    "table_refine": (14_000, 10_000),
    "table_verify": (12_000, 4_000),
    "table_query_select": (100_000, 1_000),   # carries the candidate catalogs
    "answer_simple_qa": (30_000, 1_500),
    "question_parse": (3_000, 300),
    "question_relations": (3_000, 400),
    "query_decompose": (2_000, 200),
    "entity_probes": (2_000, 200),
    "answer_deep_research": (40_000, 6_000),
    "evaluated_summary_chunk": (12_000, 8_000),
    "summary_revise": (12_000, 8_000),
    # One batch of up to 100 passages or labels (embeddings.py); no output tokens.
    "embeddings": (30_000, 0),
}
# One QUESTION (eval-questions, evaluate-queries, a live query) is a chain of
# calls, not one call: measured 2026-12-05 on gpt-6 (OpenAI preset), simple_qa
# without tables: parse + relations + decompose (+ entity probes) + the answer,
# ~26k input tokens, ~12 s per question when nothing else runs -> one worker
# finishes ~5 questions a minute. A data-table question adds the selector twice
# (proposal + preview round). The `evaluation` stage is also bounded by that
# per-question load, so a lower-tier key is not told to run 30 at once.
QUESTION_CALLS: dict[str, int] = {
    "question_parse": 1, "question_relations": 1, "query_decompose": 1,
    "entity_probes": 1, "answer_simple_qa": 1,
}
QUESTION_STRUCTURED_CALLS: dict[str, int] = {"table_query_select": 2}
QUESTIONS_PER_WORKER_MINUTE = 5

# Tasks whose replies are LARGE (thousands of tokens of JSON per call).
# Many such calls at once throttle even with TPM to spare -- measured on
# gpt-4.1 at 32k output: the safe range was 12-16, where TPM alone would
# suggest 128 on a 30M-TPM account. Raise past this only incrementally,
# watching for 429s.
LARGE_CALL_TASKS = frozenset({"class_proposal", "match_dedup", "table_profile", "table_refine"})
LARGE_CALL_CAP = 16


def call_shape(task: str, spec: dict) -> tuple[int, int, bool]:
    """(input tokens, expected output tokens, large) for one call of `task`."""
    tin, tout = TYPICAL_CALL_TOKENS.get(task, (INPUT_TOKENS_PER_CALL, OUTPUT_TOKENS_PER_CALL))
    cap = int(spec.get("max_tokens") or 8192)
    return tin, min(cap, tout), task in LARGE_CALL_TASKS


def _task_specs() -> dict[str, dict]:
    return (get_settings().models_config.get("tasks") or {})


def _models_in_use() -> list[tuple[str, str]]:
    """Every distinct (provider, chat model) a stage in STAGE_TASKS routes to."""
    specs = _task_specs()
    seen: list[tuple[str, str]] = []
    for tasks in STAGE_TASKS.values():
        for t in tasks:
            spec = specs.get(t) or {}
            key = (spec.get("provider"), spec.get("model"))
            if key[0] and key[1] and key not in seen:
                seen.append(key)
    return seen


def is_embedding_model(model: str) -> bool:
    """The models.yaml `embeddings:` model, or one named like an embeddings model."""
    try:
        from backend.app.services.embeddings import configured_embedding

        if model == configured_embedding()["model"]:
            return True
    except Exception:
        pass
    return "embedding" in model.lower()


async def _probe_openai_compatible(client, provider: str, model: str) -> dict:
    # gpt-5.x / o-series reject `max_tokens` and non-default temperature.
    #
    # They are also REASONING models: a budget of 1 is spent entirely on
    # reasoning tokens and the call 400s with "Could not finish the message
    # because max_tokens or model output limit was reached", so the probe used
    # to report gpt-5.x as an error and silently omit its TPM/RPM from the gate
    # -- which matters, because summary_merge (the Summary rollup that runs in
    # generate-artifacts even without --rollup) is one of them. 16 is enough to
    # get a reply and still costs ~nothing. Measured 2026-09-27: gpt-5.4 then
    # reports 40M TPM / 15k RPM.
    if is_embedding_model(model):  # an embeddings model has no chat endpoint
        raw = await client.embeddings.with_raw_response.create(model=model, input="hi")
        h = raw.headers
        parsed = raw.parse()
        if inspect.isawaitable(parsed):
            parsed = await parsed
        usage = getattr(parsed, "usage", None)
        return {"tokens_in": int(getattr(usage, "prompt_tokens", 0) or 0), "tokens_out": 0,
                "tpm": _num(h.get("x-ratelimit-limit-tokens")),
                "rpm": _num(h.get("x-ratelimit-limit-requests"))}
    kw = ({"max_completion_tokens": 16}
          if provider == "openai" and _openai_uses_completion_tokens(model)
          else {"max_tokens": 1})
    raw = await client.chat.completions.with_raw_response.create(
        model=model, messages=[{"role": "user", "content": "hi"}], **kw,
    )
    h = raw.headers
    parsed = raw.parse()
    if inspect.isawaitable(parsed):  # the groq SDK's async raw response parses asynchronously
        parsed = await parsed
    usage = getattr(parsed, "usage", None)
    return {
        "tokens_in": int(getattr(usage, "prompt_tokens", 0) or 0),
        "tokens_out": int(getattr(usage, "completion_tokens", 0) or 0),
        "tpm": _num(h.get("x-ratelimit-limit-tokens")),
        # Groq's x-ratelimit-limit-requests is per DAY, not per minute --
        # dividing it as RPM would overstate headroom 1440x. Leave RPM unknown.
        "rpm": None if provider == "groq" else _num(h.get("x-ratelimit-limit-requests")),
    }


async def _probe_anthropic(client, model: str) -> dict:
    raw = await client.messages.with_raw_response.create(
        model=model, max_tokens=1, messages=[{"role": "user", "content": "hi"}],
    )
    h = raw.headers
    parsed = raw.parse()
    if inspect.isawaitable(parsed):
        parsed = await parsed
    usage = getattr(parsed, "usage", None)
    # Anthropic meters input and output tokens separately (ITPM / OTPM).
    return {
        "tokens_in": int(getattr(usage, "input_tokens", 0) or 0),
        "tokens_out": int(getattr(usage, "output_tokens", 0) or 0),
        "itpm": _num(h.get("anthropic-ratelimit-input-tokens-limit")),
        "otpm": _num(h.get("anthropic-ratelimit-output-tokens-limit")),
        "tpm": _num(h.get("anthropic-ratelimit-tokens-limit")),
        "rpm": _num(h.get("anthropic-ratelimit-requests-limit")),
    }


async def probe(provider: str, model: str) -> dict:
    """One tiny call; returns the model's limits, or an `error`."""
    s = get_settings()
    row: dict = {"provider": provider, "model": model}
    started = time.monotonic()
    try:
        if provider == "openai":
            if not s.openai_api_key:
                return {**row, "error": "OPENAI_API_KEY not set"}
            from openai import AsyncOpenAI
            client = AsyncOpenAI(api_key=s.openai_api_key, max_retries=0)
            row.update(await _probe_openai_compatible(client, provider, model))
        elif provider == "groq":
            if not s.groq_api_key:
                return {**row, "error": "GROQ_API_KEY not set"}
            from groq import AsyncGroq
            client = AsyncGroq(api_key=s.groq_api_key, max_retries=0)
            row.update(await _probe_openai_compatible(client, provider, model))
        elif provider == "anthropic":
            if not s.anthropic_api_key:
                return {**row, "error": "ANTHROPIC_API_KEY not set"}
            from anthropic import AsyncAnthropic
            client = AsyncAnthropic(api_key=s.anthropic_api_key, max_retries=0)
            row.update(await _probe_anthropic(client, model))
        elif provider in ("deepinfra", "modal"):
            # A rented GPU has no rate limit (its size is the limit). DeepInfra's
            # serverless models send no limit headers, but the account endpoint
            # says them (free, no tokens); otherwise a stated safe value.
            if is_rented(provider, model):  # no rate limit: the GPU's size is; it grows from the replies
                return {**row, "rented": True}
            if not s.deepinfra_api_key:
                return {**row, "error": "DEEPINFRA_API_KEY not set"}
            row.update(await _deepinfra_account_limits(s.deepinfra_api_key))
        else:
            return {**row, "error": f"unknown provider {provider!r}"}
    except Exception as exc:
        return {**row, "error": f"{type(exc).__name__}: {str(exc)[:70]}"}
    # How long the probe's round trip took: a measured lower bound of a request's
    # time, used until requests of the task itself are measured.
    row["seconds"] = round(time.monotonic() - started, 3)
    return row


# Where a provider reports no limit, a stated safe value is used instead.
DEEPINFRA_RATE_LIMIT_URL = "https://api.deepinfra.com/v1/me/rate_limit"


async def _deepinfra_account_limits(key: str, get=None) -> dict:
    """DeepInfra's per-model limits for this account: requests at once and tokens per
    minute (GET /v1/me/rate_limit; the key needs the account:read scope)."""
    import httpx

    if get is None:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.get(DEEPINFRA_RATE_LIMIT_URL, headers={"Authorization": f"Bearer {key}"})
    else:
        response = await get(DEEPINFRA_RATE_LIMIT_URL)
    response.raise_for_status()
    body = response.json()
    return {"concurrent": _num(body.get("rate_limit")), "tpm": _num(body.get("tpm_rate_limit"))}


def is_rented(provider: str, model: str) -> bool:
    """A model on a GPU rented for the run (a dedicated DeepInfra deployment, Modal):
    no rate limit; its requests at once grow from its replies."""
    from backend.app.services.prices import is_rented as rented_model

    return (provider == "modal" or "__DEEPINFRA_FLASH_MODEL__" in model or model.startswith("modal/")
            or rented_model(model))


def _short(n: float) -> str:
    return f"{n / 1e6:g}M" if n >= 1e6 else (f"{n / 1e3:g}k" if n >= 1e3 else f"{n:g}")


def suggest_why(limits: dict, output_tokens: int, input_tokens: int = INPUT_TOKENS_PER_CALL,
                large: bool = False, model: str = "", *, seconds: float = 60.0,
                util: float = TARGET_UTILISATION, large_cap: bool = True) -> tuple[int | None, str]:
    """suggest(), and what limited it, in words: "gpt-x TPM 2M".

    A slot sends 60 / `seconds` requests a minute (one a minute when nothing was
    measured), so n slots use n * 60 / seconds * tokens of a per-minute limit;
    n is the most that keeps that under `util` of each limit."""
    per_call = input_tokens + output_tokens
    turn = max(0.5, seconds) / 60.0  # minutes per request
    bounds: list[tuple[int, str]] = []
    if limits.get("itpm"):
        bounds.append((int(limits["itpm"] * util * turn / max(1, input_tokens)),
                       f"{model} input tokens per minute {_short(limits['itpm'])}"))
    if limits.get("otpm"):
        bounds.append((int(limits["otpm"] * util * turn / max(1, output_tokens)),
                       f"{model} output tokens per minute {_short(limits['otpm'])}"))
    if limits.get("tpm") and not (limits.get("itpm") or limits.get("otpm")):
        bounds.append((int(limits["tpm"] * util * turn / max(1, per_call)), f"{model} TPM {_short(limits['tpm'])}"))
    if limits.get("concurrent"):  # DeepInfra: requests in flight, not per minute
        bounds.append((int(limits["concurrent"] * util),
                       f"{model} {limits['concurrent']} requests at once ({util:.0%} of it)"))
    if not bounds:
        return None, "no rate limit known"
    if limits.get("rpm"):
        bounds.append((int(limits["rpm"] * util * turn), f"{model} RPM {_short(limits['rpm'])}"))
    if large and large_cap:
        bounds.append((LARGE_CALL_CAP, f"large replies (at most {LARGE_CALL_CAP} at once)"))
    bounds.append((MAX_SUGGESTION, f"the most YEGI sends ({MAX_SUGGESTION})"))
    n, why = min(bounds, key=lambda b: b[0])
    return max(1, n), why


def suggest(limits: dict, output_tokens: int, input_tokens: int = INPUT_TOKENS_PER_CALL,
            large: bool = False) -> int | None:
    """Workers one model's limits support for calls of this shape.

    Assumes each worker issues about one call a minute (heavy calls take tens
    of seconds) and aims at 25% of the limit, leaving room for bursts, retries
    and other traffic on the same key. Returns None when no token limit is
    known -- an unknown limit must not look like an unlimited one.
    """
    return suggest_why(limits, output_tokens, input_tokens, large)[0]


# Tasks that only run when structured data (data tables) is in use. The table
# selector's ~100k-token prompt would otherwise bind `evaluation` for users who
# never load a table.
STRUCTURED_ONLY_TASKS = frozenset({"table_query_select"})


def stage_suggestions(limits_by_model: dict[tuple[str, str], dict],
                      structured: bool = True, *, specs: dict[str, dict] | None = None,
                      stages: dict[str, tuple[str, ...]] | None = None,
                      shapes: dict[str, dict] | None = None, util: float = TARGET_UTILISATION,
                      large_cap: bool = True) -> dict[str, dict]:
    """Per stage: the suggestion, the task/model that binds it and why (`why`).
    `structured=False` leaves out STRUCTURED_ONLY_TASKS. `shapes`: seconds and
    tokens per request measured on earlier runs ("provider/model/task"), used
    instead of the typical tokens and one request a minute."""
    specs = _task_specs() if specs is None else specs
    out: dict[str, dict] = {}
    for stage, tasks in (STAGE_TASKS if stages is None else stages).items():
        best: dict | None = None
        unknown: list[str] = []
        for t in tasks:
            spec = specs.get(t)
            if not spec or (not structured and t in STRUCTURED_ONLY_TASKS):
                continue  # task not routed in this preset / not in use
            key = (spec.get("provider"), spec.get("model"))
            lim = limits_by_model.get(key) or {}
            tin, tout, large = call_shape(t, spec)
            seen = (shapes or {}).get(f"{key[0]}/{key[1]}/{t}") or {}
            seconds = 60.0
            if seen.get("n") and seen.get("seconds"):
                tin, tout = int(seen.get("tokens_in") or tin), int(seen.get("tokens_out") or tout)
                seconds = float(seen["seconds"])
            n, why = (None, "") if lim.get("error") else suggest_why(
                lim, tout, tin, large, str(key[1]), seconds=seconds, util=util, large_cap=large_cap)
            if n is not None and any(w in why for w in (" TPM ", " RPM ", "tokens per minute")):  # per-minute limits
                why += (f" at {util:.0%}; {t} measured {seconds:g} s and {tin + tout:,} tokens a request"
                        if seen.get("n") else f" at {util:.0%}; {t}: one request a minute assumed until measured")
            if n is None:
                unknown.append(f"{t} ({key[0]}/{key[1]})")
                continue
            if best is None or n < best["value"]:
                best = {"value": n, "task": t, "provider": key[0], "model": key[1], "why": why}
        if stage == "evaluation":
            q = question_bound(limits_by_model, specs, structured, util)
            if q and (best is None or q["value"] < best["value"]):
                best = q
        out[stage] = {**(best or {"value": None}), "unknown": unknown}
    return out


def question_bound(limits_by_model: dict[tuple[str, str], dict], specs: dict,
                   structured: bool = True, util: float = TARGET_UTILISATION) -> dict | None:
    """Questions at once that each model's limits carry, when one worker runs
    QUESTIONS_PER_WORKER_MINUTE whole questions a minute (every call of the
    chain, per model). None when no model of the chain has a known limit."""
    calls = dict(QUESTION_CALLS)
    if structured:
        calls.update(QUESTION_STRUCTURED_CALLS)
    per_model: dict[tuple[str, str], list[int]] = {}
    for task, n in calls.items():
        spec = specs.get(task)
        if not spec:
            continue
        tin, tout, _ = call_shape(task, spec)
        acc = per_model.setdefault((spec.get("provider"), spec.get("model")), [0, 0, 0])
        acc[0] += n * tin
        acc[1] += n * tout
        acc[2] += n
    best: dict | None = None
    for key, (tin, tout, reqs) in per_model.items():
        lim = limits_by_model.get(key) or {}
        if lim.get("error"):
            continue
        rate = QUESTIONS_PER_WORKER_MINUTE
        bounds = []
        if lim.get("itpm"):
            bounds.append(lim["itpm"] * util / max(1, tin * rate))
        if lim.get("otpm"):
            bounds.append(lim["otpm"] * util / max(1, tout * rate))
        if lim.get("tpm") and not (lim.get("itpm") or lim.get("otpm")):
            bounds.append(lim["tpm"] * util / max(1, (tin + tout) * rate))
        if not bounds:
            continue
        if lim.get("rpm"):
            bounds.append(lim["rpm"] * util / max(1, reqs * rate))
        n = max(1, min(int(min(bounds)), MAX_SUGGESTION))
        if best is None or n < best["value"]:
            best = {"value": n, "task": "one whole question (parse ... answer)",
                    "provider": key[0], "model": key[1],
                    "why": f"{key[1]} limits for whole questions ({QUESTIONS_PER_WORKER_MINUTE} a minute each)"}
    return best



# Measured on this project: one table_extract_worker subprocess (125-page
# pharma label, vision ON) peaks around 152 MB RSS. 200 MB is that plus margin,
# since a PDF with large page rasters costs several times the average.
_TABLE_WORKER_MB = 200
# Never plan to consume the last of RAM: the pipeline itself, Postgres client
# buffers and the OS page cache all need room, and on a swapless box an OOM is
# a hard kill rather than a slowdown.
_RESERVE_MB = 600
# Whole-page vision calls in flight inside ONE worker
# (concurrency.table_page_vision). A waiting call holds its base64 page PNG
# (~0.05 MB at 150 dpi) plus request/response buffers; pages are rendered one
# at a time per worker, so the ~51 MB render spike does not multiply. 5 MB per
# call is that with a wide margin. Capped at 8: serverless Qwen3-VL kept ~33
# tok/s per stream at 8 in flight (2026-10-24), not measured beyond.
_PAGE_VISION_MB = 5
_PAGE_VISION_MAX = 8
_TABLE_WORKERS_MAX = 8


def table_concurrency_for_budget(budget_mb: int) -> tuple[int, int]:
    """(concurrency.table_extraction, concurrency.table_page_vision) for a
    memory budget. Each worker costs _TABLE_WORKER_MB plus _PAGE_VISION_MB per
    page call it keeps in flight; the most pages per worker that still leave
    room for one worker wins, then as many such workers as fit."""
    for pages in (_PAGE_VISION_MAX, 4, 2, 1):
        workers = budget_mb // (_TABLE_WORKER_MB + pages * _PAGE_VISION_MB)
        if workers >= 1:
            return min(_TABLE_WORKERS_MAX, workers), pages
    return 1, 1


