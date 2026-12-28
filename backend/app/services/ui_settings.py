"""Settings the UI may change, and nothing else.

Three groups, each in its own place:

* profile and CHAT: a small table next to the saved conversations
  (`chat_settings`), so CHAT works the same locally and on Render. The CHAT
  server refuses any other key.
* ingestion (local installs only): a table in the control database (`settings`),
  read by the ingestion service when it plans or starts a run. A run keeps the
  settings it started with (its folder has its own config.yaml and models.yaml).

Only differences from the defaults are stored: the defaults are config.yaml (or
config.example.yaml), so "restore defaults" removes the stored value. API keys are
never settings: they stay in .env.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.app.core.config import REPO_ROOT

PROFILE, CHAT, INGESTION = "profile", "chat", "ingestion"
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
# The answer modes /qa accepts (backend/app/api/qa.py, _VALID_MODES).
QA_MODES = ("simple_qa", "deep_research")


@dataclass(frozen=True)
class Setting:
    key: str
    group: str
    kind: str  # text, email, choice, integer, number, boolean, ontology, fractions, limits
    label: str
    help: str
    options: tuple[Any, ...] = ()
    low: float | None = None
    high: float | None = None
    nullable: bool = True  # empty: the default applies
    section: str = ""  # where the description of the field is shown
    extra: dict[str, Any] = field(default_factory=dict)

    def describe(self, default: Any) -> dict[str, Any]:
        return {"key": self.key, "group": self.group, "kind": self.kind, "label": self.label, "help": self.help,
                "options": list(self.options), "min": self.low, "max": self.high, "default": default,
                "section": self.section}

    def check(self, value: Any) -> Any:
        """The value as stored, or ValueError with what is wrong."""
        if value is None or value == "":
            if not self.nullable:
                raise ValueError(f"{self.label}: a value is needed")
            return None
        if self.kind in ("text", "email"):
            if not isinstance(value, str) or len(value) > 200:
                raise ValueError(f"{self.label}: text of at most 200 characters")
            value = value.strip()
            if self.kind == "email" and not _EMAIL.match(value):
                raise ValueError(f"{self.label}: not an email address")
            return value
        if self.kind == "choice":
            if value not in self.options:
                raise ValueError(f"{self.label}: one of {', '.join(map(str, self.options))}")
            return value
        if self.kind == "boolean":
            if not isinstance(value, bool):
                raise ValueError(f"{self.label}: true or false")
            return value
        if self.kind in ("integer", "number"):
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"{self.label}: a number")
            if self.kind == "integer" and value != int(value):
                raise ValueError(f"{self.label}: a whole number")
            value = int(value) if self.kind == "integer" else float(value)
            if (self.low is not None and value < self.low) or (self.high is not None and value > self.high):
                raise ValueError(f"{self.label}: from {self.low:g} to {self.high:g}")
            return value
        if self.kind == "fractions":  # "0.5, 0.8" or [0.5, 0.8]: shares of a limit, increasing
            items = value.split(",") if isinstance(value, str) else value
            if not isinstance(items, list) or not 1 <= len(items) <= 5:
                raise ValueError(f"{self.label}: one to five shares, such as 0.5, 0.8")
            try:
                out = sorted({float(str(x).strip()) for x in items})
            except ValueError:
                raise ValueError(f"{self.label}: shares are numbers, such as 0.5, 0.8") from None
            if any(not 0 < x <= 1 for x in out):
                raise ValueError(f"{self.label}: each share is above 0 and at most 1")
            return out
        if self.kind == "limits":  # "extract-entities=5, test: register-documents=1" or a mapping
            if isinstance(value, str):
                pairs = [p.rpartition("=") for p in value.split(",") if p.strip()]
                if any(not sep for _, sep, _ in pairs):
                    raise ValueError(f"{self.label}: step=USD pairs, such as extract-entities=5")
                value = {k.strip(): v.strip() for k, _, v in pairs}
            if not isinstance(value, dict) or not value:
                raise ValueError(f"{self.label}: step=USD pairs, such as extract-entities=5")
            steps = set(self.options)
            out = {}
            for name, usd in value.items():
                if name.removeprefix("test: ") not in steps:
                    raise ValueError(f"{self.label}: {name} is not a step. The steps are: {', '.join(sorted(steps))} "
                                     "(a test's step: test: and the name, such as test: extract-entities)")
                try:
                    out[name] = float(usd)
                except (TypeError, ValueError):
                    raise ValueError(f"{self.label}: {name} needs a number of USD") from None
                if not 0.01 <= out[name] <= 100000:
                    raise ValueError(f"{self.label}: {name}: from 0.01 to 100000 USD")
            return dict(sorted(out.items()))
        if self.kind == "ontology":  # {"folder": ..., "sha256": ...}: checked when it is used
            if not isinstance(value, dict) or set(value) != {"folder", "sha256"} or not all(
                    isinstance(v, str) and v for v in value.values()):
                raise ValueError(f"{self.label}: a folder and the hash of its merged.json")
            return value
        raise ValueError(f"{self.label}: unknown kind {self.kind}")


def _presets() -> tuple[str, ...]:
    """`configured`: config/models.yaml as it is. The others: the shipped presets."""
    names = sorted(_PRESET_NAMES.get(n, n) for n in (
        p.name.removeprefix("models.").removesuffix(".example.yaml")
        for p in (REPO_ROOT / "config").glob("models.*.example.yaml")))
    return ("configured", *names)


# File name -> preset name, where they differ (models.groq.example.yaml is "groq-openai").
_PRESET_NAMES = {"groq": "groq-openai"}


CHAT_SETTINGS = [
    Setting("profile.name", PROFILE, "text", "Your name", "Shown in the app only.", section="Profile"),
    Setting("profile.email", PROFILE, "email", "Email address",
            "Shown in the app only; nothing is sent to it.", section="Profile"),
    Setting("chat.mode", CHAT, "choice", "Answer mode", "The mode a new question starts with.", options=QA_MODES,
            section="Questions"),
    Setting("chat.top_k", CHAT, "integer", "Passages per answer",
            "How many passages an answer is written from. Empty: the mode's own default (30 for deep research, 20 "
            "for simple answers).", low=1, high=100,
            section="Questions"),
    Setting("chat.hops", CHAT, "integer", "Graph steps", "How far the graph walk goes from what the question names.",
            low=0, high=4, section="Questions"),
    Setting("chat.use_structured_data", CHAT, "boolean", "Use data tables",
            "Answer from the loaded data tables too. Empty: the server's setting (qa.use_structured_data).",
            section="Questions"),
    Setting("chat.max_cost_usd", CHAT, "number", "Most an answer may cost (USD)",
            "An answer stops before it costs more.", low=0.01, high=10, section="Questions"),
    Setting("chat.keyword_search", CHAT, "boolean", "Keyword search",
            "Also find passages by their words (BM25), one more vote in the ranking. Empty: the server's setting "
            "(qa.keyword_search).", section="Search"),
    Setting("chat.keyword_bridge", CHAT, "boolean", "Full text behind summaries",
            "Add the original passage behind each summary found. Empty: the server's setting (qa.keyword_bridge).",
            section="Search"),
    Setting("chat.structured_max_tables", CHAT, "integer", "Data tables per answer",
            "The most data tables one answer may read. Empty: the server's setting (qa.structured_max_tables).",
            low=1, high=10, section="Data tables"),
    Setting("chat.structured_max_rows", CHAT, "integer", "Table rows per answer",
            "The most rows of one table result an answer sees. Empty: the server's setting "
            "(qa.structured_max_rows).", low=1, high=500, section="Data tables"),
]

# CHAT settings the CHAT server applies to one answer (the request field of the
# same name); empty: config.yaml's qa value.
QA_REQUEST_KEYS = ("keyword_search", "keyword_bridge", "structured_max_tables", "structured_max_rows")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def _stage_names() -> tuple[str, ...]:
    from backend.app.ingestion.stages import COMMANDS

    return tuple(sorted(COMMANDS))


# A task's model may be changed to another priced model of the same provider:
# the task's other parameters (timeouts, output cap, response format) stay. The
# output cap is clamped to the new model's ceiling by the router.
_PROVIDER_MODELS = {
    "openai": lambda m: m.startswith(("gpt-", "o1", "o3", "o4")),
    "anthropic": lambda m: m.startswith("claude-"),
    # Groq's ids are lower case ("openai/gpt-oss-120b"); DeepInfra's start with an
    # upper-case organisation ("Qwen/...", "deepseek-ai/..." is the exception).
    "groq": lambda m: m.startswith(("llama-", "openai/gpt-oss", "qwen/")),
    "deepinfra": lambda m: "/" in m and not m.startswith(("openai/gpt-oss", "qwen/")),
}


def _task_models(provider: str, task: str) -> tuple[str, ...]:
    from backend.app.services.prices import PRICES

    fits = _PROVIDER_MODELS.get(provider)
    if fits is None:
        return ()
    vision = "vision" in task
    return tuple(sorted(m for m in PRICES if fits(m) and "embedding" not in m.lower()
                        and ("-VL-" in m) == vision))


def models_tasks(models: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The tasks whose model may be changed: not embeddings (the database is
    stamped with its embedding model) and not a rented GPU's model."""
    from backend.app.services.prices import is_rented

    out = {}
    for name, task in (models.get("tasks") or {}).items():
        if not isinstance(task, dict) or name == "embeddings" or not task.get("model") or is_rented(str(task["model"])):
            continue
        if _task_models(str(task.get("provider") or ""), name):
            out[name] = task
    return out


def _takes_reasoning_effort(provider: str, model: str) -> bool:
    from backend.app.services.llm_router import _anthropic_takes_effort, _openai_uses_completion_tokens

    return (_openai_uses_completion_tokens(model) if provider == "openai"
            else _anthropic_takes_effort(model) if provider == "anthropic" else False)


def apply_task_models(models_text: str, stored: dict[str, Any]) -> tuple[str, list[str]]:
    """models.yaml with the chosen task models; the text unchanged when none is
    chosen. Returns (text, notes): a choice for a task the preset gives another
    provider is not used, and says so."""
    import yaml

    chosen = {k.removeprefix("models.task."): v for k, v in stored.items() if k.startswith("models.task.") and v}
    if not chosen:
        return models_text, []
    models = yaml.safe_load(models_text) or {}
    tasks = models.get("tasks") or {}
    notes = []
    for name, model in sorted(chosen.items()):
        task = tasks.get(name)
        provider = str((task or {}).get("provider") or "")
        if not isinstance(task, dict) or model not in _task_models(provider, name):
            notes.append(f"{name}: {model} not used: this preset runs the task on {provider or 'no provider'}")
            continue
        if task.get("model") == model:
            continue
        task["model"] = model
        if "reasoning_effort" in task and not _takes_reasoning_effort(provider, model):
            task.pop("reasoning_effort")
        if provider == "deepinfra":  # prompts and thinking were chosen for the preset's model family
            task.pop("prompt_set", None)
            task.pop("thinking", None)
        notes.append(f"{name}: {model}")
    return yaml.safe_dump(models, sort_keys=False, allow_unicode=True), notes


def _ingestion_settings(config: dict[str, Any], models: dict[str, Any] | None = None) -> list[Setting]:
    out = [
        Setting("models.preset", INGESTION, "choice", "Model preset",
                "Which models a run uses. configured: config/models.yaml as it is. The keys each preset needs are "
                "set in .env, never here.", options=_presets(), nullable=False, section="Models"),
        Setting("ingestion.ontology_mode", INGESTION, "choice", "Ontology",
                "Automatic: GUIDED asks and CHOOSE FOR ME decides. keep: use it unchanged. expand-only: add classes, "
                "remove none. prune-expand: also remove classes the documents do not use.",
                options=("keep", "expand-only", "prune-expand"), section="Ontology"),
        Setting("ingestion.keep_ontology", INGESTION, "ontology", "Keep this ontology",
                "A run uses this reviewed ontology unless you choose another. If its merged.json has changed since, "
                "you are asked.", section="Ontology"),
        Setting("ingestion.max_cost_usd", INGESTION, "number", "Suggested spending limit (USD)",
                "Only suggested: every run asks for its limit.", low=0.01, high=100000, section="Runs"),
        Setting("ingestion.test_documents", INGESTION, "integer", "Sample size for the test run",
                "A larger corpus is tried on this many documents first.", low=1, high=100, section="Runs"),
        Setting("ingestion.test_in_working_copy_from", INGESTION, "number",
                "Keep the test's work when the sample is at least this share of the corpus",
                "When the test's sample is at least this share of the documents, the full run continues from the "
                "test's work instead of doing it again (1.1: never).", low=0, high=1.1, section="Runs"),
        Setting("choose_for_me.small_corpus_max_documents", INGESTION, "integer",
                "CHOOSE FOR ME: all documents up to",
                "Up to this many documents (and the tokens below) new classes come from all of them; above, from a "
                "chosen subset.", low=1, high=1_000_000, section="CHOOSE FOR ME"),
        Setting("choose_for_me.small_corpus_max_tokens", INGESTION, "integer", "CHOOSE FOR ME: all documents up to (tokens)",
                "See above.", low=1000, high=10**10, section="CHOOSE FOR ME"),
        Setting("evals.batch_size", INGESTION, "integer", "Questions per evaluation batch",
                "eval-questions runs this many questions per program.", low=1, high=500, section="Evaluation"),
        Setting("langsmith.user", INGESTION, "text", "LangSmith user",
                "Stamped on uploaded evaluations. Needs LANGSMITH_API_KEY in .env; without it nothing is sent.",
                section="Evaluation"),
        Setting("ingestion.warn_at", INGESTION, "fractions", "Spending warnings at",
                "Shares of the run's limit at which the log says how much is spent, such as 0.5, 0.8.",
                section="Budget"),
        Setting("ingestion.stage_limits_usd", INGESTION, "limits", "Limits of single steps (USD)",
                "step=USD pairs, such as extract-entities=5; pick a step from the list to add it. The test's steps "
                "count apart: test: extract-entities=1.", options=_stage_names(), section="Budget"),
        Setting("ingestion.gpu.review_idle_seconds", INGESTION, "integer", "GPU wait during a review (seconds)",
                "While a review waits for you, a rented GPU waits this long, then is released (0: at once).",
                low=0, high=3600, section="GPU"),
        Setting("server.quota_mb", INGESTION, "number", "Server database size limit (MB)",
                "For publishing to a server (YEGI_SERVER_DATABASE_URL in .env), such as Supabase: 500 on its free "
                "tier. A publish keeps room_share of it free, and keeps the replaced graph for Roll back only when "
                "both fit.", low=10, high=10**7, section="Server"),
        Setting("ingestion.log_level", INGESTION, "choice", "Log level of the steps",
                "How much the steps' programs log. Empty: as today (warnings and errors only).",
                options=LOG_LEVELS, section="Logs"),
    ]
    for name, task in sorted(models_tasks(models or {}).items()):
        out.append(Setting(f"models.task.{name}", INGESTION, "choice", name.replace("_", " "),
                           f"Another {task.get('provider')} model for this task (only those with a known price). "
                           "Its other parameters stay; the output cap is limited to the new model's.",
                           options=_task_models(str(task.get("provider")), name), section="Models per task",
                           extra={"default_model": task.get("model")}))
    # No concurrency settings: every run sizes its requests at once from the account's
    # rate limits and this machine (ingestion/concurrency.py), and adjusts them while
    # it runs (services/rate_gate.py).
    return out


def catalogue(group_names: tuple[str, ...], config: dict[str, Any],
              models: dict[str, Any] | None = None) -> list[Setting]:
    every = [*CHAT_SETTINGS, *(_ingestion_settings(config, models) if INGESTION in group_names else [])]
    return [s for s in every if s.group in group_names]


def default_of(key: str, config: dict[str, Any], models: dict[str, Any] | None = None) -> Any:
    if key == "models.preset":
        return "configured"
    if key.startswith("models.task."):
        return ((models or {}).get("tasks") or {}).get(key.removeprefix("models.task."), {}).get("model")
    if key.startswith("chat.") and key.removeprefix("chat.") in QA_REQUEST_KEYS:
        return (config.get("qa") or {}).get(key.removeprefix("chat."))
    if key.startswith(("profile.", "chat.")):
        return {"chat.hops": 2, "chat.max_cost_usd": 0.2, "chat.mode": "deep_research"}.get(key)
    node: Any = config
    for part in key.split("."):
        node = node.get(part) if isinstance(node, dict) else None
    return node


def describe(group_names: tuple[str, ...], config: dict[str, Any], stored: dict[str, Any],
             models: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    return [s.describe(default_of(s.key, config, models)) | {"value": stored.get(s.key), "changed": s.key in stored}
            for s in catalogue(group_names, config, models)]


def validate(group_names: tuple[str, ...], config: dict[str, Any], changes: dict[str, Any],
             models: dict[str, Any] | None = None) -> dict[str, Any]:
    """`changes`: key -> new value (None: back to the default). Returns the checked
    values; ValueError lists every problem, and unknown keys are refused."""
    known = {s.key: s for s in catalogue(group_names, config, models)}
    problems, out = [], {}
    for key, value in changes.items():
        if key not in known:
            problems.append(f"{key}: not a setting that can be changed here")
            continue
        try:
            out[key] = known[key].check(value)
        except ValueError as exc:
            problems.append(str(exc))
    if problems:
        raise ValueError("; ".join(problems))
    return out


def effective_config(config: dict[str, Any], stored: dict[str, Any]) -> dict[str, Any]:
    """config.yaml with the stored ingestion settings applied (not the preset or
    the kept ontology, which are not config.yaml entries)."""
    out = copy.deepcopy(config)
    for key, value in stored.items():
        if key in ("models.preset", "ingestion.keep_ontology") or key.startswith(
                ("profile.", "chat.", "models.", "concurrency.")):  # concurrency.*: saved before M7e; never used
            continue
        node = out
        *path, last = key.split(".")
        for part in path:
            node = node.setdefault(part, {})
        node[last] = value
    return out


def preset_file(name: str | None) -> Path | None:
    """The models file of a preset; None for the configured one."""
    if name in (None, "configured"):
        return None
    stem = {v: k for k, v in _PRESET_NAMES.items()}.get(name, name)
    path = REPO_ROOT / "config" / f"models.{stem}.example.yaml"
    if name not in _presets() or not path.is_file():
        raise ValueError(f"There is no model preset {name}.")
    return path
