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
CONCURRENCY_HELP = ("Requests sent at the same time. Size it from your provider's rate limits "
                    "(scripts/tpm_check.py prints a value for each key); too high only causes rate-limit retries.")


@dataclass(frozen=True)
class Setting:
    key: str
    group: str
    kind: str  # text, email, choice, integer, number, boolean, ontology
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
        if self.kind == "ontology":  # {"folder": ..., "sha256": ...}: checked when it is used
            if not isinstance(value, dict) or set(value) != {"folder", "sha256"} or not all(
                    isinstance(v, str) and v for v in value.values()):
                raise ValueError(f"{self.label}: a folder and the hash of its merged.json")
            return value
        raise ValueError(f"{self.label}: unknown kind {self.kind}")


def _presets() -> tuple[str, ...]:
    """`configured`: config/models.yaml as it is. The others: the shipped presets."""
    names = sorted(p.name.removeprefix("models.").removesuffix(".example.yaml")
                   for p in (REPO_ROOT / "config").glob("models.*.example.yaml"))
    return ("configured", "groq-openai", *names)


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
]


def _ingestion_settings(config: dict[str, Any]) -> list[Setting]:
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
        Setting("ingestion.test_documents", INGESTION, "integer", "Documents in the test",
                "A larger corpus is tried with this many documents first.", low=1, high=100, section="Runs"),
        Setting("ingestion.test_in_working_copy_from", INGESTION, "number", "Test in the working copy from",
                "When the test covers at least this share of the documents, the full run continues from it "
                "(1.1: never).", low=0, high=1.1, section="Runs"),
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
    ]
    for key in sorted(config.get("concurrency") or {}):
        out.append(Setting(f"concurrency.{key}", INGESTION, "integer", key.replace("_", " "), CONCURRENCY_HELP,
                           low=1, high=512, section="Concurrency"))
    return out


def catalogue(group_names: tuple[str, ...], config: dict[str, Any]) -> list[Setting]:
    every = [*CHAT_SETTINGS, *(_ingestion_settings(config) if INGESTION in group_names else [])]
    return [s for s in every if s.group in group_names]


def default_of(key: str, config: dict[str, Any]) -> Any:
    if key == "models.preset":
        return "configured"
    if key.startswith(("profile.", "chat.")):
        return {"chat.hops": 2, "chat.max_cost_usd": 0.2, "chat.mode": "deep_research"}.get(key)
    node: Any = config
    for part in key.split("."):
        node = node.get(part) if isinstance(node, dict) else None
    return node


def describe(group_names: tuple[str, ...], config: dict[str, Any], stored: dict[str, Any]) -> list[dict[str, Any]]:
    return [s.describe(default_of(s.key, config)) | {"value": stored.get(s.key), "changed": s.key in stored}
            for s in catalogue(group_names, config)]


def validate(group_names: tuple[str, ...], config: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """`changes`: key -> new value (None: back to the default). Returns the checked
    values; ValueError lists every problem, and unknown keys are refused."""
    known = {s.key: s for s in catalogue(group_names, config)}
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
        if key in ("models.preset", "ingestion.keep_ontology") or key.startswith(("profile.", "chat.")):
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
    if name == "groq-openai":
        return REPO_ROOT / "config" / "models.example.yaml"
    path = REPO_ROOT / "config" / f"models.{name}.example.yaml"
    if name not in _presets() or not path.is_file():
        raise ValueError(f"There is no model preset {name}.")
    return path
