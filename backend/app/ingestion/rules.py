"""Which choices a run makes, and why.

Each choice comes from the first source that has one: this run, then the saved
setting, then (CHOOSE FOR ME only) the rules below. GUIDED never falls back to a
rule: it asks. Nothing here reads files, so every case can be tested directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

KEEP, EXPAND, PRUNE = "keep", "expand-only", "prune-expand"
FULL, SUBSET = "full", "subset"
GUIDED, CHOOSE_FOR_ME = "guided", "choose-for-me"
LOCAL, SERVER = "this computer", "this computer and a server"  # where the graph will be used


@dataclass
class Facts:
    documents: int = 0
    tokens_high: int = 0  # the high end of the estimate, so a doubtful corpus counts as large
    pdfs: int = 0
    tables: int = 0
    source_classes: int | None = None  # classes of the ontology, when known
    quota_bytes: int | None = None  # of the graph database, when known
    financial: bool = False
    prebuilt: str | None = None  # the prebuilt ontology used (title), when one is


@dataclass
class Choices:
    """What this run was told. None: not said."""
    ontology_mode: str | None = None
    corpus: str | None = None
    pdf_tables: bool | None = None
    subset_with_prune_confirmed: bool = False
    where: str | None = None


@dataclass
class Decisions:
    values: dict[str, Any] = field(default_factory=dict)
    record: list[dict[str, Any]] = field(default_factory=list)  # choice, value, source, why
    questions: list[str] = field(default_factory=list)  # still to be answered (GUIDED)
    warnings: list[str] = field(default_factory=list)

    def set(self, choice: str, value: Any, source: str, why: str) -> None:
        self.values[choice] = value
        self.record.append({"choice": choice, "value": value, "source": source, "why": why})


def decide(mode: str, facts: Facts, told: Choices, settings: dict[str, Any]) -> Decisions:
    """`settings`: the `ingestion` and `choose_for_me` blocks of config.yaml."""
    d = Decisions()
    saved, limits = settings.get("ingestion") or {}, settings.get("choose_for_me") or {}
    max_documents = int(limits.get("small_corpus_max_documents", 50))
    max_tokens = int(limits.get("small_corpus_max_tokens", 2_000_000))

    if facts.prebuilt and told.ontology_mode == PRUNE:
        raise ValueError(f"The {facts.prebuilt} is used as it is (keep) or with expand-only: pruning would remove the "
                         "classes it was chosen for")

    if not facts.documents:
        # Adding classes needs text. Classes found in the tables are added after they are loaded.
        keep = (told.ontology_mode or (KEEP if facts.prebuilt else saved.get("ontology_mode"))) == KEEP
        d.set("ontology_mode", KEEP, "this run" if told.ontology_mode == KEEP else "rule",
              "there are no documents to take classes from")
        d.set("corpus", FULL, "rule", "there are no documents")
        d.set("classes_from_tables", not keep, "rule", (
            f"the {facts.prebuilt} is used as it is" if facts.prebuilt and not told.ontology_mode else "Keep was chosen") if keep else "classes the tables need are added")
        d.set("pdf_tables", False, "rule", "there are no PDFs")
        d.set("table_mining", False, "rule", "there are no PDFs")
        _where(d, mode, told, settings)
        return d

    if facts.prebuilt and not told.ontology_mode:
        # The saved setting is for ontologies that still have to grow; this one is finished.
        if mode == CHOOSE_FOR_ME:
            d.set("ontology_mode", KEEP, "rule", f"the {facts.prebuilt} is ready to use as it is: no ontology is built, "
                                                 "so it costs nothing")
        else:
            d.questions.append("ontology_mode")
    elif mode == CHOOSE_FOR_ME and told.ontology_mode == PRUNE:
        raise ValueError("CHOOSE FOR ME never prunes the ontology; choose prune-expand in GUIDED")
    elif (value := told.ontology_mode) or (value := saved.get("ontology_mode")):
        if value not in (KEEP, EXPAND, PRUNE):
            raise ValueError(f"unknown ontology mode {value!r}")
        if mode == CHOOSE_FOR_ME and value == PRUNE:  # a saved setting: CHOOSE FOR ME never prunes
            d.set("ontology_mode", EXPAND, "rule", "CHOOSE FOR ME never removes classes (your saved setting "
                                                   "prune-expand applies in GUIDED)")
        else:
            d.set("ontology_mode", value, "this run" if told.ontology_mode else "settings", "chosen by the user")
    elif mode == CHOOSE_FOR_ME:
        d.set("ontology_mode", EXPAND, "rule", "no source class is removed without your choice")
    else:
        d.questions.append("ontology_mode")

    chosen = d.values.get("ontology_mode")
    size = f"{facts.documents} documents, up to {facts.tokens_high:,} tokens"
    small = facts.documents <= max_documents and facts.tokens_high <= max_tokens
    if chosen == KEEP:
        d.set("corpus", FULL, "rule", "the ontology is used as it is")
    elif told.corpus:
        if told.corpus not in (FULL, SUBSET):
            raise ValueError(f"unknown corpus choice {told.corpus!r}")
        d.set("corpus", told.corpus, "this run", "chosen by the user")
    elif mode == GUIDED:
        d.questions.append("corpus")
    elif chosen == PRUNE:
        d.set("corpus", FULL, "rule", "pruning from a sample would remove classes the other documents need")
    else:
        d.set("corpus", FULL if small else SUBSET, "rule",
              f"{size}; limits for the whole corpus: {max_documents} documents and {max_tokens:,} tokens")
    if chosen == PRUNE and d.values.get("corpus") == SUBSET and not told.subset_with_prune_confirmed:
        d.questions.append("confirm_prune_from_subset")

    tables = bool(told.pdf_tables) and facts.pdfs > 0
    d.set("pdf_tables", tables, "this run" if told.pdf_tables is not None else "rule",
          "chosen by the user" if told.pdf_tables is not None else "off unless you turn it on")
    d.set("table_mining", tables and facts.financial and chosen != KEEP, "rule",
          "only for financial documents with PDF tables")
    d.set("classes_from_tables", False, "rule", "classes come from the documents")

    if chosen == EXPAND or (facts.prebuilt and chosen == KEEP):
        d.warnings += large_ontology(facts, limits)
    _where(d, mode, told, settings)
    return d


def _where(d: Decisions, mode: str, told: Choices, settings: dict[str, Any]) -> None:
    """GUIDED step 11. A graph also used on a server must fit that server's
    database: its quota then counts (server.quota_mb), not this computer's."""
    if told.where:
        if told.where not in (LOCAL, SERVER):
            raise ValueError(f"unknown place {told.where!r}")
        d.set("where", told.where, "this run", "chosen by the user")
    elif mode == CHOOSE_FOR_ME:
        d.set("where", LOCAL, "rule", "publishing to a server is your decision, after the run")
    else:
        d.questions.append("where")


# Measured on two local databases: 15 KB per class with its indexes.
_BYTES_PER_CLASS = 15_000


def large_ontology(facts: Facts, limits: dict[str, Any]) -> list[str]:
    """Expand-only keeps every source class, which may be a lot."""
    n = facts.source_classes
    if n is None:
        return []
    size = n * _BYTES_PER_CLASS
    share = float(limits.get("large_ontology_quota_fraction", 0.25))
    # A prebuilt ontology is large on purpose and already compact: only its share of the space counts.
    many = n > int(limits.get("large_ontology_min_classes", 2000)) and not facts.prebuilt
    heavy = facts.quota_bytes is not None and size > share * facts.quota_bytes
    if not (many or heavy):
        return []
    of = (f", {size / facts.quota_bytes:.0%} of the database's space" if facts.quota_bytes
          else " (the database's space is not known)")
    if facts.prebuilt:
        return [f"The {facts.prebuilt} has {n:,} classes, about {size / 1e6:.0f} MB in the graph{of}, before your "
                "documents. Choose a server with more space, or your own ontology instead."]
    return [f"The source ontology has {n:,} classes and expand-only keeps them all: about {size / 1e6:.0f} MB{of}. "
            "Prune-expand would remove the unused ones; it is never chosen for you."]
