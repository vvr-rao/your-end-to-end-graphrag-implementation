"""What a run will probably cost. Nothing is sent to a provider for this.

The token counts come from earlier builds: how many tokens each task read and
wrote for each token of the documents, for each data table, or per run. They are
priced with the models you chose. Finished runs of your own correct them.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from backend.app.ingestion.rules import KEEP, SUBSET
from backend.app.ingestion.stages import TEST
from backend.app.services.dedicated_model import PLACEHOLDER
from backend.app.services.prices import is_rented, price_of

EMBEDDING = "embeddings"


@dataclass(frozen=True)
class Use:
    """Tokens (read, written) of one task."""
    per_token: tuple[float, float] = (0, 0)  # for each token of the documents
    once: tuple[float, float] = (0, 0)
    cached: bool = False  # its result is kept on this computer, so a repeated corpus costs nothing


# Six builds with the OpenAI preset, December 2026: 10,000 to 842,000 document tokens.
SUMMARIES = {
    "document_subject": Use((0.08, 0.003), cached=True),
    "evaluated_summary_chunk": Use((1.1, 0.75), cached=True),
    "summary_question_gen": Use((1.0, 0.22), cached=True),
    "summary_evaluate": Use((1.9, 0.3), cached=True),
    "summary_revise": Use((2.0, 0.8), cached=True),
}
CLASSES = {
    "compact_description": Use(once=(76_000, 24_000), cached=True),
    "chunk_classification": Use((1.3, 0.28), (10_000, 2_000)),
    "class_proposal": Use((7.1, 2.9), (60_000, 5_000)),
    "match_dedup": Use((2.1, 0.9), (20_000, 10_000)),
    "class_synonym_judge": Use((0.05, 0.02)),
    "classification_audit": Use((0.03, 0.02)),
    "concept_grouping": Use((0.02, 0.007), (2_000, 400)),
    "concept_head_judge": Use((0.11, 0.055), (2_000, 1_000)),
    "endpoint_class_review": Use((0.01, 0.005), (1_000, 200)),
    "source_class_relation_judge": Use(once=(2_000, 3_000), cached=True),
}
EXTRACTION = {
    "entity_extract": Use((4.5, 1.5)),
    "concept_extract": Use((3.2, 0.7)),
    "concept_kind_judge": Use((0.11, 0.047)),
    "relationship_extract": Use((6.0, 3.8)),
    "relationship_orphan_check": Use((6.0, 0.33)),
    "relationship_verify": Use((1.5, 0.65)),
}
ARTIFACTS = {
    "artifact_chunk_extract_with_entities": Use((1.7, 1.85)),
    "summary_merge": Use((0.01, 0.007)),
    "summary_merge_evaluate": Use((0.05, 0.001)),
    "summary_merge_revise": Use((0.03, 0.014)),
}
PLACES = {"geographic_containment": Use((0.015, 0.035), (1_000, 1_000))}
ALIASES = {"alias_judge": Use((0.045, 0.002), (3_000, 100))}
# Assumed, not measured: half the pages of a PDF have a table, and a page is 700 tokens.
PDF_TABLES = {"table_extract_page_vision": Use((1.8, 1.4), cached=True)}

# For each data table. They vary a lot with the number of columns.
TABLE_PROFILE = {"table_profile": Use(once=(9_000, 8_000), cached=True), "table_lookups": Use(once=(3_000, 300), cached=True)}
TABLE_LOAD = {"table_refine": Use(once=(20_000, 12_000), cached=True), "table_verify": Use(once=(40_000, 2_000), cached=True),
              "table_concept_map": Use(once=(3_000, 700))}
TABLE_CLASSES = {"class_proposal": Use(once=(15_000, 5_000)), "match_dedup": Use(once=(5_000, 3_000))}
# For each test question, without and with data tables.
QUESTION = {"question_parse": Use(once=(2_000, 500)), "answer_simple_qa": Use(once=(15_000, 1_500))}
QUESTION_TABLES = {"table_query_select": Use(once=(90_000, 1_500))}

# The same text is more tokens for Claude, and its replies were longer.
_PROVIDER = {"anthropic": (1.6, 1.2)}
_LOW, _HIGH = 0.6, 1.8
# Of the corpus, when new classes come from a chosen subset: it is chosen later.
_SUBSET = (0.15, 0.35, 0.7)


def estimate(plan: dict[str, Any], items: list[dict[str, Any]], models: dict[str, Any],
             past: dict[str, float] | None = None) -> dict[str, Any]:
    """USD per step (low, expected, high) and in total. `past`: see `corrections`."""
    ok = [i for i in items if i["status"] == "eligible"]
    tokens = _tokens(ok)
    pdf = _tokens([i for i in ok if i["kind"] == "pdf"])
    few = ok[:plan["test_documents"]] if plan["test_run"] else []
    tables = plan["data_tables"]
    p = _Pricing(models)
    expands = plan["ontology_mode"] != KEEP
    share = _SUBSET if plan["corpus"] == SUBSET else (1.0, 1.0, 1.0)

    if expands and ok:
        part = tuple(t * s for t, s in zip(tokens, share, strict=True))
        p.add("expand-ontology", SUMMARIES | CLASSES, part)
        p.embed("expand-ontology", part, 1.5)
        if plan["pdf_tables"]:
            p.add("expand-ontology", PDF_TABLES, tuple(t * s for t, s in zip(pdf, share, strict=True)))
        p.add("expand-ontology", TABLE_PROFILE, times=tables)
    rest = tuple(t * (1 - s) for t, s in zip(tokens, share, strict=True)) if expands else tokens
    # A test in the working copy is the first part of the run: the rest only adds
    # the other documents. In a separate copy, the run does all of them again.
    rest_docs = ok[len(few):] if plan.get("test_in_working_copy") else ok
    for prefix, docs, n in ((TEST, few, 1), ("", rest_docs, max(0, tables - bool(few)))) if plan["test_run"] else (("", ok, tables),):
        part = _tokens(docs)
        if docs:
            p.embed(prefix + "register-documents", part, 1.5)
            p.add(prefix + "extract-entities", EXTRACTION, part)
            p.add(prefix + "enrich-geo", PLACES, part)
            p.add(prefix + "generate-artifacts", ARTIFACTS, part)
            p.embed(prefix + "generate-artifacts", part, 0.6)
        if tables:
            p.add(prefix + "load-tables", (TABLE_LOAD if expands and ok else TABLE_PROFILE | TABLE_LOAD), times=n)
    if ok:  # what the first step did not summarize already
        p.add("register-documents", SUMMARIES, rest)
        if plan["pdf_tables"] and not expands:
            p.add("register-documents", PDF_TABLES, pdf)
        p.add("mine-aliases", ALIASES, tokens)
    if plan["classes_from_tables"]:
        p.add("add-table-classes", TABLE_CLASSES, times=tables)
    if plan["testset"]:
        p.add("eval-questions", QUESTION | (QUESTION_TABLES if tables else {}), times=questions_in(Path(plan["testset"])))

    used = {k: round((past or {}).get(k, 1.0), 2) for k in p.stages}
    stages = {k: {n: round(v * used[k], 4) for n, v in zip(("low", "expected", "high"), usd, strict=True)}
              for k, usd in p.stages.items() if usd[2] > 0}
    for k, models_of in p.unknown.items():
        stages.setdefault(k, {"low": 0.0, "expected": 0.0, "high": 0.0})["unknown"] = sorted(models_of)
    return {"stages": stages, **{n: round(sum(s[n] for s in stages.values()), 2) for n in ("low", "expected", "high")},
            "unknown": sorted(set().union(*p.unknown.values())), "rented": sorted(p.rented), "gpu_tokens": {k: [round(v) for v in t] for k, t in p.gpu_tokens.items()}, "from_past_runs": bool(past)}


class _Pricing:
    def __init__(self, models: dict[str, Any]) -> None:
        self.tasks = models.get("tasks") or {}
        self.embedding = self.tasks.get(EMBEDDING) or {}
        self.stages: dict[str, list[float]] = {}
        self.unknown: dict[str, set[str]] = {}  # of each step
        self.rented: set[str] = set()
        self.gpu_tokens: dict[str, list[float]] = {}  # (read, written) by the rented model, expected

    def add(self, stage: str, uses: dict[str, Use], tokens: tuple[float, ...] = (0, 0, 0), times: int = 1) -> None:
        for task, use in uses.items():
            spec = self.tasks.get(task) or {}
            if not spec or spec.get("enabled") is False:
                continue
            read, written = _PROVIDER.get(spec.get("provider", ""), (1.0, 1.0))
            self._charge(stage, task, str(spec.get("model")), [
                (factor * times * (use.once[0] + use.per_token[0] * t) * read,
                 factor * times * (use.once[1] + use.per_token[1] * t) * written)
                for t, factor in zip(tokens, (0.0 if use.cached else _LOW, 1.0, _HIGH), strict=True)])

    def embed(self, stage: str, tokens: tuple[float, ...], per_token: float) -> None:
        model = str(self.embedding.get("model") or "text-embedding-3-small")
        self._charge(stage, EMBEDDING, model, [(t * per_token, 0.0) for t in tokens])

    def _charge(self, stage: str, task: str, model: str, used: list[tuple[float, float]]) -> None:
        if not used[2][0]:
            return
        price = price_of(model)
        if price is None:
            self.unknown.setdefault(stage, set()).add(model)
            return
        if is_rented(model):
            self.rented.add(task)
            if model == PLACEHOLDER:
                tokens = self.gpu_tokens.setdefault(stage, [0.0, 0.0])
                tokens[0] += used[1][0]
                tokens[1] += used[1][1]
        total = self.stages.setdefault(stage, [0.0, 0.0, 0.0])
        for n, (read, written) in enumerate(used):
            # Per request nothing here is long enough for a long-prompt price.
            total[n] += (read * price.input + written * price.output) / 1e6


def _tokens(items: list[dict[str, Any]]) -> tuple[float, float, float]:
    low, high = (sum(i[k] or 0 for i in items) for k in ("tokens_low", "tokens_high"))
    return low, (low + high) / 2, high


def questions_in(testset: Path) -> int:
    from backend.app.evals.testset import load_testset

    return len(load_testset(testset).questions)


def corrections(runs: list[dict[str, Any]]) -> dict[str, float]:
    """How much more or less each step really cost, from finished runs: rows of
    run id, stage, what it cost (`usd`) and what had been expected (`expected`).
    A single odd run cannot move an estimate by more than half or double."""
    seen: dict[str, list[float]] = {}
    for r in runs:
        if (r["expected"] or 0) >= 0.02 and r["usd"]:
            seen.setdefault(r["stage"], []).append(r["usd"] / r["expected"])
    return {stage: min(2.0, max(0.5, median(v[:5]))) for stage, v in seen.items()}


def lines(e: dict[str, Any], cap: float | None) -> list[str]:
    def said(usd: dict[str, Any], text: str) -> str:
        if not usd.get("unknown"):
            return text
        return f"{text} + unknown cost" if usd["high"] else "unknown cost"

    out = ["Estimated cost: " + said(e, f"${e['expected']:.2f} (between ${e['low']:.2f} and ${e['high']:.2f})")
           + (", corrected with your finished runs" if e["from_past_runs"] else "")]
    big = sorted(e["stages"].items(), key=lambda s: -s[1]["expected"])
    out += [f"  {name}: " + said(usd, f"${usd['expected']:.2f} (${usd['low']:.2f} to ${usd['high']:.2f})")
            for name, usd in big if usd["high"] >= 0.005 or usd.get("unknown")]
    if e["unknown"]:
        out.append(f"  Unknown cost, because the price is not known: {', '.join(e['unknown'])}. Add it under `prices:` in models.yaml.")
    if e["rented"]:
        out.append("  Not included: the rented GPU. Before renting it the run stops and shows its rate, longest time "
                   "and most it can cost, which is then reserved from the limit.")
    if cap is None:
        out.append("There is no spending limit.")
    else:
        out.append(f"The run pauses before it can cost more than ${cap:.2f}.")
        if cap < e["expected"]:
            out.append("Note: the limit is below the expected cost, so the run will probably pause. You can raise it then.")
    return out

