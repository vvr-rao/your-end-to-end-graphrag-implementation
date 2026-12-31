"""What a run will probably cost. Nothing is sent to a provider for this.

The token counts come from earlier builds: how many tokens each task read and
wrote for each token of the documents, for each data table, or per run. They are
priced with the models you chose. Finished runs of your own correct them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from backend.app.ingestion.rules import KEEP, SUBSET
from backend.app.ingestion.stages import TEST
from backend.app.services.dedicated_model import PLACEHOLDER
from backend.app.services.prices import is_rented, price_of

EMBEDDING = "embeddings"
# Raised when the token counts below change: finished runs estimated with other
# counts do not correct them (control.past_costs).
CALIBRATION = 2


@dataclass(frozen=True)
class Use:
    """Tokens (read, written) of one task."""
    per_token: tuple[float, float] = (0, 0)  # for each token of the documents
    once: tuple[float, float] = (0, 0)
    per_class: float = 0  # read, for each document token and class of the source ontology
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
    # Each request carries the part of the ontology near its passage, so what it
    # reads grows with the ontology: 7.1 per token with about 700 classes, 13.2
    # with 2,425 (prebuilt Finance smoke build, 121,000 document tokens).
    "class_proposal": Use((4.6, 2.9), (60_000, 5_000), per_class=0.0035),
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

# A prebuilt ontology's build, per kept class: its line in the one synonym request,
# and its description (measured: $0.05 for 187 classes, 40 per request),
# and its judgement against its nearest base classes (measured: 2,945 pairs, $0.19 for 1,014 classes).
DESCRIBE = {"class_definition_writer": Use(once=(75, 65)), "source_class_relation_judge": Use(once=(850, 200))}
_CLASSES = 700  # of an ontology whose size is not known yet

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
        p.add("expand-ontology", SUMMARIES | CLASSES, part, classes=int(plan.get("source_classes") or _CLASSES))
        p.embed("expand-ontology", part, 1.5)
        if plan["pdf_tables"]:
            p.add("expand-ontology", PDF_TABLES, tuple(t * s for t, s in zip(pdf, share, strict=True)))
        p.add("expand-ontology", TABLE_PROFILE, times=tables)
    if (plan.get("ontology") or {}).get("build"):  # no graph: only the descriptions are paid for after it
        target = int(plan.get("prebuilt_target_classes") or 300)
        p.add("prebuilt-describe", DESCRIBE, times=round(target * 1.2))
        return _result(p, past)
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

    return _result(p, past)


def _result(p: _Pricing, past: dict[str, float] | None) -> dict[str, Any]:
    used = {k: round((past or {}).get(k, 1.0), 2) for k in p.stages}
    stages = {k: {n: round(v * used[k], 4) for n, v in zip(("low", "expected", "high"), usd, strict=True)}
              for k, usd in p.stages.items() if usd[2] > 0}
    for k, models_of in p.unknown.items():
        stages.setdefault(k, {"low": 0.0, "expected": 0.0, "high": 0.0})["unknown"] = sorted(models_of)
    return {"stages": stages, **{n: round(sum(s[n] for s in stages.values()), 2) for n in ("low", "expected", "high")},
            "unknown": sorted(set().union(*p.unknown.values())), "rented": sorted(p.rented), "gpu_tokens": {k: [round(v) for v in t] for k, t in p.gpu_tokens.items()}, "from_past_runs": bool(past), "calibration": CALIBRATION,
            "largest_request": {k: v for k, v in p.largest.items() if k in stages}}


class _Pricing:
    def __init__(self, models: dict[str, Any]) -> None:
        self.tasks = models.get("tasks") or {}
        self.embedding = self.tasks.get(EMBEDDING) or {}
        self.stages: dict[str, list[float]] = {}
        self.unknown: dict[str, set[str]] = {}  # of each step
        self.rented: set[str] = set()
        self.gpu_tokens: dict[str, list[float]] = {}  # (read, written) by the rented model, expected
        # Of each step, the request that reserves the most before it is sent
        # (budget.py: its whole output limit is held), so a limit below it can
        # never let that request go.
        self.largest: dict[str, dict[str, Any]] = {}

    def add(self, stage: str, uses: dict[str, Use], tokens: tuple[float, ...] = (0, 0, 0), times: int = 1,
            classes: int = _CLASSES) -> None:
        for task, use in uses.items():
            spec = self.tasks.get(task) or {}
            if not spec or spec.get("enabled") is False:
                continue
            read, written = _PROVIDER.get(spec.get("provider", ""), (1.0, 1.0))
            self._hold(stage, task, spec)
            self._charge(stage, task, str(spec.get("model")), [
                (factor * times * (use.once[0] + (use.per_token[0] + use.per_class * classes) * t) * read,
                 factor * times * (use.once[1] + use.per_token[1] * t) * written)
                for t, factor in zip(tokens, (0.0 if use.cached else _LOW, 1.0, _HIGH), strict=True)])

    def _hold(self, stage: str, task: str, spec: dict[str, Any]) -> None:
        """What one request of `task` reserves: its prompt and its whole output limit."""
        from backend.app.services.budget import Quote
        from backend.app.services.concurrency_sizing import INPUT_TOKENS_PER_CALL, TYPICAL_CALL_TOKENS
        from backend.app.services.llm_router import _cap_for, effective_max_tokens

        model, provider = str(spec.get("model")), str(spec.get("provider", ""))
        if is_rented(model) or price_of(model) is None:
            return
        tokens_in = TYPICAL_CALL_TOKENS.get(task, (INPUT_TOKENS_PER_CALL, 0))[0]
        tokens_out = effective_max_tokens(model, int(_cap_for(spec, model) or 4096), tokens_in)
        usd = Quote(provider, model, task, tokens_in=tokens_in, tokens_out=tokens_out).usd() or 0.0
        if usd > self.largest.get(stage, {}).get("usd", 0.0):
            self.largest[stage] = {"usd": round(usd, 4), "task": task, "model": model, "tokens_out": tokens_out}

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
    A single odd run cannot move an estimate by more than half or double, and one
    or two runs count for a third and two thirds of what three do."""
    seen: dict[str, list[float]] = {}
    for r in runs:
        if (r["expected"] or 0) >= 0.02 and r["usd"]:
            seen.setdefault(r["stage"], []).append(r["usd"] / r["expected"])
    return {stage: min(2.0, max(0.5, median(v[:5]))) ** (min(len(v), 3) / 3) for stage, v in seen.items()}


def _up(usd: float) -> float:
    """Up to the next ten cents."""
    return math.ceil(usd * 10 - 1e-9) / 10


def lowest_limit(e: dict[str, Any]) -> tuple[float, dict[str, Any] | None]:
    """The lowest run limit that lets every step send its largest request: for
    each step, what the steps up to it are expected to spend plus what its
    largest request reserves (it may be the step's last one). Steps in run order."""
    spent, need, worst = 0.0, 0.0, None
    for stage, usd in e["stages"].items():
        spent += usd["expected"]
        big = (e.get("largest_request") or {}).get(stage)
        if big and spent + big["usd"] > need:
            need, worst = spent + big["usd"], big
    return _up(max(need, e["expected"])), worst


def limit_notes(e: dict[str, Any], cap: float | None, stage_limits: dict[str, float] | None = None) -> list[str]:
    """A limit below what one request reserves stops the run at that request,
    whatever the run has spent: say so, with the lowest limit that works."""
    out = []
    largest = e.get("largest_request") or {}
    if cap is not None and largest:
        need, worst = lowest_limit(e)
        big = max(largest.values(), key=lambda v: v["usd"])

        def what(r: dict[str, Any]) -> str:
            return (f"one {r['task']} request ({r['model']}, up to {r['tokens_out']:,} output tokens) "
                    f"reserves ${r['usd']:.2f} before it is sent")

        if cap < big["usd"]:
            out.append(f"Note: the limit ${cap:.2f} is below what {what(big)}, so the run cannot send it. "
                       f"The lowest limit that works is about ${need:.2f}.")
        elif cap < need and worst:
            out.append(f"Note: {what(worst)}; with what the run is expected to have spent by then, it would pass "
                       f"the limit ${cap:.2f}, so the run may pause there. The lowest limit that works is about ${need:.2f}.")
    for stage, limit in sorted((stage_limits or {}).items()):
        big = largest.get(stage)
        if big and float(limit) < big["usd"]:
            out.append(f"Note: the limit of step {stage}, ${float(limit):.2f}, is below what {big['task']} needs: "
                       f"one request ({big['model']}) reserves ${big['usd']:.2f}, so that step cannot send it. "
                       f"Set at least ${_up(big['usd']):.2f}.")
    return out


def lines(e: dict[str, Any], cap: float | None, stage_limits: dict[str, float] | None = None) -> list[str]:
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
    return out + limit_notes(e, cap, stage_limits)

