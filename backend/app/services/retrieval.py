"""Milestone F: retrieval pipeline + answer synthesis.

Driver function `retrieve_and_answer(question, mode, ...)` runs the
12-step pipeline as designed in the plan:

  1. (G only) follow-up resolution
  2. mode selected by caller
  3. question_parse -> entities/classes/time/intent
  4. ontology match (vector + trgm)
  5. concept expansion
  6. seed nodes union
  7. graph BFS (depth `hops`)
  8. candidate retrieval (chunks + artifacts)
  9. multi-probe vector rerank
     a. query_decompose -> sub-questions
     b. embed all probes
     c. per-probe SQL rerank against the step-8 candidate set
     d. per-candidate, per-probe scores
 10. RRF fusion of probe rankings + graph signals
 11. context engineering: pack top-K
 12. answer generation (mode-specific prompt)

Persists `retrieval_runs` (1 row) + `retrieval_evidence` (top-K rows).

Two modes (2026-06-13 redesign):
  - simple_qa     -- tight 1-3 sentence direct answer; top_k=20.
  - deep_research -- structured 7-section output (SPECIFICS / ANALYSIS
                     / ANSWER / CONTRADICTIONS / CLAIMS /
                     DATA COVERAGE MISMATCH / KEY INSIGHTS); top_k=30;
                     default mode.

The summarize/insights/knowledge_gaps/exhaustive_search modes were
removed in the redesign in favor of the structured deep_research
output. The two remaining modes share the same pipeline up through
step 10; they diverge at steps 11 + 12 only on prompt choice + model.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select, text as sql_text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db.embedding_guard import ensure_embedding_model
from backend.app.core.config import get_settings
from backend.app.db.graph_version import current_version
from backend.app.db.models.documents import Chunk, Document
from backend.app.db.models.entities import Entity, TimeInstance
from backend.app.db.models.ontology import OntologyClass
from backend.app.db.session import conversation_scope, session_scope
from backend.app.services.alias_mining import is_acronym, normalize_term
from backend.app.services.concept_areas import area_chunks, classes_in_question, term_classes
from backend.app.services.fulltext_bridge import (
    DOCUMENT_RANKS,
    PASSAGE_MODES,
    pick_anchors,
    rank_documents,
    route_scores,
)
from backend.app.services.text_utils import _extract_json
from backend.app.services.time_identifiers import extract_time_identifiers
from backend.app.services.embeddings import Embedder
from backend.app.services.llm_router import LLMRouter
from backend.app.services.predicates import GRAPHRAG_RELATED_TO
from backend.app.services.prompts import PROMPTS
from backend.app.services import bracket_links, keyword_search, retrieval_sql
from backend.app.services.question_places import places_in_question
from backend.app.services.retrieval_ranking import (
    cap_per_source,
    dead_end_seeds_trigger,
    documents_for_fraction,
    rrf_fuse,
)
from backend.app.services.retrieval_sql import _vec_str
from backend.app.services.saved_sources import sources_of
from backend.app.services.schema_check import brief, not_saved, saved_again

log = logging.getLogger(__name__)

_DEFAULT_HOPS_FALLBACK = 3


def default_hops() -> int:
    """Graph-BFS depth (step 7) default, sourced from config.yaml's
    `qa.hops`. Falls back to 3 if the key is missing or config can't be
    read. This is the single source of truth -- the CLI and the
    conversation path both pass `hops=None` so they inherit it."""
    try:
        value = get_settings().app_config.get("qa", {}).get("hops")
        return int(value) if value is not None else _DEFAULT_HOPS_FALLBACK
    except Exception:
        return _DEFAULT_HOPS_FALLBACK


# Values one CHAT request sets for itself (keyword search, table limits: the
# request fields of the same name), ahead of config.yaml. Set by the routes
# with `qa_request_values`; a context variable, so concurrent answers never
# see each other's.
QA_REQUEST: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar("qa_request", default={})


@contextlib.contextmanager
def qa_request_values(values: dict[str, Any]):
    token = QA_REQUEST.set({k: v for k, v in values.items() if v is not None})
    try:
        yield
    finally:
        QA_REQUEST.reset(token)


def _qa_cfg(key: str, default: Any) -> Any:
    """Read one `qa.*` config value, falling back on any config error.

    Every knob added here must keep today's behavior when unset -- these
    features are additive and a missing key must never change results.
    """
    own = QA_REQUEST.get()
    if key in own:
        return own[key]
    # QA_OVERRIDES lets an A/B harness vary one knob per process without
    # editing config.yaml (which every concurrent run would share).
    import os as _os
    _ov = _os.environ.get("QA_OVERRIDES")
    if _ov:
        try:
            import json as _json
            _d = _json.loads(_ov)
            if key in _d:
                return _d[key]
        except Exception:
            pass
    try:
        value = get_settings().app_config.get("qa", {}).get(key)
        return default if value is None else value
    except Exception:
        return default


def _qa_flag(key: str, default: bool = False) -> bool:
    """A boolean `qa.*` knob; `default` when unset."""
    return str(_qa_cfg(key, default)).lower() in ("true", "1", "on", "yes")


# The concept layer's query-time knobs. ON when unset, so a config.yaml copied
# before they existed still gets them; `false` in config, or `concepts=False`
# (CLI `--no-concepts`), turns them off.
_CONCEPT_KNOBS = ("concept_seeds", "concept_name_seeds", "concept_terminal", "seed_cooccurrence")


def _concept_flag(key: str, concepts: bool | None = None) -> bool:
    """One of `_CONCEPT_KNOBS`: off only when `concepts` is False or the
    config sets it false."""
    return concepts is not False and _qa_flag(key, True)


def _concept_root_labels() -> list[str]:
    """`extraction.concept_class_roots` -- the same roots the concept pass
    typed its entities under, so retrieval finds exactly those entities."""
    try:
        roots = (get_settings().app_config.get("extraction") or {}).get("concept_class_roots")
    except Exception:                                      # pragma: no cover
        return []
    return [r for r in (roots or []) if isinstance(r, str)]


def _resolve_doc_cap(value: Any, top_k: int) -> int:
    """How many evidence chunks one document may supply.

    Accepts either form, so a single setting works across corpora:

      0.75  -> a FRACTION of top_k. 75% of 30 = 22, guaranteeing at least
               a quarter of the evidence comes from elsewhere.
      8     -> an absolute count (any value >= 1).
      0     -> disabled.

    The fraction is the better default because it scales with `top_k` and
    is corpus-independent. A fixed count cannot be: 8 breaks the 30-of-30
    monopoly on a corpus of small labels, but dilutes a question about one
    200-page filing across seven documents, and there is no single integer
    that is right for both. A fraction bounds the WORST case concentration
    without dictating how concentrated a legitimately single-source answer
    may be.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0
    if v <= 0:
        return 0
    if v < 1:                       # fraction of the evidence budget
        return max(1, int(top_k * v))
    return int(v)                   # absolute count


_VALID_MODES = ("simple_qa", "deep_research", "artifact_only")
# deep_research is the default workhorse mode; simple_qa is the tight
# direct-answer mode. artifact_only runs the graph pipeline over ALL
# intelligence artifacts (entity-linked + a global vector pass), never chunks,
# and synthesizes with the deep_research structured prompt.
# Other modes (summarize, insights, knowledge_gaps, exhaustive_search) were
# removed 2026-06-13 in favor of the structured deep_research output.


@dataclass
class RetrievalResult:
    answer: str | None
    mode: str
    resolved_query: str
    evidence: list[dict[str, Any]] = field(default_factory=list)
    retrieval_run_id: uuid.UUID | None = None
    # False with a `save_problem` when saving was wanted and failed. The answer
    # is complete either way.
    saved: bool = False
    save_problem: str | None = None
    parsed: dict[str, Any] = field(default_factory=dict)
    # Citations the synthesis emitted that resolve to nothing in `evidence`.
    # Stripped from `answer`; surfaced here (and in retrieval_plan) so a
    # regression is measurable instead of silent.
    invalid_citations: list[str] = field(default_factory=list)
    unsupported_citations: list[dict[str, Any]] = field(default_factory=list)
    cost_usd: float = 0.0
    wall_seconds: float = 0.0
    graph_version: int = 0


# Matches inline evidence citation tokens the synthesis emits, e.g.
# "[viao:Chunk_180a994f...]", "[viao:Claim_c91c...]", a bracketed URL, or the
# kind-prefixed form the evidence block used to render ("[chunk https://...]").
# The body is captured so `_validate_citations` can check what was cited;
# leading whitespace is consumed so removal doesn't leave a double space.
_CITATION_TOKEN_RE = re.compile(
    r"\s*\[(?:(?:chunk|artifact|evidence)\s+)?(viao:[^\]]+|https?://[^\]]+)\]"
)


def _strip_citation_tokens(text: str) -> str:
    """Remove inline [viao:...] / [http...] citation tokens from prose."""
    return _CITATION_TOKEN_RE.sub("", text)


def _citation_key(raw: str) -> str:
    """Reduce a cited identifier to the fragment both forms share.

    The model may write the `viao:`-prefixed short form it is asked for,
    or echo a full URL from the evidence block. Both reduce to the part
    after the last '#' (or after 'viao:'), which is what actually
    identifies the row.

    Prose inside the bracket is discarded. The deep_research CLAIMS
    section is specified as `"<Claim>. [Stated by <source> in <doc>]"`,
    so citations legitimately arrive as
    `[viao:Claim_cd262250c7af4c13 in the corpus]` -- and keeping that tail
    made the key miss, stripping a citation whose row had genuinely been
    retrieved. Losing real traceability is worse than the fabricated
    citations this guard exists to catch, so the identifier is taken as
    the first whitespace-delimited token.
    """
    s = raw.strip()
    if "#" in s:
        s = s.rsplit("#", 1)[-1]
    elif s.lower().startswith("viao:"):
        s = s[5:]
    return s.strip().split()[0] if s.strip() else ""


# Tokens too generic to identify what a sentence is ABOUT. A citation that
# shares only these with the sentence has not been shown to support it.
_CITE_STOPWORDS = frozenset("""
about above after also andor approved approximately around because before
being below between both business company could during each either etc
first following from further given have having however include includes
including into itself lessltd many more most much must other over patients
people rather same several should since some such than that their them then
there these they this those through under until using very were what when
where which while with within without would year years
""".split())

_CITE_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _distinctive_terms(text: str) -> set[str]:
    """Terms that say what a span is ABOUT -- names, codes, dosages.

    Deliberately shallow: lowercase alphanumerics of length >= 4 that are not
    generic connective vocabulary, plus any token carrying a digit (doses,
    trial names, standard numbers). Good enough to tell "this sentence is
    about semaglutide, Ozempic and Wegovy" from "this one is about Mounjaro
    and Zepbound", which is the discrimination that matters here.
    """
    out: set[str] = set()
    for raw in re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-]*", text or ""):
        tok = raw.strip(".-").lower()
        if not tok:
            continue
        if any(c.isdigit() for c in tok) and len(tok) >= 2:
            out.add(tok)
        elif len(tok) >= 4 and tok not in _CITE_STOPWORDS:
            out.add(tok)
    return out


_PROPER_NOUN_RE = re.compile(r"\b([A-Z][A-Za-z0-9][A-Za-z0-9.\-]{2,})")
# Sentence-initial and heading-ish words are capitalised for grammar, not
# because they name anything.
_CAP_STOPWORDS = frozenset("""
The This That These Those They There Their When While Where Which What With
Under Over After Before Both Each Either Some Such Most Many More Also And
But For Nor Yet So As At By In On To Up It Its He She His Her One Two Three
Type Level Phase Stage Class Group Study Trial Data Results Table Figure
""".split())


def _named_things(text: str) -> set[str]:
    """Capitalised names in a span: brands, companies, people, standards.

    Used instead of rarity weighting, which INVERTS on a topically narrow
    corpus: measured on the pharma set, `ozempic` and `wegovy` appeared in
    20+ of 56 artifacts (common, because every document is about them) while
    `name` and `brand` appeared in 0-1 (rare, and meaningless). Ranking by
    rarity therefore picked the generic words and discarded the drug names --
    the exact opposite of what the check needs.

    Capitalisation is the signal that survives that: a sentence about Ozempic
    and Wegovy and a claim about Mounjaro and Zepbound share topic vocabulary
    but no NAMES, and the names are what the sentence is asserting about.
    """
    out: set[str] = set()
    for m in _PROPER_NOUN_RE.finditer(text or ""):
        tok = m.group(1)
        if tok in _CAP_STOPWORDS:
            continue
        # Skip a token only because it OPENS the span -- mid-sentence
        # capitalisation is meaningful.
        if m.start() == 0:
            continue
        out.add(tok.strip(".-").lower())
    return out


def _unsupported_citations(
    answer: str, evidence: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Citations that RESOLVE but do not bear on the sentence carrying them.

    `_validate_citations` only asks whether a cited id exists in the evidence
    set. It cannot tell a supporting citation from a decorative one, and that
    difference matters more than an unresolvable id: an answer citing a
    real-but-irrelevant artifact reads as fully sourced and passes every
    traceability check we have.

    Measured on the pharma corpus, an answer stated "semaglutide is approved
    for type 2 diabetes under the brand name Ozempic and for weight management
    under the brand name Wegovy" and cited a Claim reading, in full, "Mounjaro
    is approved for Type 2 diabetes, while Zepbound is approved for weight
    management". True fact, resolvable id, wrong source.

    Compares the NAMES each span asserts about (see `_named_things`). A
    sentence naming things none of which appear in its citation is flagged.
    Sentences that name nothing are skipped rather than guessed at.

    Flags rather than strips: a sentence may legitimately paraphrase, and
    silently deleting a citation trades a visible defect for an invisible one.
    """
    if not answer or not evidence:
        return []
    by_key = {
        _citation_key(ev["iri"]): _named_things(
            ev.get("text") or ev.get("snippet") or "")
        for ev in evidence if ev.get("iri")
    }
    if not by_key:
        return []
    flagged: list[dict[str, Any]] = []
    for sent in _CITE_SENT_SPLIT_RE.split(answer):
        cites = _CITATION_TOKEN_RE.findall(sent)
        if not cites:
            continue
        bare = _CITATION_TOKEN_RE.sub("", sent).strip()
        names = _named_things(bare)
        if len(names) < 2:
            continue          # too little signal to judge; do not guess
        ids = [p.strip() for c in cites for p in re.split(r"[;,]", c) if p.strip()]
        for cid in ids:
            k = _citation_key(cid)
            cited = by_key.get(k)
            if cited is None:
                continue      # unresolvable ids are _validate_citations' job
            if not (names & cited):
                flagged.append({
                    "citation": k,
                    "sentence": bare[:160],
                    "names": sorted(names)[:8],
                })
    return flagged


def _validate_citations(
    answer: str, evidence: list[dict[str, Any]]
) -> tuple[str, list[str]]:
    """Drop inline citations that resolve to nothing in `evidence`.

    The synthesis occasionally cites an id that does not exist, or copies
    a real one incorrectly -- an audit of 21 questions found 4 such
    citations out of 264, all in one answer. The claims themselves were
    true and separately cited, so no reader was misled on fact, but a
    citation resolving to nothing breaks the traceability chain the whole
    artifact layer exists to provide.

    Returns `(cleaned_answer, invalid_ids)`. The evidence set is already
    in hand at synthesis time, so this costs one pass over the text and
    no I/O.
    """
    if not answer or not evidence:
        return answer, []
    allowed = {
        _citation_key(ev["iri"]) for ev in evidence if ev.get("iri")
    }
    if not allowed:
        return answer, []

    invalid: list[str] = []

    def _keep(m: re.Match[str]) -> str:
        # One bracket may carry SEVERAL ids -- the synthesis writes
        # "[viao:Chunk_x; viao:Claim_y; viao:Claim_z]" because the rules
        # tell it multiple citations on one fact are fine. Validate each
        # part and rebuild from the survivors; treating the whole body as
        # a single id would discard valid citations along with the bad
        # one, which is worse than the defect this guards against.
        parts = [p.strip() for p in re.split(r"[;,]", m.group(1)) if p.strip()]
        good = [p for p in parts if _citation_key(p) in allowed]
        bad = [p for p in parts if _citation_key(p) not in allowed]
        invalid.extend(_citation_key(p) for p in bad)
        if not good:
            return ""
        if not bad:
            return m.group(0)          # untouched, preserves original spacing
        lead = m.group(0)[: m.group(0).index("[")]
        return f"{lead}[{'; '.join(good)}]"

    cleaned = _CITATION_TOKEN_RE.sub(_keep, answer)
    if invalid:
        # Removing a token mid-sentence leaves seams -- a doubled space, or
        # a space stranded before the full stop. Tidy those; don't attempt
        # to repair the prose itself.
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"[ \t]+([.,;:!?)])", r"\1", cleaned)
    return cleaned, invalid


def task_usage(router) -> dict[str, dict[str, float]]:
    """Per-task LLM usage of one question: {task: {cost_usd, seconds, calls,
    in_tokens, out_tokens}} (measurement only)."""
    out = {}
    try:
        for t, n in router.calls_by_task.items():
            out[t] = {"cost_usd": None if t in router.unpriced else round(router.cost_by_task.get(t, 0.0), 6),
                      "seconds": round(router._seconds_by_task.get(t, 0.0), 2),
                      "calls": n,
                      "in_tokens": router._in_tokens_by_task.get(t, 0),
                      "out_tokens": sum(router._out_tokens_by_task.get(t, []))}
    except AttributeError:   # a router without usage counters (tests)
        return {}
    return out


def merge_task_usage(*usages: dict[str, dict[str, float]] | None) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for u in usages:
        for t, row in (u or {}).items():
            acc = out.setdefault(t, {k: 0 for k in row})
            for k, v in row.items():
                # None: a cost that is not known, which no sum can be
                acc[k] = None if v is None or acc.get(k, 0) is None else round(acc.get(k, 0) + v, 6)
    return out


def structured_doc_context(evidence: list[dict[str, Any]], *, items: int = 6,
                           chars: int = 4000) -> list[dict[str, Any]]:
    """The best-ranked text evidence (chunks and graph relationships), as the
    table-selection step sees it: facts there may fill a query parameter (the
    city a company is based in, the drug a trial tested). ``items`` 0 = off.

    ``items * chars`` is ONE budget shared by the passages, best first: a long
    passage is shown whole while the budget lasts (a per-passage cut hid the
    names the question asked about when they sat past the cut)."""
    if items <= 0:
        return []
    budget = items * max(chars, 0)
    out = []
    for ev in sorted((e for e in evidence if e.get("kind") in {"chunk", "relationship"}),
                     key=lambda e: e.get("rank") or 0):
        if budget <= 0:
            break
        text = " ".join(str(ev.get("text") or "").split())
        if not text:
            continue
        out.append({"id": ev.get("iri"), "text": text[:budget]})
        budget -= len(out[-1]["text"])
        if len(out) >= items:
            break
    return out


async def retrieve_and_answer(
    question: str,
    *,
    mode: str = "deep_research",
    top_k: int | None = None,
    hops: int | None = None,
    max_cost_usd: float = 1.0,
    decompose: bool = True,
    max_probes: int = 3,
    rerank: bool | None = None,
    concepts: bool | None = None,
    conversation_turn_id: uuid.UUID | None = None,
    resolved_query: str | None = None,
    verbose: bool = False,
    multi_round: bool = True,
    persist: bool = True,
    answer_question: bool = True,
    use_structured_data: bool | None = None,
    _round_depth: int = 0,
    _carry_sql_evidence: list[dict[str, Any]] | None = None,
    _table_question: str | None = None,
) -> RetrievalResult:
    """Driver. `resolved_query` skips the follow-up resolution step
    (the caller -- typically Milestone G -- already resolved it).

    `top_k` defaults to 30 for deep_research (more breadth for the
    seven-section output) and 20 for simple_qa.

    `concepts=False` turns off the concept layer for this query (concept
    seeds, concept-name seeds, terminal concepts, seed co-occurrence); None
    leaves each to its `qa.*` key, which is ON when unset.

    `persist=False` skips the `retrieval_runs` / `retrieval_evidence`
    writes, leaving `retrieval_run_id` None. Lets the CLI be pointed at a
    deployed database for testing without leaving rows in it; the API
    path always persists.

    `use_structured_data=True` (simple_qa / deep_research only) lets the
    answer read the loaded data tables: tables reached through the graph
    walk are offered to a selection call that picks stored SQL, and the
    capped results join the evidence as `sql_result` items. None falls back
    to `qa.use_structured_data` (off when unset).

    `answer_question=False` stops before the answer call: retrieval and the
    evidence packet are complete, `answer` is empty. Used by the question
    evaluation (`backend/app/evals/question_eval.py`), which reads
    `parsed["eval_trace"]`.
    """
    if mode not in _VALID_MODES:
        raise ValueError(
            f"invalid mode: {mode}; must be one of {_VALID_MODES}. "
            "The summarize/insights/knowledge_gaps/exhaustive_search "
            "modes were removed -- use deep_research for structured "
            "answers or simple_qa for direct factoids."
        )
    if top_k is None:
        # artifacts are tiny (~35 tokens) so we can afford many more of them.
        top_k = 40 if mode == "artifact_only" else (30 if mode == "deep_research" else 20)
    if hops is None:
        hops = default_hops()
    t0 = time.time()
    router = LLMRouter()
    cost_before = router.total_cost_usd

    resolved_query = resolved_query or question

    # -------- iterative (2-round) retrieval, deep_research only --------
    # Some questions depend on entities that must be discovered first (e.g.
    # "compare Ozempic to its competitors, which is fastest?" needs the
    # competitor list before it can retrieve each competitor's attributes). A
    # planner LLM detects that; if so we run a cheap BRIDGE round (simple_qa) to
    # find those entities, then a FINAL deep_research round whose question is
    # enriched with them -- so the normal pipeline seeds on the discovered
    # entities and the synthesis can use them. Capped at 2 rounds: sub-rounds run
    # with `_round_depth=1` / `multi_round=False`, so they never re-plan.
    if mode in ("deep_research", "artifact_only") and multi_round and _round_depth == 0:
        plan = await _plan_rounds(router, resolved_query)
        if plan["needs_second_round"] and plan["round1_question"] and plan["round2_question"]:
            if verbose:
                print(
                    f"[query] 2-round retrieval: "
                    f"bridge={plan['round1_question']!r} final={plan['round2_question']!r}"
                )
            # Round 1 (bridge): cheap simple_qa to discover the entities.
            r1 = await retrieve_and_answer(
                plan["round1_question"], mode="simple_qa",
                hops=hops, max_cost_usd=max_cost_usd, decompose=decompose,
                max_probes=max_probes, rerank=rerank, concepts=concepts, verbose=verbose,
                multi_round=False, persist=persist,
                use_structured_data=use_structured_data, _round_depth=1,
                # tables answer the USER's question: the bridge/final rewrites
                # steer document retrieval and can narrow it ("the major ...")
                _table_question=resolved_query,
            )
            # Round 2 (final): enrich the question with round-1 findings so the
            # pipeline seeds on the discovered entities AND the synthesis uses them.
            # For artifact_only the round-1 bridge is a chunk-based *discovery*
            # step; strip its citation tokens from the prior-research block so the
            # final artifact-only synthesis can't echo chunk citations it never
            # retrieved (keeps the mode's "answer from artifacts only" contract).
            prior = _strip_citation_tokens(r1.answer) if mode == "artifact_only" else r1.answer
            enriched_final = (
                f"{plan['round2_question']}\n\n"
                f"[Prior research -- {plan['round1_question']}]\n{prior}"
            )
            # Round 2 (final): stay in the caller's mode so artifact_only keeps
            # synthesizing from artifacts only (just now enriched with the
            # discovered competitor entities), while deep_research stays as-is.
            r2 = await retrieve_and_answer(
                enriched_final, mode=mode, top_k=top_k,
                hops=hops, max_cost_usd=max_cost_usd, decompose=decompose,
                max_probes=max_probes, rerank=rerank, concepts=concepts,
                conversation_turn_id=conversation_turn_id,
                verbose=verbose, multi_round=False, persist=persist,
                use_structured_data=use_structured_data, _round_depth=1,
                # The prior-research block cites round 1's SQL results; table
                # rows are not re-retrieved by text search, so hand them over
                # or the final synthesis cannot cite them.
                _carry_sql_evidence=[ev for ev in r1.evidence
                                     if ev.get("kind") in ("sql_result", "table_metadata")],
                _table_question=resolved_query,
            )
            # Merge: r2 is the final answer; fold in round-1 evidence + all cost.
            # artifact_only only ever surfaces artifact evidence, so skip folding
            # in round-1's chunk evidence (it would reintroduce chunk rows into an
            # artifact-only result); still merge any artifact rows round 1 found.
            seen = {ev.get("node_id") for ev in r2.evidence}
            for ev in r1.evidence:
                if mode == "artifact_only" and ev.get("kind") != "artifact":
                    continue
                if ev.get("node_id") not in seen:
                    r2.evidence.append(ev)
            planning_cost = router.total_cost_usd - cost_before
            r2.cost_usd += r1.cost_usd + planning_cost
            r2.parsed["usage_by_task"] = merge_task_usage(
                r1.parsed.get("usage_by_task"), r2.parsed.get("usage_by_task"), task_usage(router))
            r2.parsed["structured_seconds"] = round(
                (r1.parsed.get("structured_seconds") or 0) + (r2.parsed.get("structured_seconds") or 0), 2)
            r2.resolved_query = resolved_query  # report the user's original query
            r2.parsed["rounds"] = {
                "round1_question": plan["round1_question"],
                "round2_question": plan["round2_question"],
                "round1_answer": r1.answer,
            }
            # Keep round 1's trace: the question evaluation reports the final
            # round and would otherwise lose what the bridge question tied to.
            if isinstance(r2.parsed.get("eval_trace"), dict):
                r2.parsed["eval_trace"]["round1"] = {
                    "question": plan["round1_question"],
                    **(r1.parsed.get("eval_trace") or {}),
                }
                if r2.retrieval_run_id is not None:
                    try:
                        async with conversation_scope() as session:
                            await session.execute(sql_text("""
                                UPDATE graphrag.retrieval_runs
                                   SET retrieval_plan = jsonb_set(
                                       retrieval_plan, '{eval_trace}', CAST(:t AS jsonb))
                                 WHERE id = :id AND retrieval_plan ? 'eval_trace'
                            """), {"t": json.dumps(r2.parsed["eval_trace"]),
                                   "id": r2.retrieval_run_id})
                    except Exception as exc:  # only the trace of round 1 is missing
                        log.warning("round 1 was not added to the saved run: %s", brief(exc))
            r2.wall_seconds = time.time() - t0
            return r2

    # -------- step 3: parse the question --------
    parsed = await _question_parse(router, resolved_query)
    if verbose:
        print(f"[query] parsed: {parsed}")

    # -------- step 3.5: corpus-mined alias expansion --------
    # Pure SQL lookup against `term_aliases` (populated by `mine-aliases`).
    # No LLM: the synonymy comes from the corpus stating it, e.g. the FDA
    # label line "MOUNJARO (tirzepatide) injection". Without this, a query
    # saying "tirzepatide" cannot reach chunks that only ever say
    # "MOUNJARO" -- they are unrelated in embedding space. Empty table =>
    # empty dict => every downstream step behaves exactly as before.
    aliases = await _expand_aliases(parsed.get("entities") or [])
    # The parser decides entity-vs-class, and it routinely files acronyms as
    # CLASSES -- so `mrhd` and `ace`, both present in term_aliases, never
    # fired in a 21-question audit. That gated a fully deterministic lookup
    # behind an LLM's judgement call. Expand class terms too, but only accept
    # ACRONYM pairs from them: class terms are common nouns, and an ungated
    # lookup would let a class of "hormone" pull in "angiotensin II".
    class_aliases = await _expand_aliases(
        parsed.get("classes") or [], acronyms_only=True
    )
    for term, alts in class_aliases.items():
        if term not in aliases:
            aliases[term] = alts
    # Last resort, and the only parser-independent one: match the alias
    # vocabulary against the raw question text. Catches multi-word phrases
    # the parser reduced to a head noun ("maximum recommended human dose"
    # -> "dose"), which is why that question and its acronym form retrieved
    # different evidence.
    for term, alts in (await _expand_aliases_from_question(resolved_query)).items():
        if term not in aliases:
            aliases[term] = alts
    parsed["aliases"] = aliases
    if verbose and aliases:
        print(
            "[query] mined aliases: "
            + "; ".join(f"{t} -> {', '.join(a)}" for t, a in aliases.items())
        )

    # -------- step 3.6: relationship parse --------
    # `question_parse` answers "what things is this about"; this answers "how
    # are they supposed to be related", which is what lets the walk follow
    # only the edges that MEAN what was asked. It also carries multi-step
    # questions: "which company in Germany" parses to two relations (company
    # is in a place; that place is in Germany), and the walk matches one at
    # each hop. An empty list is normal and falls back to the broad walk.
    _rel_traversal = bool(_qa_cfg("relationship_traversal", True))
    question_relations: list[dict[str, Any]] = []
    if _rel_traversal:
        question_relations = await _question_relations(router, resolved_query)
        parsed["relations"] = question_relations
        if verbose and question_relations:
            print("[query] relations: " + "; ".join(
                _relation_text(r) for r in question_relations))

    # -------- step 4: ontology match --------
    embedder = Embedder()
    await ensure_embedding_model(embedder)
    qvec = (await embedder.embed_query([resolved_query]))[0]
    rel_probes = (
        await embedder.embed([_relation_text(r) for r in question_relations])
        if question_relations else []
    )
    seeds, matched_classes, matched_entities, matched_times = await _ontology_match(
        parsed, qvec, aliases=aliases
    )
    if verbose:
        print(
            f"[query] matched: classes={len(matched_classes)} "
            f"entities={len(matched_entities)} times={len(matched_times)} "
            f"seeds={len(seeds)}"
        )

    # Graph seeding and traversal. Default: cascade seeding + entity-relationship
    # walk; qa.graph_seeding: legacy / qa.graph_traversal: all_edges restore the
    # original design.
    _cascade = str(_qa_cfg("graph_seeding", "cascade")).lower() == "cascade"
    _entity_walk = (str(_qa_cfg("graph_traversal", "entity_relationships")).lower()
                    == "entity_relationships")
    # Concept entities (typed under extraction.concept_class_roots). Seeded
    # next to named entities when the question names a concept
    # (qa.concept_seeds), and TERMINAL in both walks (qa.concept_terminal): a
    # generic concept like "revenue" is linked to every company reporting
    # one, so walking out of it reaches everything. All ON when unset;
    # `concepts=False` or `false` in config turns them off.
    _concept_ids: set[uuid.UUID] = set()
    _seed_concepts = _concept_flag("concept_seeds", concepts)
    _terminal_concepts = _concept_flag("concept_terminal", concepts)
    _cooccurrence = _concept_flag("seed_cooccurrence", concepts)
    if _seed_concepts or _terminal_concepts or _cooccurrence:
        async with session_scope() as session:
            _concept_ids = await retrieval_sql.concept_entity_ids(
                session, _concept_root_labels())
    if _cascade:
        _ent_seeds, _tier = await _cascade_entity_seeds(
            parsed, qvec, aliases, embedder, rel_probes=rel_probes,
            relations=question_relations, verbose=verbose,
            concept_ids=_concept_ids if _seed_concepts else None,
            name_seeds=_concept_flag("concept_name_seeds", concepts))
        # Time seeds still come from the ontology match; class seeds do not.
        seeds = ([(nid, t) for nid, t in seeds if t == "time_instance"]
                 + [(eid, "entity") for eid in _ent_seeds])
        if verbose:
            print(f"[query] cascade seeding: tier={_tier}, "
                  f"{len(_ent_seeds)} entity seed(s)")
            async with session_scope() as session:
                _names = await retrieval_sql.describe_for_log(session, entity_ids=_ent_seeds[:12])
            print(f"[query]   seeds: {[_names.get(e, str(e)) for e in _ent_seeds[:12]]}"
                  + (f" (+{len(_ent_seeds) - 12} more)" if len(_ent_seeds) > 12 else ""))

    # -------- step 5: concept expansion --------
    # Only produces CLASS seeds, so it is skipped when the cascade has replaced
    # them or the traversal cannot walk through classes.
    if not (_cascade or _entity_walk):
        expanded_class_ids = await _concept_expansion(
            router, resolved_query, matched_classes
        )
        seeds.extend((cid, "ontology_class") for cid in expanded_class_ids)
    seeds = list(set(seeds))   # dedupe

    # -------- step 6+7: graph expansion --------
    if _entity_walk:
        hops = int(_qa_cfg("entity_relationship_hops", hops))
    seed_entity_ids = [nid for nid, t in seeds if t == "entity"]
    seed_time_ids = [nid for nid, t in seeds if t == "time_instance"]

    # Places the question names, read from its text as time terms are, whatever
    # the parse reported and whichever tier seeded; and the places inside them.
    # They start the walks, so a company in Germany is reached from a question
    # about Europe, but they are not seeds: `seed_entity_ids` also drives
    # co-occurrence ranking, where Germany and Spain meeting in a chunk says
    # nothing about the question.
    _place_expansion = _cascade and _entity_walk and _qa_flag("place_expansion", True)
    _places: dict[uuid.UUID, tuple[float, int]] = {}
    _named_places: list[uuid.UUID] = []
    if _place_expansion:
        async with session_scope() as session:
            _named_places = places_in_question(
                resolved_query, await retrieval_sql.container_places(session))
            _from = list(dict.fromkeys(
                _named_places + (seed_entity_ids if _tier.startswith("named") else [])))
            _places = await retrieval_sql.expand_place_entities(
                session, _from, max_depth=int(_qa_cfg("place_expansion_depth", 3)))
        _places.update({p: (1.0, 0) for p in _named_places if p not in seed_entity_ids})
        for _sid in seed_entity_ids:
            _places.pop(_sid, None)
        if verbose and _places:
            async with session_scope() as session:
                _names = await retrieval_sql.describe_for_log(
                    session, entity_ids=list(_places)[:20])
            print(f"[query] place expansion: {len(_places)} place(s) named or inside "
                  f"the seeds: {[_names.get(p, str(p)) for p in list(_places)[:20]]}")

    # Relationship-aware walk. Where the broad walk takes every edge out of a
    # seed, this takes only the edges whose stored text matches a relation the
    # question asked about -- re-scored at EVERY hop, which is what carries a
    # multi-step question: hop 1 matches "Frankfurt is a city in Germany",
    # hop 2 matches "Company X is headquartered in Frankfurt". Falls back to
    # the broad walk whenever it finds nothing, so a question that states no
    # relationship (or a graph with no edge embeddings) behaves as before.
    bfs_nodes: dict[tuple[uuid.UUID, str], dict[str, Any]] = {}
    rel_stage = "off"
    _rel_edges: list[uuid.UUID] = []
    if rel_probes and str(_qa_cfg("relationship_traversal", True)).lower() not in (
        "false", "off", "0"
    ):
        rel_nodes, _rel_edges, rel_stage = await _relationship_walk(
            seed_entity_ids + list(_places), rel_probes, max_hops=hops, verbose=verbose,
            terminal_ids=_concept_ids if _terminal_concepts else None,
        )
        for eid, score in rel_nodes.items():
            # `hop` was hardcoded to 1 here, discarding depth. Recover it from
            # the score: the walk sets score = sim * decay^hop with sim <= 1,
            # so a seed is 1.0 and each hop multiplies by `decay`. Only used
            # for reporting; the score itself is what ranks.
            _decay = float(_qa_cfg("relationship_hop_decay", 0.7))
            _hop = 0 if score >= 1.0 else max(
                1, int(round(math.log(max(score, 1e-9)) / math.log(_decay)))
            )
            bfs_nodes[(eid, "entity")] = {"score": score, "hop": _hop}
    if not bfs_nodes:
        async with session_scope() as session:
            bfs_nodes = await retrieval_sql.bfs_expand(
                session, seeds + [(p, "entity") for p in _places],
                max_hops=hops, decay=0.7,
                entity_relationships_only=_entity_walk,
                terminal_ids=_concept_ids if _terminal_concepts else None,
                skip_containment=_place_expansion,
            )
        if rel_stage != "off":
            rel_stage += "->broad_walk"
    # Both walks start them at 1.0, the score of a question's own seed.
    for _pid, (_score, _depth) in _places.items():
        bfs_nodes[(_pid, "entity")] = {"score": _score, "hop": _depth}

    expanded_entity_ids = [
        nid for (nid, ntype), _ in bfs_nodes.items() if ntype == "entity"
    ]
    # Seeds may include entities already; merge them in.
    for nid in seed_entity_ids:
        if nid not in expanded_entity_ids:
            expanded_entity_ids.append(nid)

    # Temporal expansion is directional, so it is not part of the walk above:
    # a question about 2023 is about every period INSIDE 2023 (full weight),
    # and only weakly about the year a finer question sits in (half weight,
    # not re-descended). An undirected hop would let "October 2023" climb to
    # the year and come back down into all eleven other months.
    expanded_time_ids = [
        nid for (nid, ntype), _ in bfs_nodes.items() if ntype == "time_instance"
    ]
    for nid in seed_time_ids:
        if nid not in expanded_time_ids:
            expanded_time_ids.append(nid)
    if seed_time_ids:
        async with session_scope() as session:
            _time_scores = await retrieval_sql.expand_time_instances(
                session, seed_time_ids,
                max_depth=int(_qa_cfg("time_expansion_depth", 3)),
            )
        for tid in _time_scores:
            if tid not in expanded_time_ids:
                expanded_time_ids.append(tid)
        if verbose:
            print(f"[query] temporal expansion: {len(seed_time_ids)} seed "
                  f"period(s) -> {len(expanded_time_ids)} period(s)")
    # Persisted in retrieval_plan (below), so how the walk went is visible per
    # run in an eval -- the verbose line alone cannot be attributed to a
    # question when several run concurrently.
    parsed["graph_walk"] = {
        "seeding": _tier if _cascade else "legacy",
        "seed_entities": len(seed_entity_ids),
        "stage": rel_stage,
        "contained_places": len(_places),
        "relation_matched_edges": len(_rel_edges),
        "nodes": len(bfs_nodes),
    }
    # What the question tied to and what each route found, for the question
    # evaluation (backend/app/evals). Ids and counts only, so a persisted run
    # stays small; classes are looked up by the evaluation, not here.
    _trace: dict[str, Any] = {
        "seeding": _tier if _cascade else "legacy",
        "seed_entities": [str(e) for e in seed_entity_ids],
        "seed_times": [str(t) for t in seed_time_ids],
        "named_places": [str(p) for p in _named_places],
        "contained_places": len(_places),
        "matched_classes": [c["iri"] for c in matched_classes[:50]],
        "walk_entities": len(expanded_entity_ids),
        "expanded_times": len(expanded_time_ids),
    }
    parsed["eval_trace"] = _trace
    if verbose:
        print(
            f"[query] graph expansion ({rel_stage}) yielded {len(bfs_nodes)} "
            f"nodes ({len(expanded_entity_ids)} entities, "
            f"{len(expanded_time_ids)} time_instances) via "
            f"{len(_rel_edges)} relation-matched edge(s)"
        )

    # -------- step 8: candidate retrieval --------
    async with session_scope() as session:
        # Graph relevance weighting. Without it the chunk ranking counts
        # entities equally, so the walk's `sim * decay^hop` -- the only
        # relevance signal the graph produces -- never reaches the ranker and a
        # chunk mentioning five weakly-reached entities outranks one mentioning
        # a single strong seed. `qa.graph_score_weighting: false` restores the
        # unweighted count.
        _weights: dict[uuid.UUID, float] | None = None
        if bool(_qa_cfg("graph_score_weighting", False)):
            _weights = {
                nid: float(meta.get("score") or 0.0)
                for (nid, ntype), meta in bfs_nodes.items() if ntype == "entity"
            }
            # Seeds merged in above may have no walk entry; they are the
            # strongest signal there is, so they must not weigh zero.
            for nid in seed_entity_ids:
                _weights.setdefault(nid, 1.0)
        ent_chunks = await retrieval_sql.fetch_candidate_chunks_for_entities(
            session, expanded_entity_ids, limit=500, weights=_weights,
        )
        time_chunks = await retrieval_sql.fetch_candidate_chunks_for_time_instances(
            session, expanded_time_ids, limit=200,
        )
        # Seed co-occurrence: chunks where the question's OWN entities (named
        # + concept seeds) and period meet. Needs no edge between them --
        # concept entities often have none -- and ranks by how many meet.
        cooc_chunks = (
            await retrieval_sql.fetch_chunks_by_seed_cooccurrence(
                session, seed_entity_ids, _concept_ids,
                expanded_time_ids if seed_time_ids else None,
                min_seeds=int(_qa_cfg("seed_cooccurrence_min", 2)),
                limit=int(_qa_cfg("seed_cooccurrence_limit", 100)),
            )
            if _cooccurrence else []
        )
        artifact_candidates = await retrieval_sql.fetch_candidate_artifacts_for_entities(
            session, expanded_entity_ids, limit=200,
        )
        # Only when the question named a period: an artifact dated to it is a
        # candidate on its own, and one ALSO about a seeded entity ranks first
        # because it sits in both RRF lists.
        time_artifacts = (
            await retrieval_sql.fetch_candidate_artifacts_for_time_instances(
                session, expanded_time_ids, limit=200,
            )
            if seed_time_ids else []
        )
        # Artifacts surfaced IN PARALLEL with graph seeding: a vector search over
        # every artifact, independent of which entities were reached. Adds
        # candidates only -- never seeds -- and they compete for the same
        # artifact slots in the evidence packet.
        global_artifact_ids: list[uuid.UUID] = []
        if mode != "artifact_only" and bool(_qa_cfg("global_artifact_search", True)):
            global_artifact_ids = await retrieval_sql.vector_search_all_artifacts(
                session, qvec, top_k=int(_qa_cfg("global_artifact_top_k", 40)),
            )

    # Document-level recall arm. `documents.embedding` has been written and
    # HNSW-indexed since 0001 but nothing ever read it. A document that is
    # ABOUT the query topic surfaces here even when no individual chunk
    # matches the query's vocabulary -- an independent path to the same
    # recall gap brand/generic names open at chunk level, and one that
    # needs no mined alias pair. `qa.document_arm_fraction: 0` disables it.
    #
    # `qa.document_arm` decides WHEN it runs. It used to run on every query,
    # and measurement said that costs precision for recall already had:
    # switching it off left every gold document and every fact-bearing chunk
    # in place while precision went 41% -> 46% and the packet shrank from 20
    # chunks to 17.5. So the default is `conditional` -- run it only where the
    # graph cannot answer: when the graph arm produced fewer than
    # `document_arm_min_chunks_factor` x `k_chunks` candidate chunks, it has
    # not given the ranker enough to work with, whatever the reason.
    #
    # It also used to fire whenever ANY seed entity had no relationships. With
    # concept seeds that is nearly every question: measured 2026-11-07 on 21
    # questions it fired on 19, 18 of them for that reason, while the graph
    # had returned 40-110 summary chunks. `qa.document_arm_dead_end_trigger:
    # true` restores it (with `document_arm_orphan_share` to narrow it).
    #
    # `always` restores the old behaviour, `off` disables it like document_arm_fraction: 0.
    _ft_share = _qa_cfg("fulltext_bridge_fraction", None)
    async with session_scope() as session:
        _total_docs = await retrieval_sql.active_document_count(session)
    _doc_floor = int(_qa_cfg("document_arm_min_documents", 3))
    _k_docs = documents_for_fraction(
        float(_qa_cfg("document_arm_fraction", 0.25)), _total_docs, minimum=_doc_floor
    )
    _doc_arm_mode = str(_qa_cfg("document_arm", "conditional")).lower()
    _graph_chunks = len({cid for cid, _ in ent_chunks + time_chunks})
    _doc_arm_floor = int(
        float(_qa_cfg("document_arm_min_chunks_factor", 3)) * int(_qa_cfg("k_chunks", 20))
    )
    _run_doc_arm = _doc_arm_mode == "always"
    _doc_arm_reason = "qa.document_arm=always"
    if _doc_arm_mode == "conditional" and _qa_flag("document_arm_dead_end_trigger", False):
        # With a share set, only named seeds count: a concept seed is often
        # unconnected by design, so it says nothing about what the graph can do.
        _orphan_share = float(_qa_cfg("document_arm_orphan_share", 0))
        _judged = (
            [e for e in seed_entity_ids if e not in _concept_ids]
            if _orphan_share > 0 else seed_entity_ids
        )
        _orphan_seeds: list[uuid.UUID] = []
        if _judged:
            async with session_scope() as session:
                _orphan_seeds = await retrieval_sql.entities_without_relationships(
                    session, _judged
                )
        if dead_end_seeds_trigger(len(_orphan_seeds), len(_judged), _orphan_share):
            _run_doc_arm = True
            _doc_arm_reason = (
                f"{len(_orphan_seeds)}/{len(_judged)} seed entity(ies) "
                f"have no relationships"
            )
    if _doc_arm_mode == "conditional" and not _run_doc_arm:
        if _graph_chunks < _doc_arm_floor:
            _run_doc_arm = True
            _doc_arm_reason = (
                f"graph arm returned {_graph_chunks} chunk(s), "
                f"below the {_doc_arm_floor} floor"
            )
    doc_chunks: list[tuple[uuid.UUID, float]] = []
    _doc_ids: list[uuid.UUID] = []
    if _k_docs > 0 and _run_doc_arm:
        async with session_scope() as session:
            _doc_ids = await retrieval_sql.vector_search_documents(
                session, qvec, top_k=_k_docs,
            )
            if _doc_ids:
                doc_chunks = await retrieval_sql.fetch_chunks_for_documents(
                    session, _doc_ids, qvec, limit=300,
                    per_document_limit=int(
                        _qa_cfg("max_fulltext_chunks_per_document", 50)
                    ),
                )
        if verbose:
            print(
                f"[query] document arm ({_doc_arm_reason}): "
                f"{len(_doc_ids)} document(s) -> {len(doc_chunks)} chunk(s)"
            )
    elif verbose and _k_docs > 0:
        print(
            f"[query] document arm skipped: graph arm returned "
            f"{_graph_chunks} chunk(s) (floor {_doc_arm_floor})"
        )

    # Concept areas: the terms in the question, down the class tree, to the chunks
    # about those classes' entities. Its own route, so a broad area is not limited
    # by a seed cap or by what the walk reached.
    area_ranked: list[tuple[uuid.UUID, float]] = []
    _area_classes: list[uuid.UUID] = []
    if _qa_flag("concept_areas", True):
        async with session_scope() as session:
            _term_classes = await term_classes(session)
            _area_classes = classes_in_question(resolved_query, _term_classes)
            area_ranked = await area_chunks(
                session, _area_classes,
                [e for e in seed_entity_ids if e not in _concept_ids],
                limit=int(_qa_cfg("concept_area_chunk_limit", 100)),
                related=_qa_flag("concept_area_related", True),
            )
        if verbose and _area_classes:
            _labels = {c: label for c, label, _ in _term_classes}
            print(f"[query] concept areas: {[_labels[c] for c in _area_classes]} "
                  f"-> {len(area_ranked)} chunk(s), "
                  f"{sum(1 for _, s in area_ranked if s >= 1000)} also naming a seed")
    candidate_chunk_ids = list(
        {cid for cid, _ in ent_chunks + time_chunks + doc_chunks + cooc_chunks + area_ranked}
    )
    _graph_route_ids = {cid for cid, _ in ent_chunks + time_chunks + cooc_chunks + area_ranked}
    _doc_arm_ids = {cid for cid, _ in doc_chunks}
    _trace.update({
        "walk_chunks": len(ent_chunks),
        "time_chunks": len(time_chunks),
        "cooccurrence_chunks": len(cooc_chunks),
        "concept_area_classes": [str(c) for c in _area_classes],
        "concept_area_chunks": len(area_ranked),
        "doc_arm": {
            "fired": bool(_k_docs > 0 and _run_doc_arm),
            "reason": _doc_arm_reason if _run_doc_arm else "",
            "limit": _k_docs,
            "documents": len(_doc_ids),
            "chunks": len(doc_chunks),
        },
    })
    if verbose and cooc_chunks:
        print(f"[query] seed co-occurrence: {len(cooc_chunks)} chunk(s) hold >= "
              f"{int(_qa_cfg('seed_cooccurrence_min', 2))} seeds "
              f"(best score {cooc_chunks[0][1]:g})")
        async with session_scope() as session:
            _names = await retrieval_sql.describe_for_log(
                session, chunk_ids=[cid for cid, _ in cooc_chunks[:5]])
        for _cid, _score in cooc_chunks[:5]:
            print(f"[query]   {_names.get(_cid, _cid)}  score {_score:g}")
    candidate_artifact_ids = [aid for aid, _ in artifact_candidates]
    for _tid, _ in time_artifacts:
        if _tid not in candidate_artifact_ids:
            candidate_artifact_ids.append(_tid)
    if verbose and time_artifacts:
        print(f"[query] time-linked artifacts: {len(time_artifacts)}")
    for _gid in global_artifact_ids:
        if _gid not in candidate_artifact_ids:
            candidate_artifact_ids.append(_gid)

    # Artifact -> chunk bridge. `artifact_sources` records which chunk every
    # artifact was distilled from (1,277 of 1,278 artifacts on the
    # websearch-geo-time build) and until now NOTHING in retrieval read it --
    # the Milestone-H chain answer -> artifact -> chunk -> document was only
    # half wired. An artifact could win an evidence slot while the passage
    # behind it appeared only if that chunk happened to win a slot of its own.
    #
    # `qa.artifact_chunk_bridge`:
    #   off         today's behaviour
    #   candidates  every candidate artifact's source chunks join the chunk
    #               pool, and the ranker decides -- widest recall, but spends
    #               chunk slots on text the artifact already condensed
    #   selected    only the source chunks of the TOP artifacts by vector
    #               rank, so the bridge follows relevance rather than volume
    _bridge = str(_qa_cfg("artifact_chunk_bridge", "selected")).lower()
    if _bridge in ("candidates", "selected") and candidate_artifact_ids:
        _src = candidate_artifact_ids
        if _bridge == "selected":
            _top = int(_qa_cfg("artifact_chunk_bridge_top_artifacts", 10))
            _ranked = [a for a in global_artifact_ids if a in set(candidate_artifact_ids)]
            _src = (_ranked or candidate_artifact_ids)[:_top]
        async with session_scope() as session:
            _pairs = await retrieval_sql.fetch_chunks_for_artifacts(
                session, _src,
                limit=int(_qa_cfg("artifact_chunk_bridge_limit", 300)),
            )
        _before = len(candidate_chunk_ids)
        _have = set(candidate_chunk_ids)
        for _aid, _cid in _pairs:
            if _cid not in _have:
                candidate_chunk_ids.append(_cid)
                _have.add(_cid)
        if verbose:
            print(
                f"[query] artifact->chunk bridge ({_bridge}): "
                f"{len(_src)} artifact(s) -> {len(candidate_chunk_ids) - _before} "
                f"new chunk(s) (pool {_before} -> {len(candidate_chunk_ids)})"
            )
    if verbose and global_artifact_ids:
        print(f"[query] global artifact search: {len(global_artifact_ids)} "
              f"artifact(s); {len(candidate_artifact_ids)} artifact candidates total")

    # Document-mediated table inclusion: pull every StructuredTable
    # artifact derived from a document that owns at least one of our
    # candidate chunks. Without this step, revenue / financial-data
    # tables that don't repeat the company name inside their cells get
    # missed -- the entity-anchored artifact path only catches tables
    # with direct entity edges (~10-15% of tables in practice). With
    # this step, asking "BHP's 2025 revenue" pulls every table from the
    # BHP 10-K into the candidate pool, where vector rerank then
    # surfaces the actually-relevant revenue table by similarity to the
    # query probes. Bounded at 200 tables to keep Stage-9 vector-rerank
    # cheap; the limit only bites for queries that match very many
    # documents simultaneously.
    if candidate_chunk_ids:
        async with session_scope() as session:
            doc_table_candidates = (
                await retrieval_sql.fetch_table_artifacts_for_chunks(
                    session, candidate_chunk_ids, limit=200,
                )
            )
        # Avoid duplicates if a table was already in candidate_artifact_ids
        # via a direct entity edge.
        already_in = set(candidate_artifact_ids)
        for aid, _ in doc_table_candidates:
            if aid not in already_in:
                candidate_artifact_ids.append(aid)
                already_in.add(aid)
        if verbose:
            n_added = len(candidate_artifact_ids) - len(artifact_candidates)
            print(
                f"[query] document-mediated tables added: {n_added} "
                f"StructuredTable artifact(s) (now {len(candidate_artifact_ids)} "
                f"total artifact candidates)"
            )

    # -------- artifact_only: run graphrag over ALL artifacts, no chunks --------
    if mode == "artifact_only":
        # Keep the entity-linked artifacts (graph arm, already in
        # candidate_artifact_ids) and add a GLOBAL vector pass over every
        # artifact -- so Insights / Recommendations / Summaries that carry no
        # entity edge are also in scope. Then disable the chunk arm entirely:
        # answers are synthesized from artifacts only.
        async with session_scope() as session:
            global_arts = await retrieval_sql.vector_search_all_artifacts(
                session, qvec, top_k=max(top_k * 3, 120),
            )
        _seen_a = set(candidate_artifact_ids)
        for aid in global_arts:
            if aid not in _seen_a:
                candidate_artifact_ids.append(aid)
                _seen_a.add(aid)
        candidate_chunk_ids = []   # no chunk arm
        ent_chunks = []            # -> empty graph_chunk_ranking; no chunk leakage
        cooc_chunks = []
        if verbose:
            print(
                f"[query] artifact_only: {len(candidate_artifact_ids)} artifact "
                f"candidate(s) (entity-linked + global vector); chunk arm off"
            )

    # -------- step 8.5: full-text bridge --------
    # When documents owning our candidate (summary) chunks also carry verbatim
    # full-text chunks (ingested with --full-text-chunks), swap them into the
    # candidate pool so retrieval runs over verbatim text (better recall + exact
    # citations). The graph entered via summary-chunk entity edges; here we exit
    # into full text, document-mediated (mirrors the table bridge above). The
    # graph-coverage signal is propagated to the fulltext chunks by document.
    # No-op when no full-text chunks exist → identical to prior behavior.
    graph_chunk_ranking: list[uuid.UUID] = [cid for cid, _ in ent_chunks]
    if candidate_chunk_ids:
        ft_rows: list[tuple[uuid.UUID, float, uuid.UUID]] = []
        chunk_doc_map: dict[uuid.UUID, uuid.UUID] = {}
        async with session_scope() as session:
            # Rank documents by what the GRAPH routes found in them. Counting
            # every candidate chunk let the document arm's chunks (up to 50 per
            # document) outrank the documents the graph reached: measured
            # 2026-11-07, the limit cut 5-9 graph documents on 20 of 21
            # questions. `qa.fulltext_bridge_rank_by: all` restores that.
            _rank_by_graph = str(_qa_cfg("fulltext_bridge_rank_by", "graph")).lower() == "graph"
            # Which documents to expand and which of their passages to take:
            # see services/fulltext_bridge.py. The defaults (count, question)
            # run the original code below unchanged.
            _doc_rank_mode = str(_qa_cfg("fulltext_bridge_document_rank", "count")).lower()
            _passage_mode = str(_qa_cfg("fulltext_bridge_passages", "question")).lower()
            if _doc_rank_mode not in DOCUMENT_RANKS:
                _doc_rank_mode = "count"
            if _passage_mode not in PASSAGE_MODES:
                _passage_mode = "question"
            if _doc_rank_mode == "best" or _passage_mode == "anchors":
                _routes = [ent_chunks, time_chunks, cooc_chunks, area_ranked]
                if not _rank_by_graph:
                    _routes.append(doc_chunks)
                _scores = route_scores(_routes)
                _c_doc = await retrieval_sql.fetch_chunk_document_ids(
                    session, candidate_chunk_ids)
                _ft_docs = await retrieval_sql.fulltext_document_ids(
                    session, set(_c_doc.values()))
                _max_ft_docs = (
                    documents_for_fraction(float(_ft_share), _total_docs, minimum=_doc_floor)
                    if _ft_share is not None
                    else int(_qa_cfg("fulltext_bridge_max_documents", 10))
                )
                _ranked_docs = rank_documents(_scores, _c_doc, mode=_doc_rank_mode,
                                              candidates=_ft_docs)
                _by_doc = {d: b for d, b, _ in _ranked_docs}
                _kept_list = [d for d, _, _ in (
                    _ranked_docs[:_max_ft_docs] if _max_ft_docs > 0 else _ranked_docs)]
                _keep_docs = set(_kept_list)
                if _passage_mode == "anchors":
                    _summary_ids = await retrieval_sql.summary_chunk_ids(
                        session, set(_scores))
                    _anchors = pick_anchors(
                        _scores, _c_doc, _kept_list,
                        per_document=int(_qa_cfg("fulltext_bridge_anchors_per_document", 5)),
                        allowed=_summary_ids)
                    ft_rows = await retrieval_sql.fetch_fulltext_passages_for_anchors(
                        session, _anchors, _kept_list, qvec,
                        per_anchor=int(_qa_cfg("fulltext_bridge_per_anchor", 5)),
                        question_chunks=int(_qa_cfg("fulltext_bridge_question_chunks", 3)),
                        document_scores={d: _by_doc.get(d, 0.0) for d in _kept_list},
                    )
                    _trace["fulltext_bridge_anchors"] = len(_anchors)
                else:
                    # Question-nearest passages of the documents ranked by best
                    # score; each passage carries its document's score.
                    _rows = await retrieval_sql.fetch_fulltext_chunks_for_chunks(
                        session,
                        [c for c in candidate_chunk_ids if _c_doc.get(c) in _keep_docs],
                        qvec,
                        limit=int(_qa_cfg("fulltext_bridge_limit", 500)),
                        per_document_limit=int(
                            _qa_cfg("max_fulltext_chunks_per_document", 50)),
                    )
                    _order = {d: i for i, d in enumerate(_kept_list)}
                    _rows.sort(key=lambda r: _order.get(r[2], len(_order)))
                    ft_rows = [(c, _by_doc.get(d, 0.0), d) for c, _, d in _rows]
                _trace["fulltext_bridge_mode"] = f"{_doc_rank_mode}/{_passage_mode}"
            else:
                _rank_by_graph = str(_qa_cfg("fulltext_bridge_rank_by", "graph")).lower() == "graph"
                ft_rows = await retrieval_sql.fetch_fulltext_chunks_for_chunks(
                    session, candidate_chunk_ids, qvec,
                    limit=int(_qa_cfg("fulltext_bridge_limit", 500)),
                    per_document_limit=int(
                        _qa_cfg("max_fulltext_chunks_per_document", 50)
                    ),
                    rank_chunk_ids=list(_graph_route_ids) if _rank_by_graph else None,
                )
                # Expand only the documents the graph ranked HIGHEST, not every
                # document it touched. On the 66-doc build the bridge was pulling
                # 464 verbatim chunks from 62 of 66 documents -- effectively the
                # whole corpus -- and "which cities are in India" then failed to
                # rank its answer among 650 candidates, where 186 had found it.
                # `hits` is the number of candidate chunks the document owns, so
                # this follows the graph's own document ranking.
                _max_ft_docs = (
                    documents_for_fraction(float(_ft_share), _total_docs, minimum=_doc_floor)
                    if _ft_share is not None
                    else int(_qa_cfg("fulltext_bridge_max_documents", 10))
                )
                _by_doc: dict[uuid.UUID, float] = {}
                for _c, _h, _d in ft_rows:
                    _by_doc[_d] = max(_by_doc.get(_d, 0.0), float(_h))
                _keep_docs = set(_by_doc)
                if _max_ft_docs > 0 and ft_rows:
                    _keep_docs = {
                        d for d, _ in sorted(
                            _by_doc.items(), key=lambda kv: kv[1], reverse=True
                        )[:_max_ft_docs]
                    }
                    ft_rows = [r for r in ft_rows if r[2] in _keep_docs]
            # Which documents the limit cut, by the route that brought them in:
            # a graph route (walk, time, co-occurrence, concept area), only the
            # document arm, or only the artifact->chunk bridge.
            _doc_of = await retrieval_sql.fetch_chunk_document_ids(
                session, candidate_chunk_ids)
            _graph_docs = {d for c, d in _doc_of.items() if c in _graph_route_ids}
            _arm_docs = {d for c, d in _doc_of.items() if c in _doc_arm_ids} - _graph_docs
            _bridged = set(_by_doc)
            _trace["fulltext_bridge"] = {
                "limit": _max_ft_docs,
                "candidate_documents": len(_bridged),
                "graph_documents": len(_bridged & _graph_docs),
                "doc_arm_only_documents": len(_bridged & _arm_docs),
                "other_only_documents": len(_bridged - _graph_docs - _arm_docs),
                "kept": len(_keep_docs),
                "graph_documents_cut": len((_bridged & _graph_docs) - _keep_docs),
                "doc_arm_only_kept": len(_keep_docs & _arm_docs),
            }
            if ft_rows:
                chunk_doc_map = await retrieval_sql.fetch_chunk_document_ids(
                    session, candidate_chunk_ids,
                )
        if ft_rows:
            ft_doc_ids = {did for _, _, did in ft_rows}
            ft_ids = [cid for cid, _, _ in ft_rows]
            # ADD full text, do not REPLACE the summary chunks.
            #
            # This used to keep summary chunks only for documents with no
            # full-text version -- which, on a corpus ingested wholesale with
            # `--full-text-chunks`, is no documents at all. The entire
            # graph-selected pool was discarded and replaced by every
            # full-text chunk of the same documents: measured on the 66-doc
            # build, 127 curated chunks became 413 verbatim ones and two
            # enumeration questions that the 30-doc build answered correctly
            # started returning "the retrieved evidence contains no specific
            # list". Both answers lived in a summary chunk the graph had
            # already picked, and both came back when the bridge was disabled.
            #
            # The summary chunks are what the entity graph was built from and
            # what the graph arm actually chose; their document's full-text
            # chunks inherit a document-level score, not that specific match.
            # Keeping both and letting RRF fusion decide is how the table and
            # artifact bridges already work -- this one was the odd one out.
            #
            # `qa.fulltext_bridge_replaces_summary: true` restores the old
            # behaviour.
            _replace = bool(_qa_cfg("fulltext_bridge_replaces_summary", False))
            if _replace:
                kept_summary = [
                    cid for cid in candidate_chunk_ids
                    if chunk_doc_map.get(cid) not in ft_doc_ids
                ]
            else:
                kept_summary = list(candidate_chunk_ids)
            _have = set(kept_summary)
            candidate_chunk_ids = kept_summary + [
                cid for cid in ft_ids if cid not in _have
            ]
            # Propagate graph scores: fulltext chunks inherit their document's
            # candidate-chunk count; summary chunks keep their entity score.
            ent_score = {cid: sc for cid, sc in ent_chunks}
            if _trace.get("fulltext_bridge_mode"):
                # The new bridge scores passages 0-1; scale the walk scores the
                # same way (same order) so the two interleave in the graph vote.
                ent_score = route_scores([ent_chunks])
            scored = [(cid, ent_score.get(cid, 0.0)) for cid in kept_summary]
            scored += [(cid, hits) for cid, hits, _ in ft_rows
                       if cid not in _have]
            scored.sort(key=lambda t: t[1], reverse=True)
            graph_chunk_ranking = [cid for cid, _ in scored]
            if verbose:
                print(
                    f"[query] full-text bridge ("
                    f"{'replace' if _replace else 'augment'}): "
                    f"{len(ft_ids)} fulltext chunk(s) across "
                    f"{len(ft_doc_ids)} doc(s); kept {len(kept_summary)} "
                    f"summary chunk(s); candidate pool now "
                    f"{len(candidate_chunk_ids)}"
                )

    if not candidate_chunk_ids and not candidate_artifact_ids:
        if verbose:
            print("[query] zero candidates from graph; falling back to global vector search")
        # Pure vector fallback. Helps when the query has no entity/class
        # match (e.g. abstract questions about the corpus). Prefer full-text
        # chunks globally when any exist (verbatim citations); else summary.
        async with session_scope() as session:
            r = await session.execute(
                sql_text("""
                SELECT id FROM graphrag.chunks
                 WHERE embedding IS NOT NULL AND status='ACTIVE'
                   AND (kind = 'fulltext' OR NOT EXISTS (
                         SELECT 1 FROM graphrag.chunks
                          WHERE kind = 'fulltext' AND status = 'ACTIVE'))
                 ORDER BY embedding <-> CAST(:probe AS vector)
                 LIMIT :limit
                """),
                {"probe": _vec_str(qvec), "limit": top_k * 2},
            )
            candidate_chunk_ids = [row[0] for row in r.all()]

    if verbose:
        print(
            f"[query] candidates: chunks={len(candidate_chunk_ids)} "
            f"artifacts={len(candidate_artifact_ids)}"
        )

    # -------- step 9: multi-probe vector rerank --------
    probes = [resolved_query]
    if decompose:
        _intent = (parsed.get("intent") or "").lower()
        # Use the PARSED entity list (clean, distinct names the LLM extracted --
        # e.g. Ozempic, Mounjaro, Trulicity, Victoza) rather than matched_entities,
        # which holds many surface-form variants of the same drug (Ozempic pen,
        # OZEMPIC, MOUNJARO KwikPen, ...). Dedupe case-insensitively, keep order.
        _ent_names: list[str] = []
        _seen_ent: set[str] = set()
        for _n in (parsed.get("entities") or []):
            _k = (_n or "").strip().lower()
            if _k and _k not in _seen_ent:
                _seen_ent.add(_k)
                _ent_names.append(_n.strip())
        _max_ent = int(
            get_settings().app_config.get("qa", {}).get("max_entity_probes", 8)
        )
        # Comparison/enumeration over many entities: fan out ONE probe per entity
        # so rerank surfaces each competitor evenly (not just the 1-2 a generic
        # decompose named). Else fall back to the generic decompose.
        if _use_entity_probes(_intent, len(_ent_names), _max_ent):
            for p in await _entity_probes(router, resolved_query, _ent_names[:_max_ent]):
                if p.strip() and p.strip() != resolved_query.strip():
                    probes.append(p)
            if verbose:
                print(
                    f"[query] entity-probe fan-out ({_intent}, "
                    f"{len(_ent_names)} entities): {len(probes) - 1} per-entity probe(s)"
                )
        else:
            sub_qs = await _query_decompose(router, resolved_query)
            for sq in sub_qs:  # keep up to max_probes total; always include original
                if len(probes) >= max_probes:
                    break
                if sq.strip() and sq.strip() != resolved_query.strip():
                    probes.append(sq)

    # Keyword route: the passages whose WORDS match each probe, from every
    # active chunk. They join the candidates (so the probes score them too) and
    # each list is its own vote below. Runs on the probes as written: other
    # names join a word's group (see keyword_search) instead of the probe text.
    keyword_rankings: list[list[uuid.UUID]] = []
    if _qa_flag("keyword_search", True) and mode != "artifact_only":
        async with session_scope() as session:
            if await keyword_search.available(session):
                _names = await keyword_search.entity_names(
                    session, parsed.get("entities") or [])
                _names += [keyword_search.Name(t, x, keyword_search.ALIAS_WEIGHT)
                           for t, xs in (aliases or {}).items() for x in xs]
                for p in probes:
                    hits = await keyword_search.search(
                        session, p, names=_names,
                        limit=int(_qa_cfg("keyword_top_k", 30)))
                    if hits:
                        keyword_rankings.append([cid for cid, _ in hits])
            elif verbose:
                print("[query] keyword search is on but the database has no keyword "
                      "index -- run db-migrate")
        _have = set(candidate_chunk_ids)
        _kw_new = [c for c in dict.fromkeys(c for lst in keyword_rankings for c in lst)
                   if c not in _have]
        candidate_chunk_ids = list(candidate_chunk_ids) + _kw_new
        _trace["keyword_search"] = {
            "lists": len(keyword_rankings),
            "chunks": len({c for lst in keyword_rankings for c in lst}),
            "new_candidates": len(_kw_new),
        }
        if verbose:
            print(f"[query] keyword search: {_trace['keyword_search']}")

    # Alias injection, applied to whichever probe set was built above.
    # The chunk that broke the reported query says "MOUNJARO" and never
    # "tirzepatide"; without the brand name in a probe, no probe can
    # reach it.
    probes = _apply_aliases_to_probes(probes, aliases, verbose=verbose)

    if verbose:
        print(f"[query] probes ({len(probes)}): {probes}")

    probe_vecs = await embedder.embed_query(probes)

    # Rerank all probes on ONE session so the per-connection query-plan cache /
    # warm pgvector state is reused (first rerank ~cold, the rest are ~5x faster).
    # NOTE: do NOT parallelize with a session-per-probe here -- on a CPU-limited
    # pooled Postgres (Supabase) concurrent queries serialize AND each fresh
    # session pays the cold cost, which is strictly slower. The id-filtered
    # rerank can't use the HNSW index (exact scan), so the real levers are fewer
    # probes (max_probes) and a smaller candidate set, not concurrency.
    chunk_rankings: list[list[uuid.UUID]] = []
    # One weight per entry in `chunk_rankings`, so the voters that carry more
    # information can outvote the ones that carry less. See `rrf_fuse`.
    chunk_weights: list[float] = []
    artifact_rankings: list[list[uuid.UUID]] = []
    # Score EVERY probe before trimming any: the floor's real question is
    # "did this probe do worse than its siblings", which is a comparison and
    # cannot be answered one probe at a time. Trimming inside the loop is what
    # forced an absolute threshold, and an absolute threshold cannot tell a
    # probe that matched nothing from a probe whose QUESTION is phrased
    # abstractly. Measured on "which players signed with or transferred to new
    # teams": all five probes landed in a 0.075-wide band (1.0222-1.0973) and
    # the fixed 1.05 cut through the middle of it, discarding four probes that
    # had found material just as good as the one it kept.
    _scored: list[tuple[str, list[tuple[uuid.UUID, float]],
                        list[tuple[uuid.UUID, float]]]] = []
    async with session_scope() as session:
        for probe_text, pvec in zip(probes, probe_vecs, strict=False):
            ranked = await retrieval_sql.vector_rerank_chunks(
                session, candidate_chunk_ids, pvec, top_k=top_k * 3,
            )
            ranked_a: list[tuple[uuid.UUID, float]] = []
            if candidate_artifact_ids:
                ranked_a = await retrieval_sql.vector_rerank_artifacts(
                    session, candidate_artifact_ids, pvec, top_k=top_k,
                )
            _scored.append((probe_text, ranked, ranked_a))

    # Best hit any probe achieved -- the reference point for the relative test.
    _cohort_best = min(
        (min(d for _, d in r) for _, r, _ in _scored if r), default=None
    )
    _w_probe = float(_qa_cfg("rrf_weight_probe", 1.0))
    for probe_text, ranked, ranked_a in _scored:
        chunk_rankings.append(
            _trim_by_distance(ranked, label=probe_text, verbose=verbose,
                              cohort_best=_cohort_best)
        )
        chunk_weights.append(_w_probe)
        if ranked_a:
            artifact_rankings.append(
                _trim_by_distance(ranked_a, cohort_best=_cohort_best)
            )

    # Graph-distance ranking: BFS score per chunk (via its entities). Uses the
    # entity-coverage ranking from step 8, propagated to full-text chunks by the
    # step-8.5 bridge when present (else identical to `ent_chunks`).
    # The graph voter, weighted by HOW the graph found these chunks. A
    # relationship hop that matched the question's own relation is a far more
    # specific claim than a broad neighbourhood walk, and previously both cast
    # the same single vote -- which is why a chunk near the top of three probe
    # rankings outvoted a precisely-walked one 3:1.
    _w_graph = float(
        _qa_cfg("rrf_weight_graph_walk", 1.0)
        if rel_stage in ("anchored", "unanchored")
        else _qa_cfg("rrf_weight_graph_broad", 1.0)
    )
    chunk_rankings.append(graph_chunk_ranking)
    chunk_weights.append(_w_graph)
    # Seed co-occurrence as its own voter: a chunk holding both of the
    # question's entities (or an entity and its period) outranks one that
    # merely sits near many reached entities.
    if cooc_chunks:
        _cand = set(candidate_chunk_ids)
        _cooc_ranking = [cid for cid, _ in cooc_chunks if cid in _cand]
        if _cooc_ranking:
            chunk_rankings.append(_cooc_ranking)
            chunk_weights.append(float(_qa_cfg("rrf_weight_seed_cooccurrence", 1.0)))
    if area_ranked:
        _cand = set(candidate_chunk_ids)
        _area_ranking = [cid for cid, _ in area_ranked if cid in _cand]
        if _area_ranking:
            chunk_rankings.append(_area_ranking)
            chunk_weights.append(float(_qa_cfg("rrf_weight_concept_area", 1.0)))
    # Document-similarity ranking as its own RRF voter. Filtered to the
    # surviving candidate set -- the step-8.5 bridge may have swapped a
    # document's summary chunks out for its full-text ones, and voting for
    # a chunk that is no longer a candidate would burn a top_k slot on a
    # row that gets dropped again at context-packing time.
    if doc_chunks:
        _cand = set(candidate_chunk_ids)
        _doc_ranking = [cid for cid, _ in doc_chunks if cid in _cand]
        if _doc_ranking:
            chunk_rankings.append(_doc_ranking)
            chunk_weights.append(float(_qa_cfg("rrf_weight_document", 1.0)))
    for _kw in keyword_rankings:
        chunk_rankings.append(_kw)
        chunk_weights.append(float(_qa_cfg("rrf_weight_keyword", 1.0)))
    if artifact_candidates:
        artifact_rankings.append([aid for aid, _ in artifact_candidates])
    if time_artifacts:
        artifact_rankings.append([aid for aid, _ in time_artifacts])

    # Records whether step 10b ran, for retrieval_plan (see below).
    _rerank_note: dict[str, Any] | None = None

    # -------- step 10: RRF fusion --------
    if mode == "artifact_only":
        fused_chunks: list[tuple[uuid.UUID, float]] = []
    else:
        _fused_all = rrf_fuse(chunk_rankings, weights=chunk_weights)
        if verbose:
            print(
                f"[query] RRF voters: {len(chunk_rankings)} "
                f"(weights {[round(w, 2) for w in chunk_weights]}; "
                f"graph={_w_graph} via {rel_stage})"
            )
        # -------- step 10b: optional vector rerank of the fused pool --------
        # RRF fuses rank ORDER and throws the distances away (see
        # `_trim_by_distance`), so a chunk that merely placed well across
        # several probes can outrank one that is genuinely closer to the
        # question. This re-sorts the fused pool by L2 distance to the
        # ORIGINAL question embedding, which is the signal fusion discarded.
        #
        # It runs on a pool WIDER than top_k and BEFORE the cap + truncation,
        # so it can swap a better chunk into the final set rather than merely
        # reorder the ones RRF already chose -- reordering alone would not
        # move precision, which is the point of the flag.
        #
        # Each chunk keeps its ORIGINAL RRF score: `cap_per_source` reads that
        # score as higher-is-better, and it is persisted to
        # `retrieval_evidence.score`. Substituting a distance (lower-is-better)
        # would silently invert both. The consequence is that score is no
        # longer monotonic with rank on a reranked run, so the run records
        # `retrieval_plan.rerank` to say the ordering key is not the score.
        _rerank_on = (
            bool(_qa_cfg("rerank_after_fusion", False)) if rerank is None
            else bool(rerank)
        )
        if _rerank_on and _fused_all:
            _pool_mult = max(1, int(_qa_cfg("rerank_pool_multiplier", 3)))
            _pool = _fused_all[: top_k * _pool_mult]
            _pool_ids = [cid for cid, _ in _pool]
            async with session_scope() as session:
                _reranked = await retrieval_sql.vector_rerank_chunks(
                    session, _pool_ids, qvec, top_k=len(_pool_ids)
                )
            if _reranked:
                _rrf_score = dict(_pool)
                _order = [cid for cid, _ in _reranked]
                # Anything the rerank did not return (no embedding) keeps its
                # RRF position behind the reranked head, rather than vanishing.
                _seen = set(_order)
                _tail = [cid for cid, _ in _pool if cid not in _seen]
                _fused_all = (
                    [(cid, _rrf_score[cid]) for cid in _order + _tail]
                    + _fused_all[top_k * _pool_mult :]
                )
                _rerank_note = {
                    "applied": True,
                    "pool": len(_pool_ids),
                    "pool_multiplier": _pool_mult,
                    "note": "ordered by distance to the question embedding; "
                            "score column remains the RRF score",
                }
                if verbose:
                    print(
                        f"[query] reranked {len(_pool_ids)} fused chunk(s) "
                        f"against the question embedding"
                    )
        # Cap one document's share BEFORE truncating to top_k. RRF's usual
        # defence is agreement between independent lists, but all three
        # voters here run over the same candidate pool -- when that pool is
        # concentrated they agree rather than cross-check, and one document
        # took all 30 evidence slots while 20 documents held the relevant
        # section. Capping after fusion keeps relevance in charge of the
        # ordering and only trims the monopoly.
        _cap = _resolve_doc_cap(_qa_cfg("max_chunks_per_document", 0.75), top_k)
        if _cap > 0:
            async with session_scope() as session:
                _doc_of = await retrieval_sql.fetch_chunk_document_ids(
                    session, [cid for cid, _ in _fused_all[: top_k * 4]]
                )
            _fused_all = cap_per_source(
                _fused_all, _doc_of, _cap,
                relevance_ratio=float(_qa_cfg("diversity_relevance_ratio", 0.0)),
            )
        fused_chunks = _fused_all[:top_k]
        # -------- step 10c: full-text source of each summary chunk found --------
        # A summary chunk the retrieval found may have lost the link the
        # question needs (a summary lists "Companies: X" and "Locations: Y"
        # apart; the source line says "made by X, Y"). Each summary chunk in
        # the final list brings the full-text passage(s) it was written from:
        # the passages of its document sharing its rarest words (names,
        # numbers, codes), the question's words breaking ties among them.
        # A source goes right after its summary, with its score; at most
        # `keyword_bridge_max_added` sources are added on top of top_k.
        if _qa_flag("keyword_bridge", True) and fused_chunks:
            async with session_scope() as session:
                if await keyword_search.available(session):
                    _kb_names = await keyword_search.entity_names(
                        session, parsed.get("entities") or [])
                    _kb_names += [keyword_search.Name(t, x, keyword_search.ALIAS_WEIGHT)
                                  for t, xs in (aliases or {}).items() for x in xs]
                    _src = await keyword_search.source_passages(
                        session, [c for c, _ in fused_chunks], question=resolved_query,
                        names=_kb_names,
                        per_summary=int(_qa_cfg("keyword_bridge_per_summary", 1)),
                        pool=int(_qa_cfg("keyword_bridge_pool", 6)))
                    fused_chunks, _kb_added = keyword_search.place_sources(
                        fused_chunks, _src,
                        max_added=int(_qa_cfg("keyword_bridge_max_added", 8)))
                    _trace["keyword_bridge"] = {
                        "summaries": len(_src),
                        "sources_found": sum(len(v) for v in _src.values()),
                        "added": len(_kb_added),
                    }
                    if verbose:
                        print(f"[query] keyword bridge: {_trace['keyword_bridge']}")
    # artifact_only packs a full artifact context (not top_k//2).
    _art_k = top_k if mode == "artifact_only" else top_k // 2
    fused_artifacts = rrf_fuse(artifact_rankings)[:_art_k]

    # -------- step 11: pack context --------
    _fused_chunk_ids = [cid for cid, _ in fused_chunks]
    async with session_scope() as session:
        chunk_rows = await retrieval_sql.fetch_chunk_text(session, _fused_chunk_ids)
        artifact_rows = await retrieval_sql.fetch_artifact_rows(
            session, [aid for aid, _ in fused_artifacts]
        )
        # Attribution: which entities each surviving chunk is actually
        # about. One query over the final top-k, so the synthesis can be
        # told that a passage concerns dulaglutide and must not be quoted
        # as tirzepatide's dose.
        chunk_entities = await retrieval_sql.fetch_chunk_entity_names(
            session, _fused_chunk_ids
        )
        # Same idea for time: a date-scoped question ("by 2025") can only be
        # honoured if each passage carries the period it concerns.
        chunk_times = await retrieval_sql.fetch_chunk_time_labels(
            session, _fused_chunk_ids
        )

    evidence: list[dict[str, Any]] = []
    for rank, (cid, score) in enumerate(fused_chunks, start=1):
        info = chunk_rows.get(cid)
        if info is None:
            continue
        evidence.append({
            "kind": "chunk",
            # `node_id` is the chunk's primary-key UUID; persisted as
            # retrieval_evidence.evidence_uuid so downstream consumers can
            # JOIN back to chunks.id without parsing the IRI string.
            "node_id": cid,
            "iri": info["iri"],
            "rank": rank,
            "score": score,
            "text": info["text"],
            "document_iri": info["document_iri"],
            "document_title": info["document_title"],
            "entities": chunk_entities.get(cid, []),
            # Pre-rendered span string, not a list: placing both endpoints
            # requires seeing all of a chunk's periods (see
            # retrieval_sql._render_time_span).
            "times": chunk_times.get(cid, ""),
        })
    # -------- entity -> entity relationships --------
    #
    # The third kind of evidence, and the only one not routed through RRF.
    # Fusion ranks a single flat id space (chunk UUIDs), so a triple cannot
    # travel through it -- entities were projected to chunks at step 8 and the
    # relationship was dropped there. Measured consequence: a corpus holding
    # 14 `defeated`/`advancedOver` edges answered "which teams defeated which
    # other teams" with "the retrieved evidence contains no information",
    # because every fact the model can see arrives as chunk prose.
    #
    # These are appended, not fused: the edges are already scoped to the
    # entities BFS reached, and each carries the verbatim quote that
    # extraction verified, so they are evidence in their own right rather
    # than candidates competing with passages.
    _rel_cap = max(0, int(_qa_cfg("max_relationship_evidence", 25)))
    rel_evidence: list[dict[str, Any]] = []
    if _rel_cap > 0 and expanded_entity_ids:
        async with session_scope() as session:
            # Fetch WIDE, then rank against the question and cut. Fetching
            # straight to the cap ordered by (support, subject name) meant the
            # cut was alphabetical and question-blind: on "which players signed
            # with or transferred to new teams" the three `signedWith` edges
            # sat at positions 8/45/68 of 132, so a cap of 25 kept one and
            # discarded two, filling the packet with `marriedTo` pairs that
            # happened to have higher support and earlier subject names.
            _rel_pool = await retrieval_sql.fetch_relationships_among_entities(
                session, expanded_entity_ids, limit=max(_rel_cap * 8, 200),
                scope=str(_qa_cfg("relationship_scope", "either")),
            )
        rel_evidence = _rank_relationships(
            _rel_pool, resolved_query, question_terms=parsed.get("classes") or [],
        )[:_rel_cap]
    for rank, rel in enumerate(rel_evidence, start=1):
        # Rendered as a sentence rather than a raw triple: the synthesis
        # prompt reads `text` for every evidence kind, and "Chelsea defeated
        # Newcastle United" is what the model needs to be able to quote.
        # The claim first, then the quote clearly marked as SUPPORT for that
        # claim alone. Measured failure: the triple
        # `Windfield Holdings --subsidiaryOf--> Albemarle Corporation` carried
        # the honest quote "Windfield Holdings: Australian mining company,
        # subsidiary of Albemarle; registered office ... Perth", and the answer
        # reported Perth as ALBEMARLE's headquarters -- it is Charlotte, North
        # Carolina, on the 10-K cover. A correct edge with an honest quote
        # produced a confidently wrong, cited answer, because the quote carries
        # detail about one endpoint only.
        _stmt = f"{rel['subject']} {rel['predicate']} {rel['object']}."
        if rel.get("world_knowledge"):
            # Admitted so a containment question can be answered at all, but
            # never passed off as something a document said. The synthesis
            # prompt sees the label, so an answer can rely on the fact while
            # a reader can tell it apart from a corpus claim.
            _stmt += (" [This geographic fact is VERIFIED and you SHOULD use "
                      "it to answer. It was derived during ingestion rather "
                      "than quoted from a document, so it carries no passage "
                      "-- that is expected, not a reason to withhold it.]")
        _ev = _trim_quote_to_claim(
            rel.get("evidence") or "", rel["subject"], rel["object"])
        if _ev and not rel.get("world_knowledge"):
            _stmt += (f" [supporting quote for THAT relationship only; any "
                      f"other detail in it belongs to whichever one it names, "
                      f"not to both: \"{_ev}\"]")
        evidence.append({
            "kind": "relationship",
            # No primary key is exposed: these are not persisted as
            # retrieval_evidence rows (that table keys on chunk/artifact ids),
            # so node_id stays None and the IRI is synthesised for citation.
            "node_id": None,
            "iri": (
                "https://veerla-ramrao.ai/ontology/intelligence-artifact"
                f"#Relationship_{rank:04d}"
            ),
            "rank": rank + len(fused_chunks) + len(fused_artifacts),
            "score": float(rel.get("support") or 1),
            "text": _stmt,
            # Deliberately NOT tagged with its endpoints. `_format_evidence_block`
            # renders `entities` as "about: X, Y", and the attribution rule says
            # a property stated in an item belongs to that item's entities --
            # which, for a relationship, reads as permission to attribute
            # anything in the quote to BOTH ends. That is exactly how Perth
            # (Windfield's registered office) was reported as Albemarle's
            # headquarters. The endpoints are already named in the sentence.
        })
    if verbose and rel_evidence:
        # Report the POOL too: a packet full of the wrong triples and a packet
        # drawn from a pool that never contained the right ones look identical
        # from the outside, and they need opposite fixes (ranking vs seeding).
        print(
            f"[query] graph relationships added: {len(rel_evidence)} of "
            f"{len(_rel_pool)} edge(s) among the {len(expanded_entity_ids)} "
            f"entities BFS reached"
        )

    for rank, (aid, score) in enumerate(fused_artifacts, start=1):
        info = artifact_rows.get(aid)
        if info is None:
            continue
        evidence.append({
            "kind": "artifact",
            # `node_id` is the artifact's primary-key UUID; persisted as
            # retrieval_evidence.evidence_uuid so JOINs against
            # intelligence_artifacts.id work directly.
            "node_id": aid,
            "iri": info["iri"],
            "artifact_type": info["type"],
            "rank": rank + len(fused_chunks),
            "score": score,
            "text": info["text"],
            "confidence": info["confidence"],
        })

    # -------- step 11b: structured data (opt-in) --------
    # Tables are reached through the graph walk (entities + matched classes),
    # read ONLY through guarded, row-capped SQL. Off unless asked for, so
    # every other run is unchanged.
    _use_sd = (use_structured_data if use_structured_data is not None
               else _qa_flag("use_structured_data", False))
    _tq = table_selection_question(resolved_query, _table_question, _carry_sql_evidence)
    if _use_sd and _tq is None:
        parsed["structured_data"] = {"reused_from_round1": len(_carry_sql_evidence or [])}
    elif _use_sd and mode in ("simple_qa", "deep_research"):
        from backend.app.services.structured.retrieval_step import structured_evidence

        _sd_t0 = time.time()
        try:
            _sd_ev, _sd_plan = await structured_evidence(
                _tq, router=router,
                entity_ids=list(expanded_entity_ids),
                # how strongly the question reached each entity: 1.0 for a
                # seed or a named place, decaying with every hop of the walk
                entity_scores={**{nid: float(v.get("score") or 0.0)
                                  for (nid, ntype), v in bfs_nodes.items() if ntype == "entity"},
                               **{nid: 1.0 for nid in seed_entity_ids}},
                class_ids=[c["id"] for c in matched_classes if c.get("id")],
                qvec=qvec,
                max_tables=int(_qa_cfg("structured_max_tables", 3)),
                max_rows=int(_qa_cfg("structured_max_rows", 50)),
                timeout_ms=int(_qa_cfg("structured_timeout_ms", 5000)),
                max_calls=int(_qa_cfg("structured_max_calls", 4)),
                char_cap=int(_qa_cfg("structured_char_cap", 5000)),
                verbose=verbose,
                time_ids=list(expanded_time_ids) if seed_time_ids else [],
                listing_max_rows=int(_qa_cfg("structured_listing_max_rows", 2000)),
                listing_char_cap=int(_qa_cfg("structured_listing_char_cap", 60000)),
                doc_context=structured_doc_context(
                    evidence, items=int(_qa_cfg("structured_doc_context_items", 6)),
                    chars=int(_qa_cfg("structured_doc_context_chars", 4000))),
                preview=_qa_flag("structured_preview", True),
            )
        except Exception as exc:  # never lose the text answer to a table problem
            log.warning("structured-data step failed: %s", exc)
            _sd_ev, _sd_plan = [], {"error": str(exc)[:500]}
        for _ev in _sd_ev:
            _ev.setdefault("char_cap", int(_qa_cfg("structured_char_cap", 5000)))
        # Ahead of the text evidence: exact figures first.
        evidence[:0] = _sd_ev
        parsed["structured_data"] = _sd_plan
        parsed["structured_seconds"] = round(time.time() - _sd_t0, 2)
    if _carry_sql_evidence:
        _have = {ev.get("iri") for ev in evidence}
        evidence[:0] = [ev for ev in _carry_sql_evidence if ev.get("iri") not in _have]

    _walk_ids = {cid for cid, _ in ent_chunks}
    async with session_scope() as session:
        _walk_summary = await retrieval_sql.summary_chunk_ids(session, _walk_ids)
    _ev_chunks = [ev for ev in evidence if ev.get("kind") == "chunk"]
    _trace["evidence_chunks"] = len(_ev_chunks)
    _trace["walk_chunks_in_evidence"] = sum(
        1 for ev in _ev_chunks if ev.get("node_id") in _walk_ids)
    _trace["walk_summary_chunks"] = len(_walk_summary)
    _trace["walk_summary_chunks_in_evidence"] = sum(
        1 for ev in _ev_chunks if ev.get("node_id") in _walk_summary)

    # -------- step 12: answer generation --------
    answer_task_name = _ANSWER_TASK_BY_MODE[mode]
    answer_prompt_fn = PROMPTS[answer_task_name]
    # A listing (a table result over many items) gets an analysis-style answer
    # in simple_qa: 1-3 sentences can only name a few examples. Same task/model.
    _listing = any(ev.get("kind") == "sql_result" and ev.get("listing") for ev in evidence)
    if _listing and answer_task_name == "answer_simple_qa":
        answer_prompt_fn = PROMPTS["answer_listing_analysis"]
    _evidence_cap = int(
        get_settings().app_config.get("qa", {}).get("evidence_char_cap", 600)
    )
    # Hand the mined aliases to the synthesis too, not just to retrieval.
    # Finding the evidence and understanding it are separate problems: the
    # model was being told alternate names exist without being told WHICH,
    # so it had to re-derive "MOUNJARO is tirzepatide" from whatever
    # happened to be in the context window.
    # `time_terms` likewise: the parser extracts a date constraint and, until
    # now, only used it to seed graph nodes. The synthesis never saw it, so
    # "by 2025" was answered with a 2026 approval.
    sys_p, user_p = answer_prompt_fn(
        resolved_query,
        evidence,
        _evidence_cap,
        parsed.get("aliases") or {},
        parsed.get("time_terms") or [],
    )
    if not answer_question:
        answer = ""
    else:
        try:
            # A listing result is answered in full: give the answer room for it.
            out = await (router.chat(answer_task_name, system=sys_p, user=user_p,
                                     max_tokens=int(_qa_cfg("structured_listing_answer_max_tokens", 8192)))
                         if _listing else router.chat(answer_task_name, system=sys_p, user=user_p))
            answer = out.text.strip()
        except Exception as exc:
            answer = f"(answer generation failed: {exc})"

    # A listing answer's per-item table is appended exactly from the computed
    # statistics (the model writes the analysis; copying dozens of rows is
    # where it abbreviates or slips).
    # Not on a deep_research BRIDGE round (simple_qa at depth 1): its answer
    # becomes part of the final round's question and probes.
    if answer and _listing and not (_round_depth and mode == "simple_qa"):
        from backend.app.services.structured.listing_stats import stats_table

        for _ev in evidence:
            if _ev.get("listing") and _ev.get("change_stats"):
                _frag = str(_ev.get("iri") or "").rsplit("#", 1)[-1]
                answer += "\n\n" + stats_table(_ev["change_stats"], f"[viao:{_frag}]" if _frag else "",
                                                 plain=mode != "simple_qa")

    # Every cited id must resolve to something we actually retrieved.
    answer, invalid_citations = _validate_citations(answer, evidence)
    # Resolving is not supporting: a citation can point at a real artifact
    # that says something else. Reported, not stripped -- see the docstring.
    unsupported_citations = _unsupported_citations(answer, evidence)
    if unsupported_citations:
        log.warning(
            "%d citation(s) resolve but share no distinctive term with the "
            "sentence citing them: %s",
            len(unsupported_citations),
            ", ".join(c["citation"] for c in unsupported_citations[:6]),
        )
    if invalid_citations:
        log.warning(
            "stripped %d unresolvable citation(s) from the answer: %s",
            len(invalid_citations), ", ".join(invalid_citations[:8]),
        )

    cost = router.total_cost_usd - cost_before
    parsed["usage_by_task"] = task_usage(router)
    result = RetrievalResult(
        answer=answer,
        mode=mode,
        resolved_query=resolved_query,
        evidence=evidence,
        parsed=parsed,
        invalid_citations=invalid_citations,
        unsupported_citations=unsupported_citations,
        cost_usd=cost,
        wall_seconds=time.time() - t0,
    )
    if persist:
        try:
            await _persist_run(
                result, mode=mode, resolved_query=resolved_query,
                matched_classes=matched_classes, matched_entities=matched_entities,
                matched_times=matched_times, graph_hops=hops,
                conversation_turn_id=conversation_turn_id,
                rerank_note=_rerank_note,
            )
            result.saved = True
        except Exception as exc:  # the answer is paid for and complete
            result.save_problem = await not_saved(exc, "This answer and its sources were not saved")
        else:
            await saved_again()
    else:
        async with session_scope() as session:
            result.graph_version = await current_version(session)
    return result


_ANSWER_TASK_BY_MODE = {
    "simple_qa": "answer_simple_qa",
    "deep_research": "answer_deep_research",
    # artifact_only reuses the deep_research structured 7-section synthesis.
    "artifact_only": "answer_deep_research",
}


# --------------- helper steps ---------------


async def _question_parse(router: LLMRouter, q: str) -> dict[str, Any]:
    system, user = PROMPTS["question_parse"](q)
    try:
        out = await router.chat("question_parse", system=system, user=user)
        parsed = _extract_json(out.text) or {}
    except Exception:
        parsed = {}
    return {
        "entities": parsed.get("entities") or [],
        "classes": parsed.get("classes") or [],
        "time_terms": parsed.get("time_terms") or [],
        "intent": parsed.get("intent") or "factoid",
    }


async def _expand_aliases(
    entity_terms: list[str], *, acronyms_only: bool = False
) -> dict[str, list[str]]:
    """Corpus-mined synonyms for the parsed query terms.

    Keyed by the ORIGINAL surface term as it appeared in the question, so
    probe rewriting can substitute in place. Terms are normalized with
    the same normalizer used at ingest before lookup -- note the existing
    entity trigram match at `_ontology_match` only lowercases, so
    punctuation is handled inconsistently there; this path uses the real
    one.

    `acronyms_only` keeps just those aliases where the query term or its
    alias is an acronym. Used for parsed CLASS terms, which are common
    nouns: it recovers the acronym expansions the parser misfiled as
    classes (MRHD, ACE) without letting a class of "hormone" drag in
    "angiotensin II".

    Fails soft: any error (table missing because 0006 has not been
    applied yet, DB hiccup) yields {} and retrieval proceeds unchanged.
    """
    if not entity_terms:
        return {}
    max_aliases = int(_qa_cfg("max_aliases", 6))
    if max_aliases <= 0:
        return {}
    norm_to_original: dict[str, str] = {}
    for term in entity_terms[:10]:
        norm = normalize_term(term or "")
        if norm and norm not in norm_to_original:
            norm_to_original[norm] = term.strip()
    if not norm_to_original:
        return {}
    try:
        async with session_scope() as session:
            by_norm = await retrieval_sql.fetch_aliases(
                session, list(norm_to_original), per_term_limit=max_aliases
            )
    except Exception as exc:
        log.warning(
            "alias lookup failed (%s: %s); continuing without alias "
            "expansion. Has `mine-aliases` been run?",
            type(exc).__name__, exc,
        )
        return {}
    out: dict[str, list[str]] = {}
    for norm, surfaces in by_norm.items():
        if norm not in norm_to_original or not surfaces:
            continue
        original = norm_to_original[norm]
        term_is_acronym = is_acronym(original.strip())
        # The SQL allows up to 6 words so acronym expansions survive; tighten
        # back to 3 for everything else, where a long surface is boilerplate
        # rather than a name and would poison the probe it rides in.
        surfaces = [
            s for s in surfaces
            if term_is_acronym or is_acronym(s) or len(s.split()) <= 3
        ]
        if acronyms_only:
            # Class terms are common nouns. Keep the pair only if this is
            # genuinely an acronym relationship, or a class of "hormone"
            # would drag in "angiotensin II".
            surfaces = [
                s for s in surfaces if term_is_acronym or is_acronym(s)
            ]
        if not surfaces:
            continue
        out[original] = surfaces
    return out


_MIN_LITERAL_ALIAS_CHARS = 4


async def _expand_aliases_from_question(question: str) -> dict[str, list[str]]:
    """Mined aliases for terms that appear VERBATIM in the question.

    The parser is the weak link in alias expansion: it reduces multi-word
    technical phrases to a head noun, so "What is the maximum recommended
    human dose...?" parses to classes ['dose', 'animal studies'] and the
    `maximum recommended human dose <-> MRHD` pair -- which is sitting
    right there in the table -- is never looked up. Asking the same
    question by its acronym DID expand, so the two phrasings diverged for
    no reason other than how an LLM chose to chop the sentence.

    This scan does not consult the parser at all. It matches the alias
    vocabulary against the raw question on whole-word boundaries, longest
    first so "maximum recommended human dose" wins over any substring of
    itself.

    Fails soft, like every other alias path.
    """
    q_norm = normalize_term(question or "")
    if not q_norm:
        return {}
    max_aliases = int(_qa_cfg("max_aliases", 6))
    if max_aliases <= 0:
        return {}
    try:
        async with session_scope() as session:
            pairs = await retrieval_sql.fetch_all_alias_terms(session)
    except Exception as exc:
        log.warning(
            "literal alias scan failed (%s: %s); continuing without it",
            type(exc).__name__, exc,
        )
        return {}

    # `normalize_term` DELETES hyphens rather than replacing them with a
    # space, so "angiotensin-converting enzyme" normalizes to
    # "angiotensinconverting enzyme" and never matches the stored
    # "angiotensin converting enzyme". Changing the normalizer would shift
    # entity matching everywhere (and it is pinned to the ingest-time one
    # by test), so widen the haystack here instead: scan both forms.
    haystacks = {f" {q_norm} "}
    hyphen_split = normalize_term(re.sub(r"[-‐-―]", " ", question or ""))
    if hyphen_split and hyphen_split != q_norm:
        haystacks.add(f" {hyphen_split} ")

    hits: list[tuple[int, str, str]] = []   # (length, surface_found, alias)
    for term_a, term_b, surface_a, surface_b in pairs:
        for term, surface, alias in (
            (term_a, surface_a, surface_b),
            (term_b, surface_b, surface_a),
        ):
            # Short terms are too collision-prone for a substring scan;
            # acronyms are exempt because that is the whole point.
            if len(term.replace(" ", "")) < _MIN_LITERAL_ALIAS_CHARS and not is_acronym(
                surface.strip()
            ):
                continue
            if any(f" {term} " in h for h in haystacks):
                hits.append((len(term), surface, alias))

    out: dict[str, list[str]] = {}
    for _len, surface, alias in sorted(hits, key=lambda h: -h[0]):
        if len(out) >= max_aliases:
            break
        bucket = out.setdefault(surface, [])
        if alias not in bucket and len(bucket) < max_aliases:
            bucket.append(alias)
    return out


def _relation_text(rel: dict[str, Any]) -> str:
    """One embeddable line for a parsed relation, in the same shape
    `db_relationship_embed.build_edge_text` uses for a stored edge:
    `<subject> <relation> <object>`. The two must agree or the cosine
    comparison is between differently-shaped strings.

    An end the question leaves open ("who", "which company") contributes its
    category word when it has one and a neutral placeholder otherwise, so the
    relation phrase still dominates the vector.
    """
    def _end(e: Any, fallback: str) -> str:
        t = ((e or {}).get("text") or "").strip()
        return t or fallback
    return " ".join(x for x in (
        _end(rel.get("subject"), "someone"),
        (rel.get("relation") or "").strip(),
        _end(rel.get("object"), "something"),
    ) if x)


async def _question_relations(
    router: LLMRouter, question: str
) -> list[dict[str, Any]]:
    """Relations the question states or implies. Fails soft: any error or
    unparseable response yields [], and the caller walks the graph the way it
    always did."""
    try:
        sys_p, user_p = PROMPTS["question_relations"](question)
        out = await router.chat("question_relations", system=sys_p, user=user_p)
        data = _extract_json(out.text) or {}
    except Exception as exc:                                # pragma: no cover
        log.warning("question_relations failed: %s", exc)
        return []
    rels = data.get("relations")
    if not isinstance(rels, list):
        return []
    keep: list[dict[str, Any]] = []
    for r in rels[:6]:
        if not isinstance(r, dict) or not (r.get("relation") or "").strip():
            continue
        keep.append(r)
    return keep


async def _relationship_walk(
    seed_entity_ids: list[uuid.UUID],
    probes: list[list[float]],
    *,
    max_hops: int = 3,
    verbose: bool = False,
    terminal_ids: set[uuid.UUID] | None = None,
) -> tuple[dict[uuid.UUID, float], list[uuid.UUID], str]:
    """Walk outward from the seeds along edges that MEAN what was asked.

    `terminal_ids` (concept entities) are reached and scored but never put on
    the frontier, so no hop leaves through them.

    Returns `(entity_id -> score, matched edge ids, stage)`. The stage names
    where it got to, which is the thing worth watching in an eval:

      anchored     seeds existed and at least one of their edges matched
      unanchored   no seed edge matched (or there were no seeds), so the
                   corpus's best-matching edges were taken directly -- the
                   path for a question naming a relation but no entity the
                   graph knows
      none         nothing cleared the threshold; the caller falls back to
                   the broad walk

    Each hop re-scores against ALL parsed relations and keeps the best, so a
    chain whose rungs differ ("who founded the company that acquired X")
    matches `acquired` on one hop and `founded` on the next without either
    hop knowing which rung it is on.
    """
    threshold = float(_qa_cfg("relationship_similarity", 0.55))
    per_hop = int(_qa_cfg("relationship_hop_limit", 50))
    decay = float(_qa_cfg("relationship_hop_decay", 0.7))
    reached: dict[uuid.UUID, float] = {sid: 1.0 for sid in seed_entity_ids}
    edge_ids: list[uuid.UUID] = []
    terminal = terminal_ids or set()
    frontier = [sid for sid in seed_entity_ids if sid not in terminal]

    async with session_scope() as session:
        for hop in range(max_hops):
            if not frontier:
                break
            hits = await retrieval_sql.relationship_hop(
                session, frontier, probes,
                threshold=threshold, limit=per_hop, exclude_edge_ids=edge_ids,
            )
            if not hits:
                break
            nxt: list[uuid.UUID] = []
            for h in hits:
                edge_ids.append(h["id"])
                for end in (h["source_node_id"], h["target_node_id"]):
                    score = h["sim"] * (decay ** (hop + 1))
                    if end not in reached and end not in terminal:
                        nxt.append(end)
                    if score > reached.get(end, 0.0):
                        reached[end] = score
            if verbose:
                print(f"[query] relationship hop {hop + 1}: {len(hits)} edge(s), "
                      f"{len(nxt)} new entity(ies)")
            frontier = nxt

        if edge_ids:
            return reached, edge_ids, "anchored"

        # Nothing anchored matched. Take the corpus's best edges for the
        # relation outright: measured on 182 MultiHop-RAG questions, the
        # unanchored search covered 58% of questions at 0.55 where the
        # anchored hop fired on 10%.
        hits = await retrieval_sql.relationship_vector_search(
            session, probes, threshold=threshold, limit=per_hop,
        )
    if not hits:
        return {}, [], "none"
    for h in hits:
        edge_ids.append(h["id"])
        for end in (h["source_node_id"], h["target_node_id"]):
            if h["sim"] > reached.get(end, 0.0):
                reached[end] = h["sim"]
    if verbose:
        print(f"[query] unanchored relationship search: {len(hits)} edge(s)")
    return reached, edge_ids, "unanchored"


async def _cascade_entity_seeds(
    parsed: dict[str, Any],
    qvec: list[float],
    aliases: dict[str, list[str]],
    embedder: Embedder,
    *,
    rel_probes: list[list[float]] | None = None,
    relations: list[dict[str, Any]] | None = None,
    verbose: bool = False,
    concept_ids: set[uuid.UUID] | None = None,
    name_seeds: bool | None = None,
) -> tuple[list[uuid.UUID], str]:
    """Entity seeds for the graph walk, from the first tier that finds any:

      1 named     entities the question names (publications excluded), by
                  name or stored alias -- plus, when `concept_ids` is given,
                  the CONCEPT entities for the question's class terms
                  (tier "named+concepts"; retrieval_sql.concept_seed_entities)
      2 classes   the closest specific classes to the question's class terms
                  -> the top chunks mentioning their members -> those chunks'
                  entities (retrieval_sql.class_seed_entities)
      3 artifacts the closest intelligence artifacts -> the entities they are
                  about (retrieval_sql.artifact_seed_entities)

    Measured on 182 MultiHop-RAG questions with entity-relationship-only
    traversal: named entities alone reached 51% of inference questions'
    evidence (the only proper nouns are often publications); tiers 1->2
    reached 96%, and 98% across all question types.
    """
    async with session_scope() as session:
        sources = [normalize_term(x) for x in await retrieval_sql.document_sources(session)]

    def _is_publication(term: str) -> bool:
        n = normalize_term(term)
        if not n:
            return False
        return any(n == src or (len(n) >= 3 and (n in src or src in n))
                   for src in sources if src)

    names = [t for t in (parsed.get("entities") or [])[:10] if t and t.strip()]
    pubs = [t for t in names if _is_publication(t)]
    terms: list[str] = []
    for t in names:
        if t in pubs:
            continue
        terms.append(t)
        terms.extend(a for a in (aliases or {}).get(t, []) if not _is_publication(a))
    seeds: list[uuid.UUID] = []
    async with session_scope() as session:
        for term in dict.fromkeys(terms):
            for eid in await retrieval_sql.match_entities_by_name_or_alias(session, term):
                if eid not in seeds:
                    seeds.append(eid)
    if verbose and pubs:
        print(f"[query] publications kept out of seeding: {pubs}")
    class_terms = [t for t in (parsed.get("classes") or [])[:8] if t and len(t.strip()) >= 3]
    # Concept NAMES also come from the relation parse: "Can amlodipine cause
    # hypotension?" parsed hypotension only as the object of `cause`, not as a
    # class term. Only `class` ends: an `entity` end is already a named seed
    # and an `unknown` end is the category asked for ("drug"), not a concept.
    name_terms = list(class_terms)
    if name_seeds is None:
        name_seeds = _concept_flag("concept_name_seeds")
    if name_seeds:
        taken = {normalize_term(t) for t in terms + class_terms}
        for rel in relations or []:
            for end in (rel.get("subject"), rel.get("object")):
                if not isinstance(end, dict) or end.get("kind") != "class":
                    continue
                text = (end.get("text") or "").strip()
                if len(text) >= 3 and normalize_term(text) not in taken:
                    name_terms.append(text)
                    taken.add(normalize_term(text))
    if seeds:
        if not (concept_ids and name_terms):
            return seeds, "named"
        vecs = await embedder.embed(name_terms)
        term_vecs = vecs[: len(class_terms)]
        by_name: list[uuid.UUID] = []
        async with session_scope() as session:
            if name_seeds:
                by_name = await retrieval_sql.concept_entities_by_name(
                    session, name_terms, vecs, concept_ids,
                    max_l2=float(_qa_cfg("concept_name_max_l2", 1.0)),
                    per_term=int(_qa_cfg("concept_name_per_term", 5)),
                )
            by_class = (await retrieval_sql.concept_seed_entities(
                session, class_terms, term_vecs, qvec, concept_ids,
                classes_per_term=int(_qa_cfg("class_seed_classes_per_term", 5)),
                limit=int(_qa_cfg("concept_seed_limit", 25)),
            ) if class_terms else [])
        # Named matches first: they are the precise ones; the class route fills
        # the rest of the cap.
        concepts = list(dict.fromkeys(by_name + by_class))[: int(_qa_cfg("concept_seed_limit", 25))]
        added = [c for c in concepts if c not in seeds]
        if verbose:
            async with session_scope() as session:
                _names = await retrieval_sql.describe_for_log(session, entity_ids=added)
            print(f"[query] concept seeding: {len(added)} concept entity(ies) "
                  f"for {name_terms} ({len([c for c in by_name if c in added])} by name): "
                  f"{[_names.get(c, str(c)) for c in added]}")
        return seeds + added, ("named+concepts" if added else "named")

    # The class that constrains the ANSWER is not usually in parsed["classes"]:
    # "who was accused of fraud" parses to classes=["fraud"], which is what the
    # relation points AT, not what is being asked for. The relation parse marks
    # the open end `unknown` and names its category ("person"), and that is the
    # type constraint the vague-entity tier needs.
    answer_terms = [
        t for t in (
            ((end or {}).get("text") or "").strip()
            for rel in (relations or [])
            for end in (rel.get("subject"), rel.get("object"))
            if (end or {}).get("kind") == "unknown"
        ) if t and len(t) >= 3
    ]
    seed_class_terms = list(dict.fromkeys(answer_terms + class_terms))[:8]
    if seed_class_terms and rel_probes:
        # Vague-entity tier. "Who was accused of fraud" names nobody, so the
        # named tier finds nothing and the chunk-mediated class tier below
        # cannot help either: it skips any class with more than
        # `class_seed_max_members` entities, which is exactly the Person /
        # Organization classes such a question is about. Here the class
        # supplies the type constraint and the parsed relation supplies the
        # rest, scored against the stored evidence quote -- where the
        # question's own wording actually appears. No member cap: the
        # relation is the narrowing.
        term_vecs = await embedder.embed(seed_class_terms)
        async with session_scope() as session:
            counts = await retrieval_sql.resolve_class_closure(
                session, seed_class_terms, term_vecs,
                classes_per_term=int(_qa_cfg("class_seed_classes_per_term", 5)),
            )
            ranked = await retrieval_sql.entities_of_class_by_relation(
                session, list(counts), rel_probes,
                # A LOWER floor than the hop deliberately. The hop is
                # precision-critical -- a wrong edge at hop 1 propagates
                # through hops 2 and 3 -- so it uses the measured 0.55. Here
                # the class has already constrained the type and the relation
                # only ORDERS those members, so a weak match costs ranking,
                # not correctness. At 0.55 this tier never fires at all: the
                # best edge for "who was accused of fraud" scores 0.536.
                threshold=float(_qa_cfg("relation_class_seed_similarity", 0.40)),
                limit=int(_qa_cfg("relation_class_seed_limit", 25)),
            )
        if ranked:
            if verbose:
                print(f"[query] relation-filtered class seeding: "
                      f"{len(ranked)} entity seed(s) over {len(counts)} "
                      f"class(es), best sim {ranked[0][1]:.2f}")
            return [eid for eid, _ in ranked], "classes+relation"

    if class_terms:
        term_vecs = await embedder.embed(class_terms)
        async with session_scope() as session:
            seeds, n_classes = await retrieval_sql.class_seed_entities(
                session, class_terms, term_vecs, qvec,
                classes_per_term=int(_qa_cfg("class_seed_classes_per_term", 5)),
                max_members=int(_qa_cfg("class_seed_max_members", 50)),
                top_chunks=int(_qa_cfg("class_seed_top_chunks", 3)),
            )
        if verbose:
            print(f"[query] class seeding: {n_classes} class(es) within the size cap")
        if seeds:
            return seeds, "classes"

    async with session_scope() as session:
        seeds = await retrieval_sql.artifact_seed_entities(
            session, qvec,
            top_artifacts=int(_qa_cfg("artifact_seed_top_artifacts", 5)),
            top_chunks=int(_qa_cfg("class_seed_top_chunks", 3)),
        )
    return seeds, "artifacts" if seeds else "none"


async def _ontology_match(
    parsed: dict[str, Any],
    qvec: list[float],
    *,
    aliases: dict[str, list[str]] | None = None,
) -> tuple[
    list[tuple[uuid.UUID, str]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Vector + trgm match the parsed terms against ontology + entity
    rows. Returns (seeds, matched_classes, matched_entities,
    matched_times)."""
    seeds: list[tuple[uuid.UUID, str]] = []
    matched_classes: list[dict[str, Any]] = []
    matched_entities: list[dict[str, Any]] = []
    matched_times: list[dict[str, Any]] = []

    async with session_scope() as session:
        # Vector-match classes against the resolved-query embedding.
        r = await session.execute(
            sql_text("""
            SELECT id, iri, label, (embedding <-> CAST(:probe AS vector)) AS dist
              FROM graphrag.ontology_classes
             WHERE embedding IS NOT NULL
             ORDER BY dist LIMIT 30
            """),
            {"probe": _vec_str(qvec)},
        )
        for cid, iri, label, dist in r.all():
            matched_classes.append(
                {"id": cid, "iri": iri, "label": label or "", "dist": float(dist)}
            )
            seeds.append((cid, "ontology_class"))

        # LEXICAL match on the parser's own class terms.
        #
        # The vector pass above compares the WHOLE QUESTION against class
        # labels and keeps 30 of 3,003 -- and `parsed["classes"]` was never
        # consumed at all, though the parser has been producing it all along.
        # Measured consequence: "which players signed with or transferred to
        # new teams" selected BaseballSigning, BaseballTrade and BaseballAgent
        # but NOT BaseballPlayer or BaseballTeam, the classes the relevant
        # entities are actually typed as, so BFS never entered that part of
        # the graph.
        #
        # Entity matching has done trigram-on-term since the start; classes
        # simply never got the same treatment. Plurals are stripped because
        # questions say "players" while a taxonomy says "Player".
        _seen_class_ids = {c["id"] for c in matched_classes}
        for term in (parsed.get("classes") or [])[:8]:
            term = (term or "").strip()
            if len(term) < 3:
                continue
            variants = {term}
            if term.lower().endswith("ies"):
                variants.add(term[:-3] + "y")
            if term.lower().endswith("s"):
                variants.add(term[:-1])
            for variant in variants:
                # HEAD-NOUN matching does the work here. Ontology class names
                # are `<Qualifier><HeadNoun>` compounds and the head noun IS
                # the category: BaseballPlayer, NFLPlayer, AFLWPlayer all end
                # in "Player". Trigram alone scores BaseballPlayer vs "player"
                # around 0.45 -- below any threshold safe enough to use -- and
                # descent cannot help because this ontology puts `Player`
                # under Organization while `BaseballPlayer` sits under Person,
                # so the two are in different branches entirely.
                r = await session.execute(
                    sql_text("""
                    SELECT id, iri, label,
                           similarity(lower(label), lower(:t)) AS sim
                      FROM graphrag.ontology_classes
                     WHERE label IS NOT NULL
                       AND (lower(label) = lower(:t)
                            OR lower(label) LIKE '%' || lower(:t)
                            OR similarity(lower(label), lower(:t)) >= 0.55)
                     ORDER BY (lower(label) = lower(:t)) DESC,
                              length(label), sim DESC
                     LIMIT :per_term
                    """),
                    {"t": variant,
                     "per_term": int(_qa_cfg("class_lexical_per_term", 25))},
                )
                for cid, iri, label, sim in r.all():
                    if cid in _seen_class_ids:
                        continue
                    _seen_class_ids.add(cid)
                    matched_classes.append({
                        "id": cid, "iri": iri, "label": label or "",
                        "dist": 1.0 - float(sim), "via": "lexical",
                    })
                    seeds.append((cid, "ontology_class"))

        # DESCEND the taxonomy from every matched class.
        #
        # A question naming a general category ("players") should reach the
        # specific classes its instances actually carry. `Player` WAS matched
        # above; `BaseballPlayer` was not, and entities are typed with the
        # latter -- so without this the match is inert. Ancestors were already
        # implicitly available through BFS; descendants were not, because
        # `rdfs:subClassOf` points upward and BFS starts from the general
        # class, not the specific one.
        if _seen_class_ids:
            r = await session.execute(
                sql_text("""
                WITH RECURSIVE down(id, depth) AS (
                    SELECT oc.id, 0 FROM graphrag.ontology_classes oc
                     WHERE oc.id = ANY(CAST(:ids AS uuid[]))
                  UNION
                    SELECT gr.source_node_id, down.depth + CASE WHEN gr.predicate_label = 'owl:equivalentClass' THEN 0 ELSE 1 END
                      FROM down
                      JOIN graphrag.graph_relationships gr
                        ON gr.target_node_id = down.id
                       AND gr.source_node_type = 'ontology_class'
                       AND gr.target_node_type = 'ontology_class'
                       -- owl:equivalentClass is a free hop: every member of a
                       -- source-class equivalence group (edges both ways) is
                       -- reached, whichever copy the question matched.
                       AND (gr.predicate_label = 'rdfs:subClassOf' OR gr.predicate_label = 'owl:equivalentClass')
                     WHERE down.depth < :max_depth
                )
                SELECT DISTINCT oc.id, oc.iri, oc.label
                  FROM down JOIN graphrag.ontology_classes oc ON oc.id = down.id
                 LIMIT :cap
                """),
                {
                    "ids": [str(c) for c in _seen_class_ids],
                    "max_depth": int(_qa_cfg("class_descend_depth", 3)),
                    "cap": int(_qa_cfg("class_descend_cap", 400)),
                },
            )
            for cid, iri, label in r.all():
                if cid in _seen_class_ids:
                    continue
                _seen_class_ids.add(cid)
                matched_classes.append({
                    "id": cid, "iri": iri, "label": label or "",
                    "dist": 1.0, "via": "descend",
                })
                seeds.append((cid, "ontology_class"))

        # Vector + trgm entity match per parsed entity term. Mined aliases
        # are matched alongside the question's own wording, so a graph
        # entity minted as "MOUNJARO" is seeded by a question that only
        # ever says "tirzepatide". Costs no rerank pass -- this widens the
        # candidate pool, it does not add probes.
        _terms: list[str] = list(parsed.get("entities", [])[:10])
        for _alias_list in (aliases or {}).values():
            _terms.extend(_alias_list)
        for term in _terms:
            if not term.strip():
                continue
            r = await session.execute(
                sql_text("""
                SELECT id, name,
                       similarity(normalized_name, lower(:t)) AS sim
                  FROM graphrag.entities
                 WHERE similarity(normalized_name, lower(:t)) >= 0.4
                 ORDER BY sim DESC LIMIT 10
                """),
                {"t": term},
            )
            for eid, name, sim in r.all():
                matched_entities.append(
                    {"id": eid, "name": name, "sim": float(sim)}
                )
                seeds.append((eid, "entity"))

        # If no entity term parsed out, still try a global vector pass.
        if not matched_entities:
            r = await session.execute(
                sql_text("""
                SELECT id, name, (embedding <-> CAST(:probe AS vector)) AS dist
                  FROM graphrag.entities
                 WHERE embedding IS NOT NULL
                 ORDER BY dist LIMIT 15
                """),
                {"probe": _vec_str(qvec)},
            )
            for eid, name, dist in r.all():
                matched_entities.append(
                    {"id": eid, "name": name, "sim": 1.0 - float(dist) / 2}
                )
                seeds.append((eid, "entity"))

        # Time term matching. The question's time terms are parsed with the
        # SAME function ingestion used on the chunk text, so every granularity
        # enrichment minted is reachable: "Q3 2023" -> Q3_2023, "October 15,
        # 2023" -> DAY_2023_10_15, "between 2023 and 2024" -> both years. The
        # 4-digit-year regex this replaces matched only YEAR_ rows, so every
        # finer expression silently degraded to its year and a question that
        # named no year at all matched nothing.
        _idents: set[str] = set()
        for term in parsed.get("time_terms", [])[:8]:
            _idents |= extract_time_identifiers(term)
        if _idents:
            for tid, label in await retrieval_sql.time_instances_by_identifier(
                session, sorted(_idents)
            ):
                matched_times.append({"id": tid, "display_label": label})
                seeds.append((tid, "time_instance"))

    return seeds, matched_classes, matched_entities, matched_times


async def _concept_expansion(
    router: LLMRouter, q: str, matched_classes: list[dict[str, Any]]
) -> list[uuid.UUID]:
    """LLM picks 0-15 additional class IRIs from the matched list."""
    if not matched_classes:
        return []
    listing = [(c["iri"], c["label"]) for c in matched_classes[:20]]
    sys_p, user_p = PROMPTS["concept_expansion"](q, listing)
    try:
        out = await router.chat("concept_expansion", system=sys_p, user=user_p)
        parsed = _extract_json(out.text) or {}
    except Exception:
        return []
    related = parsed.get("related_classes") or []
    if not related:
        return []
    # Resolve IRIs back to IDs in our matched set (we don't trust
    # the LLM to invent IRIs).
    iri_to_id = {c["iri"]: c["id"] for c in matched_classes}
    return [iri_to_id[iri] for iri in related if iri in iri_to_id]


async def _query_decompose(router: LLMRouter, q: str) -> list[str]:
    sys_p, user_p = PROMPTS["query_decompose"](q)
    try:
        out = await router.chat("query_decompose", system=sys_p, user=user_p)
        parsed = _extract_json(out.text) or {}
    except Exception:
        return []
    sqs = parsed.get("sub_questions") or []
    return [s for s in sqs if isinstance(s, str) and s.strip()]


_REL_STOPWORDS = frozenset({
    "which", "what", "who", "whom", "whose", "when", "where", "how", "why",
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for",
    "with", "by", "from", "is", "are", "was", "were", "be", "been", "do",
    "does", "did", "have", "has", "had", "that", "this", "these", "those",
    "also", "their", "there", "they", "it", "its", "any", "all", "new",
    "other", "more", "most", "some", "each", "both", "about", "into",
})


def _trim_quote_to_claim(quote: str, subject: str, object_: str) -> str:
    """Cut a supporting quote down to the span that actually asserts the claim.

    A prompt rule was tried first and did NOT hold: told that the quote proves
    only the stated relationship, the model still reported Perth -- the
    registered office of Windfield Holdings -- as the headquarters of
    Albemarle Corporation, because both names and one address sat in the same
    sentence. An instruction competes poorly with a fact in plain text beside
    the entity name, so the fix is to stop shipping the fact.

    Keeps from the first endpoint mention to the end of the clause containing
    the last one, dropping trailing clauses that belong to only one side
    ("...; registered office at Level 15, ... Perth"). Nothing is lost from
    the SYSTEM: every relationship quote is a verbatim substring of a chunk by
    construction (extraction rejects one that is not), so the full sentence
    remains available through chunk evidence and in extra_metadata for audit.

    Falls back to the untrimmed quote whenever the span cannot be located --
    a shorter-but-wrong quote would be worse than the original problem.
    """
    q = " ".join((quote or "").split())
    if not q:
        return ""

    # Corporate boilerplate is shared by half the names in a filing and must
    # never be what locates an endpoint.
    _NOISE = {"co", "ltd", "inc", "corp", "corporation", "company", "limited",
              "plc", "llc", "pty", "gmbh", "holdings", "group", "the", "and"}

    def _key_tokens(name: str, other: str) -> list[str]:
        """Tokens that identify `name` and do NOT also occur in `other`.

        Without the exclusion, "Samsung Electronics Co., Ltd." and "Samsung
        SDI Co., Ltd." both resolve to the first "Samsung" in the quote, the
        span collapses to nothing, and the claim is destroyed.
        """
        other_t = {t.lower() for t in re.split(r"[^\w]+", other or "")}
        toks = [t for t in re.split(r"[^\w]+", name or "")
                if len(t) > 1 and t.lower() not in _NOISE]
        distinctive = [t for t in toks if t.lower() not in other_t]
        return sorted(distinctive or toks, key=len, reverse=True)

    def _find(name: str, other: str) -> int:
        for t in _key_tokens(name, other):
            i = q.lower().find(t.lower())
            if i >= 0:
                return i
        return -1

    i_s, i_o = _find(subject, object_), _find(object_, subject)
    if i_s < 0 or i_o < 0:
        return q                      # cannot locate both -- keep as-is
    start, last = min(i_s, i_o), max(i_s, i_o)
    # Extend past the later endpoint to the next CLAUSE boundary. Only ';' and
    # ':' are used: a full stop is unreliable here because "Co.", "Ltd." and
    # "Inc." end in one, and splitting on those truncated a claim mid-sentence.
    tail = q[last:]
    m = re.search(r"[;:]", tail)
    end = last + (m.start() if m else len(tail))
    while start > 0 and q[start - 1].isalnum():
        start -= 1
    # The distinctive token may sit mid-name ("Electronics" inside "Samsung
    # Electronics Co., Ltd."), which would open the quote on a fragment. Walk
    # back over immediately preceding words that belong to either endpoint's
    # name so the quote starts on a whole name.
    _name_words = {
        t.lower()
        for n in (subject, object_)
        for t in re.split(r"[^\w]+", n or "") if t
    }
    for _ in range(4):
        head = q[:start].rstrip()
        m_prev = re.search(r"([\w&]+)\W*$", head)
        if not m_prev or m_prev.group(1).lower() not in _name_words:
            break
        start = m_prev.start(1)
    trimmed = q[start:end].strip(" ,;:")
    # A trim that lost either endpoint is worse than no trim at all.
    low = trimmed.lower()
    keeps_both = (
        any(t.lower() in low for t in _key_tokens(subject, object_))
        and any(t.lower() in low for t in _key_tokens(object_, subject))
    )
    if len(trimmed) < 12 or not keeps_both:
        return q
    return trimmed


def _rank_relationships(
    rels: list[dict[str, Any]],
    question: str,
    *,
    question_terms: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Order triples by how much they look like an answer to THIS question.

    Free -- no embedding call, no LLM. The signal that matters is lexical
    overlap with the predicate and the endpoint names, because a predicate
    label is a verb phrase drawn from the same vocabulary the question uses:
    "which players SIGNED WITH new teams" against `signedWith`.

    Ties break on support count, so a relationship several passages assert
    still outranks a one-off at equal relevance. Everything is kept and
    merely reordered -- the caller applies the cap -- so a question with no
    lexical hook degrades to the old support-first ordering rather than to an
    empty list.
    """
    if not rels:
        return []

    def _toks(s: str) -> set[str]:
        # Predicate labels arrive in both shapes -- `signedWith` from the
        # minted IRI fragment and "signed with" from the ontology label -- so
        # camelCase must be split or the question word "signed" never meets
        # the predicate it names.
        s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s or "")
        return {
            t for t in re.split(r"[^a-z0-9]+", s.lower())
            if len(t) > 2 and t not in _REL_STOPWORDS
        }

    def _stem(t: str) -> str:
        """Crude suffix stripping, applied in a FIXED order so both sides of
        the comparison land on the same string. Order matters: handling only
        one suffix each made "acquired" -> "acquir" but "acquires" ->
        "acquire", which then failed to match."""
        if t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        if t.endswith("ing"):
            t = t[:-3]
        elif t.endswith("ed"):
            t = t[:-2]
        if len(t) > 3 and t.endswith("e"):
            t = t[:-1]
        return t

    q = _toks(question) | {t for term in (question_terms or [])
                           for t in _toks(term)}
    # Stems, so "signed"/"signings" reach `signedWith` and "acquired" reaches
    # `acquires`. Cheap, dependency-free, and enough for verb-phrase labels.
    q_stem = {_stem(t) for t in q}

    def _score(rel: dict[str, Any]) -> tuple[float, int, int]:
        # A bracket link (`A (B)` in the text) states no relationship, so its
        # phrase is not matched against what the question asks for.
        bracket = rel.get("found_by") == bracket_links.FOUND_BY
        pred_s = set() if bracket else {
            _stem(t) for t in _toks(rel.get("predicate") or "")}
        ends_t = _toks(rel.get("subject") or "") | _toks(rel.get("object") or "")
        # The predicate is what the question is ASKING FOR, so it counts far
        # more than an incidental name collision in the endpoints.
        s = 3.0 * len(pred_s & q_stem) + 1.0 * len(ends_t & q)
        # At equal relevance an ontology predicate outranks the relatedTo
        # fallback: it was chosen from a typed menu and says more. A bracket
        # link says least and comes last.
        specific = 0 if bracket else 1 + int(
            rel.get("predicate_iri") != GRAPHRAG_RELATED_TO)
        return (s, specific, int(rel.get("support") or 1))

    return sorted(rels, key=_score, reverse=True)


def _trim_by_distance(
    ranked: list[tuple[uuid.UUID, float]],
    *,
    label: str | None = None,
    verbose: bool = False,
    cohort_best: float | None = None,
) -> list[uuid.UUID]:
    """Drop a probe's weak tail before RRF sees it.

    RRF fuses rank ORDER and discards distance, so a probe that matched
    nothing still casts full-strength rank-1..N votes -- indistinguishable
    from a probe that found exactly the right passage. In the reported
    failure the tirzepatide probe had no real match, yet its best-of-
    nothing results were fused as confidently as the dulaglutide probes'
    genuine hits, and dulaglutide passages swept the answer context.

    Two guards, both from `qa.*` and both no-ops when unset:

      probe_dist_floor -- if even the BEST hit is farther than this, the
                          probe found nothing; contribute no votes at all.
      probe_dist_band  -- keep only results within this distance of the
                          probe's own best hit.

    Distances are L2 over normalized OpenAI embeddings, so they are
    comparable across probes.
    """
    if not ranked:
        return []
    floor = _qa_cfg("probe_dist_floor", None)
    band = _qa_cfg("probe_dist_band", None)
    rel_band = _qa_cfg("probe_rel_band", None)
    if floor is None and band is None and rel_band is None:
        return [cid for cid, _ in ranked]

    best = min(dist for _, dist in ranked)

    # RELATIVE test, preferred when configured and a cohort best is known.
    # This is the comparison the absolute floor was reaching for: a probe that
    # genuinely found nothing sits far behind its siblings, while a probe
    # answering an abstractly-phrased question sits right next to them. On the
    # measured failure the five probes spanned 1.0222-1.0973, so a +0.10 band
    # keeps all five, whereas the original tirzepatide case -- one probe with
    # no match among probes with real hits -- still lands outside it and
    # abstains, which is the behaviour worth keeping.
    if rel_band is not None and cohort_best is not None:
        cutoff = float(cohort_best) + float(rel_band)
        if best > cutoff:
            if verbose:
                print(
                    f"[query] probe dropped (best {best:.4f} > cohort best "
                    f"{cohort_best:.4f} + {float(rel_band):.2f}): {label!r}"
                )
            return []
        # `probe_dist_floor` degrades to a loose sanity ceiling: it still
        # catches the case where EVERY probe is hopeless, without slicing
        # through a tight cluster of equally-good ones.
        ceiling = _qa_cfg("probe_dist_ceiling", None)
        if ceiling is not None and best > float(ceiling):
            if verbose:
                print(
                    f"[query] probe dropped (best {best:.4f} > ceiling "
                    f"{float(ceiling):.2f}): {label!r}"
                )
            return []
    elif floor is not None and best > float(floor):
        if verbose:
            print(
                f"[query] probe dropped (best dist {best:.4f} > floor "
                f"{float(floor):.2f}): {label!r}"
            )
        return []
    if band is None:
        return [cid for cid, _ in ranked]
    cutoff = best + float(band)
    kept = [cid for cid, dist in ranked if dist <= cutoff]
    if verbose and len(kept) < len(ranked):
        print(
            f"[query] probe trimmed {len(ranked)} -> {len(kept)} "
            f"(best {best:.4f}, cutoff {cutoff:.4f}): {label!r}"
        )
    return kept


def _apply_aliases_to_probes(
    probes: list[str],
    aliases: dict[str, list[str]],
    *,
    verbose: bool = False,
) -> list[str]:
    """Inject corpus-mined aliases into the probe list.

    Mode comes from `qa.alias_probe_mode`:

      blended  -- rewrite in place: "Dosing schedule of tirzepatide"
                  becomes "Dosing schedule of tirzepatide (Mounjaro)".
                  Costs NO extra rerank pass.
      separate -- add a dedicated probe per alias:
                  "Dosing schedule of Mounjaro". Strictly better recall
                  (the measured evidence is that a dedicated brand-name
                  probe moved the target chunk from rank #886 to #1),
                  at one sequential id-filtered rerank each.
      off      -- aliases used for graph seeding only.

    Default is `blended`. If it proves too weak on a given corpus, flip
    the knob rather than editing code.

    No aliases (or an unrecognized mode) returns the input list
    unchanged, so behavior is identical to before this feature existed.
    """
    if not aliases or not probes:
        return probes
    mode = str(_qa_cfg("alias_probe_mode", "blended")).strip().lower()
    if mode not in ("blended", "separate"):
        return probes

    max_alias_probes = int(_qa_cfg("max_alias_probes", 4))
    out: list[str] = []
    added = 0
    seen = {p.strip().lower() for p in probes}

    for probe in probes:
        rewritten = probe
        lowered = probe.lower()
        for term, surfaces in aliases.items():
            if not term or term.lower() not in lowered:
                continue
            # Don't repeat an alias the probe already names.
            fresh = [s for s in surfaces if s.lower() not in lowered]
            if not fresh:
                continue
            if mode == "blended":
                # Substitute via a callable so the matched text is kept
                # verbatim -- a case-insensitive match on "TIRZEPATIDE"
                # must not rewrite it to the lowercased parse output.
                #
                # 3, not 2: semaglutide legitimately has three brands
                # (Ozempic, Wegovy, Rybelsus) and a 2-cap left Rybelsus out
                # of every probe, so "which drugs contain semaglutide?"
                # answered with two of the three.
                _n_blend = int(_qa_cfg("alias_blend_count", 3))
                _suffix = f" ({', '.join(fresh[:_n_blend])})"
                rewritten = re.sub(
                    re.escape(term),
                    lambda m, s=_suffix: m.group(0) + s,
                    rewritten,
                    count=1,
                    flags=re.IGNORECASE,
                )
                lowered = rewritten.lower()
        out.append(rewritten)

    if mode == "separate":
        for probe in probes:
            lowered = probe.lower()
            for term, surfaces in aliases.items():
                if not term or term.lower() not in lowered:
                    continue
                for surface in surfaces:
                    if added >= max_alias_probes:
                        break
                    if surface.lower() in lowered:
                        continue
                    variant = re.sub(
                        re.escape(term), surface, probe, count=1, flags=re.IGNORECASE
                    )
                    key = variant.strip().lower()
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(variant)
                    added += 1

    if verbose and out != probes:
        # blended rewrites in place (0 added) while separate appends, so
        # report both numbers rather than just the length delta.
        rewritten = sum(
            1 for a, b in zip(probes, out[: len(probes)]) if a != b
        )
        print(
            f"[query] alias probe mode={mode}: "
            f"{rewritten} probe(s) rewritten, {len(out) - len(probes)} added"
        )
    return out


def _use_entity_probes(intent: str, n_entities: int, max_entity_probes: int) -> bool:
    """Trigger for per-entity probe fan-out: a comparison/enumeration query over
    several entities. Otherwise the generic decompose path is used."""
    return (
        max_entity_probes > 0
        and (intent or "").lower() in ("comparison", "enumeration")
        and n_entities >= 3
    )


async def _entity_probes(
    router: LLMRouter, q: str, entity_names: list[str]
) -> list[str]:
    """One focused probe per entity (comparison/enumeration fan-out), so vector
    rerank surfaces each entity's evidence evenly. Returns [] on failure ->
    caller falls back to the generic decompose probes."""
    if not entity_names:
        return []
    sys_p, user_p = PROMPTS["entity_probes"](q, entity_names)
    try:
        out = await router.chat("entity_probes", system=sys_p, user=user_p)
        parsed = _extract_json(out.text) or {}
    except Exception:
        return []
    probes = parsed.get("probes") or []
    return [p for p in probes if isinstance(p, str) and p.strip()]


def table_selection_question(resolved_query: str, table_question: str | None,
                             carried_sql: list[dict[str, Any]] | None) -> str | None:
    """The question the structured-data step selects tables for, or None to
    reuse what an earlier round already returned. Tables answer the USER's
    question: deep_research's bridge/final rewrites steer document retrieval
    and can narrow it ("the major commodities"). A final round that carries
    round 1's results for that same question would only select them again."""
    if table_question and carried_sql:
        return None
    return table_question or resolved_query


async def _plan_rounds(router: LLMRouter, q: str) -> dict[str, Any]:
    """Decide whether `q` needs a 2nd (dependent) retrieval round. Conservative
    by design -- only genuine bridge questions (must discover entities first, or
    a multi-part question whose 2nd part depends on the 1st) get two rounds; the
    common case returns needs_second_round=False. Fails safe to one round."""
    sys_p, user_p = PROMPTS["retrieval_rounds_plan"](q)
    # The task must EXIST. This lookup used to sit inside the try below, so when
    # `retrieval_rounds_plan` was missing from every preset the KeyError was
    # swallowed by the fail-safe and two-round retrieval silently never ran --
    # indistinguishable from the planner legitimately choosing one round.
    # "Fail safe to one round" is right for a bad LLM response; it is wrong for
    # a misconfiguration, which is permanent and invisible.
    router.task_spec("retrieval_rounds_plan")
    try:
        out = await router.chat("retrieval_rounds_plan", system=sys_p, user=user_p)
        parsed = _extract_json(out.text) or {}
    except Exception as exc:
        log.warning(
            "round planner call failed (%s: %s); falling back to a single "
            "retrieval round", type(exc).__name__, exc,
        )
        return {"needs_second_round": False, "round1_question": "", "round2_question": ""}
    r1 = (parsed.get("round1_question") or "").strip()
    r2 = (parsed.get("round2_question") or "").strip()
    # Guard: only treat as multi-round if BOTH sub-questions are present and the
    # bridge question is actually distinct from the original (avoids spurious
    # 2-round runs the planner sometimes proposes for simple questions).
    needs = bool(parsed.get("needs_second_round")) and bool(r1) and bool(r2) \
        and r1.strip().lower() != q.strip().lower()
    return {
        "needs_second_round": needs,
        "round1_question": r1,
        "round2_question": r2,
        "reason": parsed.get("reason") or "",
    }


# --------------- persistence ---------------


async def _persist_run(
    result: RetrievalResult,
    *,
    mode: str,
    resolved_query: str,
    matched_classes: list[dict[str, Any]],
    matched_entities: list[dict[str, Any]],
    matched_times: list[dict[str, Any]],
    graph_hops: int,
    conversation_turn_id: uuid.UUID | None,
    rerank_note: dict[str, Any] | None = None,
) -> None:
    """INSERT retrieval_runs + retrieval_evidence rows."""
    run_id = uuid.uuid4()
    async with session_scope() as session:
        result.graph_version = gv = await current_version(session)
        sources = await sources_of(session, [ev["node_id"] for ev in result.evidence[:50] if ev.get("node_id")])
    async with conversation_scope() as session:
        await session.execute(
            sql_text("""
            INSERT INTO graphrag.retrieval_runs (
              id, conversation_turn_id, resolved_query, retrieval_mode,
              matched_classes, matched_entities, matched_time_instances,
              graph_hops, retrieval_plan, graph_version, created_at
            ) VALUES (
              :id, :ctid, :q, :mode,
              CAST(:mc AS jsonb), CAST(:me AS jsonb), CAST(:mt AS jsonb),
              :hops, CAST(:plan AS jsonb), :gv, now()
            )
            """),
            {
                "id": run_id, "ctid": conversation_turn_id,
                "q": resolved_query, "mode": mode,
                "mc": json.dumps([
                    {"iri": c["iri"], "label": c.get("label", "")}
                    for c in matched_classes[:20]
                ]),
                "me": json.dumps([
                    {"name": e["name"]} for e in matched_entities[:20]
                ]),
                "mt": json.dumps([
                    {"label": t["display_label"]} for t in matched_times[:10]
                ]),
                "hops": graph_hops,
                # Aliases are recorded so a bad expansion is diagnosable
                # after the fact -- otherwise a wrong mined pair would be
                # invisible in the run history.
                "plan": json.dumps({
                    "intent": result.parsed.get("intent", ""),
                    "aliases": result.parsed.get("aliases", {}),
                    "time_terms": result.parsed.get("time_terms", []),
                    "relations": [_relation_text(r) for r in result.parsed.get("relations") or []],
                    "graph_walk": result.parsed.get("graph_walk"),
                    "eval_trace": result.parsed.get("eval_trace"),
                    **({"structured_data": result.parsed["structured_data"]}
                       if result.parsed.get("structured_data") else {}),
                    # Persisted so citation quality is trendable across runs
                    # rather than only visible in a log line.
                    "invalid_citations": result.invalid_citations,
                    "unsupported_citations": result.unsupported_citations,
                    # Present only on a reranked run. Says the evidence
                    # ORDER came from distance to the question embedding
                    # while `score` is still the RRF score -- so score is
                    # not monotonic with rank here, and sorting evidence
                    # by score does NOT reproduce what was delivered.
                    **({"rerank": rerank_note} if rerank_note else {}),
                }),
                "gv": gv,
            },
        )

        # Evidence rows. evidence_uuid carries the source node's primary
        # key (chunk_id for kind='chunk', artifact_id for kind='artifact')
        # so downstream queries can JOIN re.evidence_uuid against
        # graphrag.chunks.id / graphrag.intelligence_artifacts.id without
        # parsing the IRI string. Falls back to a fresh UUID only if a
        # caller produced an evidence dict without `node_id` (legacy).
        ev_rows = []
        for ev in result.evidence[:50]:
            node_id = ev.get("node_id")
            if node_id is None:
                node_id = uuid.uuid4()
            ev_rows.append({
                "id": uuid.uuid4(),
                "retrieval_run_id": run_id,
                # A SQL result is persisted against its table's metadata
                # node (an intelligence artifact); the SQL itself is in
                # retrieval_plan.structured_data.
                "evidence_kind": "artifact" if ev["kind"] in ("sql_result", "table_metadata") else ev["kind"],
                "evidence_uuid": node_id,
                "evidence_iri": ev["iri"],
                "rank": ev["rank"],
                "score": float(ev["score"]),
                # The whole text: a saved answer must still show its sources
                # after the graph is rebuilt or the document is gone.
                "snippet": ev.get("text") or "",
                "sources": json.dumps(sources.get(str(node_id)) or (
                    [{"iri": ev["document_iri"], "title": ev.get("document_title")}] if ev.get("document_iri")
                    else [])),
                "details": json.dumps({k: ev.get(k) for k in ("sql", "params", "columns", "rows")}, default=str)
                if ev["kind"] == "sql_result" else None,
            })
        if ev_rows:
            await session.execute(
                sql_text("""
                INSERT INTO graphrag.retrieval_evidence (
                  id, retrieval_run_id, evidence_kind, evidence_uuid,
                  evidence_iri, rank, score, snippet, sources, details, created_at
                ) VALUES (
                  :id, :retrieval_run_id, :evidence_kind, :evidence_uuid,
                  :evidence_iri, :rank, :score, :snippet, CAST(:sources AS jsonb), CAST(:details AS jsonb), now()
                )
                """),
                ev_rows,
            )

    result.retrieval_run_id = run_id
