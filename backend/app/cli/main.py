"""CLI entry point.

    uv run python -m backend.app.cli <subcommand> [args]

Subcommands:
    merge          Multi-ontology consolidation (deterministic, zero LLM).
    prune          Drop classes unsupported by a documents folder (LLM-driven).
    expand         Propose new classes/relationships from documents (LLM-driven).
    prune-expand   Prune + expand in one pass (efficient: reuses LLM outputs).
    build          merge + prune-expand chained (one-shot end-to-end).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from backend.app.services import supervised


class _BenignAsyncTeardownFilter(logging.Filter):
    """Drop the harmless 'Event loop is closed' noise asyncio logs when an async
    HTTP client (httpx/anyio, used by the OpenAI/Groq/Anthropic SDKs) is
    garbage-collected AFTER a CLI stage's `asyncio.run()` loop has already closed.
    The work completed successfully -- this is teardown cleanup, not a failure.
    Only this exact case is suppressed; real errors still surface."""

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        if isinstance(exc, RuntimeError) and "Event loop is closed" in str(exc):
            return False
        msg = record.getMessage()
        if "Event loop is closed" in msg and "never retrieved" in msg:
            return False
        return True


def _extraction_cfg() -> dict:
    """The `extraction:` block in config.yaml.

    Named `extraction` rather than `entity_extraction` so it does not read as
    a sibling of `concurrency.entity_extraction`, which is about throughput
    while this is about correctness.
    """
    from backend.app.core.config import get_settings

    return (get_settings().app_config.get("extraction", {}) or {})


def _resolve_extraction_opt(
    args: argparse.Namespace, attr: str, key: str, default: Any
) -> Any:
    """CLI flag > extraction.<key> in config.yaml > default.

    Same precedence contract as `_resolve_concurrency`; an explicit flag
    always wins so a run can be reproduced from its command line alone.
    """
    explicit = getattr(args, attr, None)
    if explicit is not None:
        return explicit
    cfg = _extraction_cfg()
    return cfg[key] if key in cfg and cfg[key] is not None else default


def _config_block(name: str) -> dict:
    """A top-level block from config.yaml (or its shipped .example fallback)."""
    from backend.app.core.config import get_settings

    return (get_settings().app_config.get(name, {}) or {})


def _resolve_bool_opt(
    args: argparse.Namespace, attr: str, block: str, key: str, default: bool
) -> bool:
    """CLI flag > `<block>.<key>` in config.yaml > `default`.

    The flags using this are BooleanOptionalAction with `default=None`, so
    "not passed" is distinguishable from "passed false" -- otherwise a config
    default of true could never be turned off from the command line.
    """
    explicit = getattr(args, attr, None)
    if explicit is not None:
        return bool(explicit)
    cfg = _config_block(block)
    return bool(cfg[key]) if key in cfg and cfg[key] is not None else default


async def _corpus_has_fulltext_chunks() -> bool:
    from sqlalchemy import text as _sql

    from backend.app.db.session import session_scope

    async with session_scope() as session:
        row = await session.execute(
            _sql("SELECT EXISTS (SELECT 1 FROM graphrag.chunks "
                 "WHERE kind = 'fulltext')")
        )
        return bool(row.scalar())


async def _chunk_kind_with_entity_edges() -> str | None:
    """Which chunk kind carries viao:assertsAbout edges, i.e. what extraction used.

    Returns the kind with the most entity-bearing chunks, or None when no chunk
    has any entity edge yet.
    """
    from sqlalchemy import text as _sql

    from backend.app.db.session import session_scope

    async with session_scope() as session:
        row = await session.execute(_sql("""
            SELECT c.kind, count(DISTINCT c.id) AS n
              FROM graphrag.chunks c
              JOIN graphrag.graph_relationships g
                ON g.source_node_type = 'chunk' AND g.source_node_id = c.id
               AND g.target_node_type = 'entity'
             GROUP BY c.kind ORDER BY n DESC LIMIT 1
        """))
        hit = row.first()
        return str(hit[0]) if hit else None


def _resolve_chunk_kind_following_extraction(args: argparse.Namespace) -> str:
    """Chunk kind for `generate-artifacts`, which needs ENTITY edges.

    NOT the same rule as `enrich-time`. enrich-time only needs text, so
    following the corpus is right for it. generate-artifacts generates
    ENTITY-GROUNDED artifacts, so it must follow whatever `extract-entities`
    actually mined -- the chunk kind that carries viao:assertsAbout edges.

    Following the corpus here produced a measured failure on 2026-09-27: a
    corpus ingested with full-text chunks but extracted from summary chunks
    sent generate-artifacts at the 583 full-text chunks, which reported
    `0/583 chunks have >=1 entity` and wrote 7,384 artifacts with NO entity
    edges at all -- 0.9% of artifacts entity-linked. Re-running over the 218
    summary chunks (which do carry the edges) took that to 25.3%. Artifacts
    unreachable from an entity are invisible to the graph arm of retrieval.

    An explicit --from-fulltext / --no-from-fulltext still wins, so a run stays
    reproducible from its command line. With no entity edges anywhere yet
    (artifacts before extraction), fall back to following the corpus.
    """
    from backend.app.db.engine import reset_engine_cache

    explicit = getattr(args, "from_fulltext", None)
    if explicit is not None:
        return "fulltext" if explicit else "summary"
    try:
        kind = asyncio.run(_chunk_kind_with_entity_edges())
    except Exception as exc:                                  # pragma: no cover
        print(f"[cli] could not detect where entities live ({exc}); using summary")
        return "summary"
    finally:
        # See the loop-mismatch note in CLAUDE.local.md.
        reset_engine_cache()
    if kind is None:
        print("[cli] no entity edges yet; following the corpus instead")
        return _resolve_chunk_kind_following_corpus(args)
    print(f"[cli] following EXTRACTION: entities live on kind='{kind}' chunks")
    return kind


def _resolve_chunk_kind_following_corpus(args: argparse.Namespace) -> str:
    """Chunk kind for the stages that FOLLOW ingestion.

    `enrich-time` and `generate-artifacts` are not independently configured:
    they read whatever `register-documents` produced. Passing
    --from-fulltext / --no-from-fulltext still wins, so a run stays
    reproducible from its command line; with neither, the corpus decides.
    Falling back to 'summary' when no full-text chunks exist keeps a
    summary-only corpus working instead of scanning an empty set.
    """
    from backend.app.db.engine import reset_engine_cache

    explicit = getattr(args, "from_fulltext", None)
    if explicit is not None:
        return "fulltext" if explicit else "summary"
    try:
        found = asyncio.run(_corpus_has_fulltext_chunks())
    except Exception as exc:                                  # pragma: no cover
        print(f"[cli] could not detect chunk kinds ({exc}); using summary")
        return "summary"
    finally:
        # This asyncio.run leaves the cached engine bound to a now-dead loop;
        # the command's own asyncio.run needs a fresh one. See the loop-mismatch
        # note in CLAUDE.local.md.
        reset_engine_cache()
    kind = "fulltext" if found else "summary"
    print(f"[cli] following the corpus: using kind='{kind}' chunks")
    return kind


# Stages capped to the connection pool. Only `evaluation` remains, and only
# because it has not been audited.
#
# `entity_extraction` and `artifact_generation` were removed 2026-09-27. An AST
# scan of db_entity_extract / db_artifact_gen / db_insight_gen /
# db_recommendation_gen / db_artifact_rollup found no LLM or embedding call --
# direct or through a helper -- inside a `session_scope()` block: each worker
# takes a connection for a millisecond-scale read, releases it, then spends its
# LLM time holding nothing. Workers never outnumber connections in USE, so the
# cap only slowed them (64 -> 12 on Supabase).
#
# The 2026-09-26 EMAXCONNSESSION failure (`extract-entities` at 32 lost 62 of
# its first 71 chunks) was a POOL-SIZING bug, not worker contention:
# `set_pool_minimum(32)` grew the pool to 32 connections against Supabase
# session mode's 15-client cap. Uncapped stages never call `_cap_to_pool`, so
# they never grow the pool; `database.pool_size` + `max_overflow` stay the
# ceiling.
_POOL_BOUND_STAGES = frozenset({"evaluation"})


def _cap_to_pool(requested: int) -> int:
    """Make the connection pool serve `requested` workers, or cap to what it can.

    For a stage whose worker holds its DB session across slow LLM calls,
    running more workers than connections does not go faster -- it queues
    until `pool_timeout` and then fails the item. Only stages in
    `_POOL_BOUND_STAGES` pass through here; see that comment for why the
    extraction and artifact stages no longer do.

    The request wins where it can: `set_pool_minimum` sizes the pool before the
    engine is built, so `--concurrency 64` gets 64 connections rather than
    being quietly reduced. It is capped only when the pool already exists (its
    size is fixed for the process) or when the request exceeds the hard
    ceiling that protects the project's connection budget.
    """
    try:
        from backend.app.db.engine import pool_capacity, set_pool_minimum
        if set_pool_minimum(requested):
            return requested
        cap = pool_capacity()
    except Exception:
        return requested
    if requested > cap:
        print(
            f"[concurrency] capping {requested} -> {cap}: a worker holds a DB "
            f"connection across its LLM calls, and the pool serves {cap}. "
            f"Raise database.pool_size in config.yaml to run wider."
        )
        return cap
    return requested


def _resolve_concurrency(args: argparse.Namespace, stage: str) -> int:
    """Concurrency for one pipeline stage: CLI flag > config > legacy > 4.

    Stages run on different models with different rate limits, so each gets its
    own key under `concurrency:` in config.yaml. Resolution order:

      1. --concurrency on the command line (explicit wins, always)
      2. concurrency.<stage> in config.yaml
      3. the legacy per-section key, so pre-existing configs keep working
         (summarization.concurrency, then expansion.max_concurrent_llm_calls)
      4. 4 -- the old hardcoded default

    Wall time scales close to linearly with this, and every stage but
    summarization was previously pinned to 4 by argparse regardless of config.
    """
    from backend.app.core.config import get_settings

    _cap = _cap_to_pool if stage in _POOL_BOUND_STAGES else int

    explicit = getattr(args, "concurrency", None)
    if explicit is not None:
        return _cap(int(explicit))

    cfg = get_settings().app_config
    stage_cfg = (cfg.get("concurrency", {}) or {})
    if stage in stage_cfg:
        return _cap(int(stage_cfg[stage]))

    # Legacy fallbacks: summarization had its own key before `concurrency:`.
    if stage == "summarization":
        legacy = (cfg.get("summarization", {}) or {}).get("concurrency")
        if legacy is not None:
            return int(legacy)
    return int((cfg.get("expansion", {}) or {}).get("max_concurrent_llm_calls", 4))


def _silence_benign_asyncio_teardown() -> None:
    """Install the filter on the asyncio logger (idempotent)."""
    lg = logging.getLogger("asyncio")
    if not any(isinstance(f, _BenignAsyncTeardownFilter) for f in lg.filters):
        lg.addFilter(_BenignAsyncTeardownFilter())


def _add_output_dir(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output_ontologies"),
        help="Where to write the new version folder (default: output_ontologies/)",
    )


def _add_documents(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--documents",
        type=Path,
        required=True,
        help="Folder of PDF/TXT documents to drive pruning/expansion",
    )


def _add_selection_flags(p: argparse.ArgumentParser) -> None:
    """Corpus-selection flags. Default OFF => the full corpus builds the
    ontology, exactly as before."""
    p.add_argument(
        "--select-subset", action="store_true",
        help=(
            "Build the ontology from a REPRESENTATIVE SUBSET instead of every "
            "document. Profiles the corpus (summarize -> compress -> label -> "
            "embed), clusters it with k-means, then keeps one document per "
            "cluster, at least one per document type, and every outlier. "
            "Stops after writing selection.json unless --yes is given. "
            "Ingestion is unaffected -- register-documents still loads the "
            "whole corpus. Default: OFF."
        ),
    )
    p.add_argument(
        "--yes", action="store_true",
        help=(
            "Build the ontology from the subset. Uses the documents of the newest "
            "preview of this corpus with the same selection settings, exactly as "
            "listed; without a preview, selects and builds in one go."
        ),
    )
    p.add_argument(
        "--use-selection", type=Path, default=None, metavar="SELECTION_JSON",
        help=(
            "Build from exactly the documents in this approved selection.json. "
            "Nothing is selected again; the run stops if one of them changed."
        ),
    )
    p.add_argument(
        "--selection-sha256", default=None, metavar="HASH",
        help="With --use-selection: stop if the file is not the approved one.",
    )
    p.add_argument(
        "--selection-k-max", type=int, default=None,
        help=(
            "Upper bound on the k-means cluster sweep (default: "
            "corpus_selection.k_max, further capped at 2*sqrt(n_docs)). "
            "Raise it for a larger, more granular subset."
        ),
    )
    p.add_argument(
        "--outlier-sigma", type=float, default=None,
        help=(
            "Outlier threshold in standard deviations of the distance to the "
            "nearest selected document (default: corpus_selection."
            "outlier_sigma, 2.0). LOWER keeps more outliers."
        ),
    )
    p.add_argument(
        "--selection-concurrency", type=int, default=None, metavar="N",
        help=(
            "Parallel document-type labelling + embed-compression calls during "
            "--select-subset. Unset => corpus_selection.label_concurrency (8). "
            "These run on a cheap high-TPM model, so 32-64 is usually safe on "
            "tier 3+; size it with scripts/tpm_check.py. Note the SUMMARIZATION "
            "inside selection is governed by --summarization-concurrency, and "
            "on a cold corpus that is the long pole."
        ),
    )


def _add_input_folder(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--input",
        type=Path,
        required=True,
        help="A prior version folder (contains merged.json)",
    )


def _add_ontology_inputs(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--ontology",
        type=Path,
        action="append",
        required=True,
        help="One ontology source (.owl, .rdf, .ttl, .xml, or .zip of these). Repeat for multiple.",
    )


class _UseOwlRemoved(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):  # noqa: ANN001
        parser.error("--use-owl was removed. Edits to merged.owl are found automatically: run the command without "
                     "it, and it tells you how to apply them.")


def _removed_class_choice(value: str) -> tuple[str, str]:
    iri, sep, choice = value.rpartition("=")
    if not sep or not iri or not choice:
        raise argparse.ArgumentTypeError("expected ADDRESS=keep, ADDRESS=parent or ADDRESS=<address of a parent>")
    return iri, choice


def _add_removed_class_flag(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--removed-class", type=_removed_class_choice, action="append", default=[], metavar="ADDRESS=CHOICE",
        help=(
            "What to do with a class that is in the database and in use, but no longer in the ontology: "
            "'keep' (it returns to the ontology, in a new folder), 'parent' (its entities move to its only "
            "parent) or the address of one of its parents. ADDRESS may be 'all'. Repeatable. Without a choice "
            "the load stops and lists the options. Unused classes are removed without asking."
        ),
    )


def _add_llm_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-hops", type=int, default=None, help="Override prune_max_hops")
    p.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="Override expansion.max_cost_usd; aborts if projected cost exceeds this cap",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help=(
            "Plan only; no writes. Documents are still SUMMARIZED first (this makes "
            "LLM calls, so cost is LOW but NOT ZERO -- cached after the first run), "
            "then it stops before the class-proposal / expansion LLM stages."
        ),
    )
    p.add_argument("--use-owl", action=_UseOwlRemoved, nargs=0, help=argparse.SUPPRESS)
    p.add_argument(
        "--no-concept-heads", action="store_true",
        help=(
            "Skip Stage 3c, which gives qualified concept classes a generic "
            "parent (SemiconductorRevenue -> Revenue). On by default whenever "
            "models.yaml defines the concept_head_judge task."
        ),
    )
    p.add_argument(
        "--no-summarize-descriptions",
        dest="compact_descriptions", action="store_false", default=True,
        help=(
            "Skip compacting the input's class descriptions. By default each "
            "class without a compact_description gets one (as "
            "summarize-descriptions does: cents, saved in the output and in a "
            "cache, so later runs are free), and Stage 2 ships the short text."
        ),
    )


def _add_suggestions_flag(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--suggested-new-classes",
        type=Path,
        default=None,
        help=(
            "Optional JSON file of user-supplied class suggestions to add IN ADDITION to "
            "whatever the LLM proposes. Format: "
            "[{CLASS_TYPE, CLASS_DESCRIPTION, PARENT_CLASS_TYPE}, ...]. "
            "Used by `expand`, `prune-expand`, and `build`."
        ),
    )



def _add_structured_profile_flags(p: argparse.ArgumentParser) -> None:
    """--structured-data for prune-expand/build (profiling + new classes)."""
    p.add_argument(
        "--structured-data", type=Path, default=None, metavar="DIR",
        help=(
            "Opt-in: a folder of structured tables (CSV/TSV/JSON/Parquet, or "
            "downloader snapshots -- newest snapshot's normalized/ files). After "
            "Stage 4 an LLM writes per-table metadata (column descriptions, "
            "metrics, filters, Postgres SQL, cross-table lookups) and their "
            "concepts become ontology classes. Metadata is cached and reused by "
            "extract-entities --structured-data. One table_profile call per "
            "table (wide tables: several, in column batches) plus one "
            "table_lookups call. Default: OFF."
        ),
    )
    p.add_argument(
        "--structured-limit", type=int, default=None, metavar="N",
        help="Profile only the first N tables (alphabetical) -- smoke testing.",
    )
    p.add_argument(
        "--table-profile-concurrency", type=int, default=None, metavar="N",
        help="Concurrent table_profile calls. Unset => concurrency.table_profile in config.yaml (4).",
    )
    p.add_argument(
        "--refresh-table-metadata", action="store_true",
        help=("Re-profile tables even when cached metadata exists (hand-edited "
              "metadata from table-metadata-import is kept)."),
    )


def _add_prune_expand_flags(p: argparse.ArgumentParser, subcommand: str) -> None:
    """Flags shared by prune-expand and expand-only (identical pipelines; only
    Stage 4 differs)."""
    _add_input_folder(p)
    _add_documents(p)
    _add_output_dir(p)
    _add_llm_flags(p)
    _add_suggestions_flag(p)
    p.add_argument(
        "--tables", action="store_true",
        help=(
            "Phase 2a (opt-in): extract structured tables from PDF documents "
            "during the run. Writes JSON-LD payloads to "
            f"<output>/v<TS>-{subcommand}/tables/<sha>.jsonld and to the "
            "user cache. Has no effect on non-PDF inputs. Default: OFF."
        ),
    )
    p.add_argument(
        "--table-mining", action="store_true",
        help=(
            "Mint ONTOLOGY CLASSES from the extracted tables (requires --tables). Separate from extraction because the 6 anchor buckets in domain_concepts.owl are FINANCIAL by definition -- on a non-financial corpus this files clinical or engineering concepts beside RevenueUSDM, and Phase 2 cannot correct the taxonomy afterwards. Tables are still extracted and still reach Phase 2 retrieval without this flag. Default: OFF."
        ),
    )
    p.add_argument(
        "--no-table-vision",
        dest="table_vision", action="store_false", default=True,
        help=(
            "Disable the vision-LLM route for complex tables (use only "
            "pdfplumber's flat extraction). Free, loses nested/merged "
            "tables. Effective only when --tables is set."
        ),
    )
    p.add_argument(
        "--single-pass-summaries", action="store_true",
        help=(
            "Summarize documents with the legacy one-shot document_summarize "
            "instead of the default EVALUATED summarizer (summarize -> "
            "question-gen -> evaluate -> revise). The evaluated path is higher "
            "fidelity and its summaries are cached so register-documents reuses "
            "them for free; use this to fall back to the cheaper single-pass."
        ),
    )
    _add_selection_flags(p)



def _add_source_class_relation_flags(p: argparse.ArgumentParser) -> None:
    """Source-ontology duplicate handling (prune-expand / expand-only / build)."""
    p.add_argument(
        "--no-source-class-relations",
        dest="source_class_relations", action="store_false", default=True,
        help=(
            "Skip the source-class relation pass. By default, classes from "
            "DIFFERENT source ontologies that look alike (same name, or close "
            "embeddings) are judged by an LLM: equivalent -> owl:equivalentClass "
            "with one PRIMARY (veerla-ramrao.ai > core ontology > domain); "
            "narrower -> rdfs:subClassOf; siblings, related or unrelated -> left alone."
        ),
    )
    p.add_argument(
        "--source-class-relations-report", action="store_true",
        help=(
            "Run the source-class relation pass, write source_class_relations.json "
            "to the run folder, and apply NOTHING to the ontology (preview)."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ypo",
        description="your-end-to-end-graphrag-implementation CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    from backend.app.ingestion.cli import add_parser as add_ingest

    add_ingest(sub)
    from backend.app.prebuilt.cli import add_parser as add_prebuilt

    add_prebuilt(sub)
    sub.add_parser(
        "diagnose",
        help="Check this installation: system, memory, folders, settings files, which keys are set "
             "(names only) and the databases. Read-only. In Docker: `docker compose run --rm ingestion diagnose`.",
    ).set_defaults(func=lambda _a: __import__("backend.app.ingestion.diagnose", fromlist=["run"]).run())

    p_merge = sub.add_parser(
        "merge",
        help="Consolidate multiple ontologies (no LLM)",
        description="Load + recursively merge .owl/.rdf/.ttl/.zip inputs by IRI. Deterministic, zero LLM calls.",
    )
    _add_ontology_inputs(p_merge)
    _add_output_dir(p_merge)
    p_merge.add_argument("--link-equivalents", action="store_true",
                         help="Make the classes the sources declare equivalent one group with a primary class (free), as "
                              "expand-only does. For an ontology used as it is.")
    p_merge.set_defaults(func=_cmd_merge)

    p_prune = sub.add_parser(
        "prune",
        help="Drop classes unsupported by documents (LLM)",
    )
    _add_input_folder(p_prune)
    _add_documents(p_prune)
    _add_output_dir(p_prune)
    _add_llm_flags(p_prune)
    p_prune.set_defaults(func=_cmd_prune)

    p_expand = sub.add_parser(
        "expand",
        help="Propose new classes/relationships from documents (LLM)",
    )
    _add_input_folder(p_expand)
    _add_documents(p_expand)
    _add_output_dir(p_expand)
    _add_llm_flags(p_expand)
    _add_suggestions_flag(p_expand)
    p_expand.set_defaults(func=_cmd_expand)

    p_pe = sub.add_parser(
        "prune-expand",
        help="Prune + expand in one pass (efficient)",
    )
    p_eo = sub.add_parser(
        "expand-only",
        help="Expand without pruning: keep every source class, add new ones (LLM)",
        description=(
            "Same pipeline and flags as prune-expand -- documents, --tables, "
            "--structured-data, Stage 3 dedup of new classes, source-class "
            "equivalence -- but Stage 4 never removes unused source classes."
        ),
    )
    for _pe, _sub_name in ((p_pe, "prune-expand"), (p_eo, "expand-only")):
        _add_prune_expand_flags(_pe, _sub_name)
    p_pe.set_defaults(func=_cmd_prune_expand)
    p_eo.set_defaults(func=_cmd_expand_only)

    p_build = sub.add_parser(
        "build",
        help="merge + prune-expand chained (end-to-end)",
    )
    _add_ontology_inputs(p_build)
    _add_documents(p_build)
    _add_output_dir(p_build)
    _add_llm_flags(p_build)
    _add_suggestions_flag(p_build)
    p_build.add_argument(
        "--tables", action="store_true",
        help="Phase 2a (opt-in): extract structured tables from PDF documents.",
    )
    p_build.add_argument(
        "--table-mining", action="store_true",
        help=(
            "Mint ONTOLOGY CLASSES from the extracted tables (requires --tables). Separate from extraction because the 6 anchor buckets in domain_concepts.owl are FINANCIAL by definition -- on a non-financial corpus this files clinical or engineering concepts beside RevenueUSDM, and Phase 2 cannot correct the taxonomy afterwards. Tables are still extracted and still reach Phase 2 retrieval without this flag. Default: OFF."
        ),
    )
    p_build.add_argument(
        "--no-table-vision",
        dest="table_vision", action="store_false", default=True,
        help="Disable vision-LLM route for complex tables (uses pdfplumber-only).",
    )
    p_build.add_argument(
        "--single-pass-summaries", action="store_true",
        help="Use the legacy one-shot document summarizer instead of the default "
             "evaluated summarizer (see prune-expand --single-pass-summaries).",
    )
    p_build.add_argument(
        "--expand-only", action="store_true",
        help=("Chain merge + expand-only instead of merge + prune-expand: "
              "unused source classes are kept."),
    )
    for _p in (p_pe, p_eo, p_build):
        _add_structured_profile_flags(_p)
        _add_source_class_relation_flags(_p)
        _p.add_argument(
            "--summarization-concurrency", type=int, default=None, metavar="N",
            help=(
                "Concurrent LLM calls for the evaluated summarizer (mini-class "
                "model, ~10M TPM on OpenAI tier 4). Dominates wall time: a "
                "1.6M-token corpus is ~4h at 4 and ~25min at 32, at the same "
                "cost. Unset => concurrency.summarization in config.yaml. "
                "Use 32-64 on tier 3+, 4-8 on tier 1-2."
            ),
        )
        _p.add_argument(
            "--table-mining-concurrency", type=int, default=None, metavar="N",
            help=(
                "Concurrent LLM calls for table->ontology mining (one call per "
                "extracted table; --tables only). Same model class as "
                "summarization. Unset => concurrency.table_mining in config.yaml."
            ),
        )
        _p.add_argument(
            "--expansion-concurrency", type=int, default=None, metavar="N",
            help=(
                "Concurrent LLM calls for Stage 1/2 (chunk_classification, "
                "class_proposal). SEPARATE ON PURPOSE: class_proposal runs on "
                "gpt-4.1 at max_tokens=32768 against a ~2M TPM tier, where 32 "
                "concurrent would be ~1.3M TPM. Keep this at 4-8 even when the "
                "others are high. Unset => expansion.max_concurrent_llm_calls."
            ),
        )

        _p.add_argument(
            "--classification-concurrency", type=int, default=None, metavar="N",
            help=(
                "Concurrent Stage-1 calls (chunk_classification, gpt-4.1-mini "
                "on a ~10M TPM tier). SEPARATE from Stage 2 on purpose: sharing "
                "one value pinned this cheap stage to the expensive one's safe "
                "limit. Unset => concurrency.chunk_classification."
            ),
        )
        _p.add_argument(
            "--proposal-concurrency", type=int, default=None, metavar="N",
            help=(
                "Concurrent Stage-2 calls (class_proposal, gpt-4.1 at "
                "max_tokens=32768 on a ~2M TPM tier). Measured at only 6%% of "
                "that tier at 4, so 12-16 is usually safe -- raise it "
                "incrementally and watch for 429s. Unset => "
                "concurrency.class_proposal."
            ),
        )
        _p.add_argument(
            "--dedup-concurrency", type=int, default=None, metavar="N",
            help=(
                "Concurrent stage-3 dedup batches (match_dedup, gpt-4.1 at "
                "max_tokens=32768). A large corpus produces many batches -- 32 "
                "on a 30-doc run -- so this is its own knob. Unset => "
                "concurrency.dedup."
            ),
        )

    _add_selection_flags(p_build)
    p_build.set_defaults(func=_cmd_build)

    p_sd = sub.add_parser(
        "summarize-descriptions",
        help=(
            "Optional: prune-expand and expand-only do this by themselves. "
            "Compression of class descriptions+comments into a "
            "compact_description field on each class. Cuts Stage 2's per-"
            "class slice footprint by ~half for every subsequent prune-"
            "expand run. Writes a new folder."
        ),
    )
    _add_input_folder(p_sd)
    p_sd.add_argument(
        "--max-cost-usd",
        type=float,
        default=5.0,
        help="Hard cost cap for the summarization pass (default $5).",
    )
    p_sd.set_defaults(func=_cmd_summarize_descriptions)

    p_edits = sub.add_parser(
        "apply-ontology-edits",
        help=(
            "Show what was changed in a folder's merged.owl (in Protégé, say) and, after a confirmation, write a "
            "new version folder with those changes. The edited folder is not modified."
        ),
    )
    _add_input_folder(p_edits)
    p_edits.add_argument("--yes", action="store_true", help="Apply without asking (after you saw the list).")
    p_edits.set_defaults(func=_cmd_apply_ontology_edits)

    p_audit = sub.add_parser(
        "audit-classifications",
        help=(
            "Layer H repair: scan an existing prune-expand folder for "
            "newly-created classes that look misclassified (owl:Thing "
            "parent, corporate-suffix label not under Organization, "
            "event-keyword label not under Event, person-name label "
            "as a class, role label not under Role) and ask gpt-4o-mini "
            "to KEEP / RE_HOME / CONVERT_TO_INSTANCE each. Writes a new "
            "version folder. Cached -- re-runs are "
            "free."
        ),
    )
    _add_input_folder(p_audit)
    p_audit.set_defaults(func=_cmd_audit_classifications)

    p_repair = sub.add_parser(
        "repair-output",
        help=(
            "Deterministic repair of an existing prune-expand folder: "
            "(1) move classes that squatted into FOAF/ORG/SKOS namespaces "
            "out to the project namespace; "
            "(2) rewrite the deprecated your-personal-ontologist.local "
            "placeholder IRIs to https://veerla-ramrao.ai/ontology/...; "
            "(3) convert person-name-shaped classes parented under "
            "Person/PersonRole/Role to instances of foaf:Person. $0 LLM "
            "cost. Writes a new version folder."
        ),
    )
    _add_input_folder(p_repair)
    p_repair.add_argument(
        "--skip-foaf-cleanup", action="store_true",
        help="Skip the FOAF/ORG/SKOS squatter cleanup pass.",
    )
    p_repair.add_argument(
        "--skip-rebrand", action="store_true",
        help="Skip the brand-rewrite pass.",
    )
    p_repair.add_argument(
        "--skip-person-convert", action="store_true",
        help="Skip the person-shape force-convert pass.",
    )
    p_repair.set_defaults(func=_cmd_repair_output)

    # ---------- Phase 2: import a merge folder into Postgres ----------
    p_import = sub.add_parser(
        "import-ontology",
        help=(
            "Phase 2: import a Phase-1 merge folder into the graphrag "
            "Postgres schema. Upserts classes/properties/instances by "
            "IRI. Embeds class (label + description) via "
            "text-embedding-3-small @ 1024 dim. Bumps graph_version on "
            "success. Use --limit for smoke testing and --dry-run for "
            "a no-write rehearsal."
        ),
    )
    _add_input_folder(p_import)
    p_import.add_argument(
        "--limit", type=int, default=None,
        help=(
            "Cap how many of each entity kind to process (classes, "
            "obj_props, data_props, instances). Use --limit 5 for the "
            "Milestone A smoke test."
        ),
    )
    p_import.add_argument(
        "--dry-run", action="store_true",
        help="Report what would be imported; skip all DB writes and LLM calls.",
    )
    _add_removed_class_flag(p_import)
    p_import.set_defaults(func=_cmd_import_ontology)

    # ---------- Phase 2: monitor DB size (500 MB cap) ----------
    p_dbsize = sub.add_parser(
        "db-size",
        help=(
            "Report total + per-table Postgres size for the graphrag "
            "schema. Exit 1 if total > 400 MB (close to the 500 MB cap)."
        ),
    )
    p_dbsize.set_defaults(func=_cmd_db_size)

    # ---------- named things vs concepts among concept-typed entities ----------
    p_ckinds = sub.add_parser(
        "classify-concepts",
        help=(
            "Mark entities typed under the concept roots as named things "
            "(BMW iX3, SUSTAIN 6) or real concepts (operating margin, "
            "hypoglycemia). Named things stop being treated as concepts by "
            "retrieval. Runs automatically after extract-entities; use this to "
            "backfill an existing graph. Only entities with no verdict are "
            "sent, ~1 cheap call per 25."
        ),
    )
    p_ckinds.add_argument("--limit", type=int, default=None,
                          help="Classify at most N entities (smoke test).")
    p_ckinds.add_argument("--recheck", action="store_true",
                          help="Also re-judge entities that already have a verdict.")
    p_ckinds.add_argument("--dry-run", action="store_true",
                          help="Make the LLM calls and print the result; save nothing.")
    p_ckinds.add_argument("--show", type=int, default=50,
                          help="How many named things to print (default 50).")
    p_ckinds.set_defaults(func=_cmd_classify_concepts)

    # ---------- run counts reported after every build step ----------
    p_gstats = sub.add_parser(
        "graph-stats",
        help=(
            "Report entities, entity->entity edges, concept classes, concept "
            "entities, ontology classes and instances in the database (with "
            "the change since the last report), and -- with --ontology -- the "
            "classes/instances/concept classes a prune-expand run created."
        ),
    )
    p_gstats.add_argument("--ontology", type=Path, default=None,
                          help="A prune-expand/build version folder to report on.")
    p_gstats.add_argument("--no-db", action="store_true",
                          help="Skip the database report (ontology folder only).")
    p_gstats.add_argument("--json", action="store_true", help="Print JSON instead of text.")
    p_gstats.set_defaults(func=_cmd_graph_stats)

    # ---------- standing evaluations (backend/app/evals) ----------
    p_ecorp = sub.add_parser(
        "eval-corpus",
        help=(
            "Corpus evaluation: entities and concepts per chunk, chunks with "
            "none, relationships by type, entities per class, and entities and "
            "concepts by relationship count. Free (database only). Saved under "
            ".build/evals/<database>/."
        ),
    )
    p_ecorp.add_argument("--out", type=Path, default=None, help="Write the JSON report here.")
    p_ecorp.add_argument("--json", action="store_true", help="Print JSON instead of text.")
    p_ecorp.add_argument("--label", default="",
                         help="A name for this evaluation in LangSmith (e.g. the build or "
                              "corpus); default the database name.")
    p_ecorp.add_argument("--classes-created", type=int, default=None, metavar="N",
                         help="How many classes this build added; kept in the report.")
    p_ecorp.add_argument("--no-langsmith", action="store_true",
                         help="Do not upload this report. (With LANGSMITH_API_KEY set, every "
                              "corpus evaluation is uploaded as a run in the "
                              "<prefix>-corpus-evals project.)")
    p_ecorp.set_defaults(func=_cmd_eval_corpus)

    p_etyp = sub.add_parser(
        "eval-typing",
        help=(
            "LLM-as-judge: is each entity's class (and each concept's concept "
            "class) right? Yes/no per entity, ~1 cheap call per 20 entities "
            "(task eval_typing_judge). Run after extract-entities. Verdicts and "
            "reasons go to .build/evals/<database>/typing-<time>.jsonl."
        ),
    )
    p_etyp.add_argument("--limit", type=int, default=None,
                        help="Judge a fixed pseudo-random sample of N entities (smoke test).")
    p_etyp.add_argument("--label", default="", help="Run name in LangSmith (default database).")
    p_etyp.add_argument("--no-langsmith", action="store_true", help="Do not upload this report.")
    p_etyp.set_defaults(func=_cmd_eval_typing)

    p_eont = sub.add_parser(
        "eval-ontology",
        help=(
            "LLM-as-judge: does each class definition fit its class? Yes/no per "
            "class of a prune-expand output folder; classes with no definition "
            "are counted, not sent. ~1 cheap call per 20 classes (task "
            "eval_definition_judge). Run after prune-expand. Verdicts go to "
            ".build/evals/ontology/<folder>/definitions-<time>.jsonl."
        ),
    )
    p_eont.add_argument("folder", type=Path,
                        help="A prune-expand (or merge/build) output folder holding merged.json.")
    p_eont.add_argument("--limit", type=int, default=None,
                        help="Judge a fixed pseudo-random sample of N classes (smoke test).")
    p_eont.add_argument("--label", default="",
                        help="Run name in LangSmith (default the folder name).")
    p_eont.add_argument("--no-langsmith", action="store_true", help="Do not upload this report.")
    p_eont.set_defaults(func=_cmd_eval_ontology)

    p_eq = sub.add_parser(
        "eval-questions",
        help=(
            "Question evaluation: the entities, concepts, places, time periods "
            "and their classes each question ties to, and the summary chunks the "
            "graph walk finds. With a question file it runs retrieval without "
            "the answer call (question parse cost only); with --run-ids/--logs "
            "it reads finished query runs (free)."
        ),
    )
    p_eq.add_argument("questions", type=Path, nargs="?", default=None,
                      help="A test set (.json, eval_questions/testsets/) or a question "
                           "file, one per line (# comments allowed).")
    p_eq.add_argument("--dataset", default=None,
                      help="Read the test set from this LangSmith dataset.")
    p_eq.add_argument("--testset", type=Path, default=None,
                      help="Gold documents for --run-ids/--logs (a test set .json).")
    p_eq.add_argument("--k", type=int, default=None,
                      help="Cut-off for Recall@K, Precision@K, MRR@K (default evals.k, 10).")
    p_eq.add_argument("--answer", action="store_true",
                      help="Also generate answers (paid synthesis call per question).")
    p_eq.add_argument("--no-langsmith", action="store_true",
                      help="Do not upload this run. (With LANGSMITH_API_KEY set, every run "
                           "is uploaded as an experiment on the test set's dataset; "
                           "without it nothing is sent.)")
    p_eq.add_argument("--run-ids", nargs="+", default=None,
                      help="retrieval_runs ids of finished queries.")
    p_eq.add_argument("--logs", type=Path, nargs="+", default=None,
                      help="`query` output files; their RUN_ID lines are read.")
    p_eq.add_argument("--mode", default="simple_qa", choices=["simple_qa", "deep_research"])
    p_eq.add_argument("--use-structured-data", action="store_true",
                      help="Run the questions with structured data (tables via SQL). "
                           "A test set with \"use_structured_data\": true does this "
                           "without the flag.")
    p_eq.add_argument("--out", type=Path, default=None, help="Write the JSON report here.")
    p_eq.add_argument("--json", action="store_true", help="Print JSON instead of text.")
    p_eq.add_argument("--batch-size", type=int, default=None,
                      help="Questions per child process (default evals.batch_size, 25; "
                           "0 = all in this process). Keeps memory flat on long sets.")
    p_eq.add_argument("--traces-dir", type=Path, default=None,
                      help="Where batches save their traces. Re-run with the same "
                           "directory to resume after a crash (finished batches are "
                           "skipped). Default: a new folder under .build/evals/<db>/.")
    p_eq.add_argument("--concurrency", type=int, default=None,
                      help="Questions traced at once. Unset => concurrency.evaluation in "
                           "config.yaml (size it for your key with scripts/tpm_check.py). "
                           "Capped to the database pool.")
    p_eq.add_argument("--batch-questions", type=Path, default=None, help=argparse.SUPPRESS)
    p_eq.add_argument("--batch-out", type=Path, default=None, help=argparse.SUPPRESS)
    p_eq.set_defaults(func=_cmd_eval_questions)

    p_eds = sub.add_parser(
        "eval-dataset",
        help="Test sets in LangSmith: push a test set .json, pull a dataset back "
             "into a test set, or list datasets. Needs LANGSMITH_API_KEY in .env "
             "and langsmith.user in config.yaml.",
    )
    eds = p_eds.add_subparsers(dest="eds_cmd", required=True)
    p_push = eds.add_parser("push", help="Create/extend the dataset for a test set.")
    p_push.add_argument("testset", type=Path)
    p_pull = eds.add_parser("pull", help="Write a LangSmith dataset as a test set .json.")
    p_pull.add_argument("name", help="LangSmith dataset name.")
    p_pull.add_argument("--out", type=Path, default=None,
                        help="Default eval_questions/testsets/<name>.json")
    eds.add_parser("list", help="List the LangSmith datasets.")
    p_eds.set_defaults(func=_cmd_eval_dataset)

    # ---------- Phase 2: migrate (wraps `alembic upgrade head`) ----------
    p_migrate = sub.add_parser(
        "db-migrate",
        help=(
            "Apply outstanding Alembic migrations to the Postgres "
            "schema (wraps `alembic upgrade head`). Idempotent: safe "
            "to run repeatedly."
        ),
    )
    p_migrate.add_argument(
        "--revision", default="head",
        help="Migration revision to upgrade to (default: head).",
    )
    p_migrate.set_defaults(func=_cmd_db_migrate)

    p_downgrade = sub.add_parser(
        "db-downgrade",
        help="Roll back Alembic migrations by one or more steps.",
    )
    p_downgrade.add_argument(
        "--revision", default="-1",
        help="Target revision. Default '-1' rolls back one step; 'base' clears everything.",
    )
    p_downgrade.set_defaults(func=_cmd_db_downgrade)

    p_status = sub.add_parser(
        "db-status",
        help=(
            "Report Phase 2 DB status: graph_version, alembic revision, "
            "per-table row counts."
        ),
    )
    p_status.set_defaults(func=_cmd_db_status)

    # ---------- Phase 2: one-shot init (migrate + optional import + status) ----------
    p_init = sub.add_parser(
        "db-init",
        help=(
            "One-shot Phase 2 setup. Runs db-migrate to create/upgrade "
            "the graphrag schema, optionally imports a Phase-1 "
            "merge/prune-expand folder via --input, then reports "
            "db-status. Idempotent: safe to re-run; upserts existing rows."
        ),
    )
    p_init.add_argument(
        "--input", type=Path, default=None,
        help=(
            "(Optional) Phase-1 version folder containing merged.json "
            "(e.g. output_ontologies/v...-prune-expand/). When set, "
            "imports the ontology after the migration step."
        ),
    )
    p_init.add_argument(
        "--mode", choices=("upsert", "replace"), default="upsert",
        help=(
            "How to apply the import (default: upsert). "
            "'upsert' = insert new rows, update changed ones and remove "
            "those no longer in the ontology; a removed class that "
            "entities use needs a decision (see --removed-class). "
            "'replace' = wipe ontology_classes + properties + instances "
            "first, then import. Refuses to run if dependent tables (entities, "
            "relationships, etc.) have rows -- delete documents first."
        ),
    )
    p_init.add_argument(
        "--limit", type=int, default=None,
        help="Cap how many of each entity kind to import (smoke testing).",
    )
    p_init.add_argument(
        "--dry-run", action="store_true",
        help="Migrate + report only; skip the import even if --input is set.",
    )
    p_init.add_argument(
        "--yes", action="store_true",
        help="Skip the interactive confirmation prompt for --mode replace.",
    )
    _add_removed_class_flag(p_init)
    p_init.set_defaults(func=_cmd_db_init)

    # ---------- Phase 2: clear-corpus (wipe all corpus-derived rows) ----------
    p_clear = sub.add_parser(
        "clear-corpus",
        help=(
            "Wipe ALL corpus-derived rows (documents, chunks, "
            "time_instances, entities, intelligence_artifacts, "
            "artifact_sources, conversations, retrieval_runs, all "
            "graph_relationships except source='ONTOLOGY'). Leaves "
            "the ontology side untouched. graph_version_state is NOT "
            "reset -- the counter keeps moving forward."
        ),
    )
    p_clear.add_argument(
        "--yes", action="store_true",
        help="Required confirmation; refuses without it.",
    )
    p_clear.set_defaults(func=_cmd_clear_corpus)

    # ---------- Phase 2: Milestone B (ingestion + lifecycle) ----------
    p_reg = sub.add_parser(
        "register-documents",
        help=(
            "Milestone B: ingest a folder of .pdf/.txt files into the "
            "graphrag schema. Summarizes oversize docs via the Phase 1 "
            "disk cache, chunks, embeds, writes chunk-of edges."
        ),
    )
    p_reg.add_argument(
        "--input", type=Path, required=True,
        help="Folder of .pdf/.txt files to ingest. Generic: any corpus path.",
    )
    p_reg.add_argument(
        "--limit", type=int, default=None,
        help="Cap number of docs to process (smoke testing).",
    )
    p_reg.add_argument(
        "--dry-run", action="store_true",
        help="Report what would be ingested without writing.",
    )
    p_reg.add_argument(
        "--summarization-threshold", type=int, default=2000,
        help="Token threshold above which a doc gets pre-summarized.",
    )
    p_reg.add_argument(
        "--chunk-size", type=int, default=800,
        help="Target tokens per chunk.",
    )
    p_reg.add_argument(
        "--chunk-overlap", type=int, default=120,
        help="Token overlap between adjacent chunks.",
    )
    p_reg.add_argument(
        "--concurrency", type=int, default=None,
        help=(
            "Concurrent LLM calls for summarization. Defaults to "
            "summarization.concurrency in config.yaml (which itself falls back "
            "to expansion.max_concurrent_llm_calls). Wall time scales close to "
            "linearly with this until you hit the model's TPM limit."
        ),
    )
    p_reg.add_argument(
        "--tables", action="store_true",
        help=(
            "Phase 2a (opt-in): also ingest StructuredTable artifacts from "
            "PDF documents. Loads cached JSON-LD payloads when available "
            "(from a prior `prune-expand --tables` run) and extracts inline "
            "otherwise. Has no effect on non-PDF inputs. Default: OFF."
        ),
    )
    p_reg.add_argument(
        "--no-table-vision",
        dest="table_vision", action="store_false", default=True,
        help=(
            "Disable vision-LLM route during inline extraction. Free, loses "
            "complex tables. Effective only with --tables."
        ),
    )
    p_reg.add_argument(
        "--full-text-chunks", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Also store verbatim full-text chunks (kind='fulltext') in addition "
            "to the summary chunks. Retrieval prefers full-text chunks (better "
            "recall + exact citations), and enrich-time / generate-artifacts "
            "follow whatever this produces. Increases DB size — smoke-test with "
            "--limit and check `db-size`. Default: ON "
            "(chunking.full_text_chunks); --no-full-text-chunks for "
            "summary-only."
        ),
    )
    p_reg.add_argument(
        "--single-pass-summaries", action="store_true",
        help=(
            "Use the legacy one-shot document_summarize instead of the default "
            "EVALUATED summarizer (summarize -> question-gen -> evaluate -> revise). "
            "The evaluated path is higher-fidelity but ~6-9 LLM calls per chunk; "
            "use this to fall back to the cheaper single-pass summary."
        ),
    )
    p_reg.add_argument(
        "--eval-rounds", type=int, default=None,
        help=(
            "Evaluator revise rounds per chunk for the evaluated summarizer "
            "(default from config summarization.eval_rounds = 3). Higher = more "
            "fidelity + more cost. Ignored with --single-pass-summaries."
        ),
    )
    p_reg.add_argument(
        "--no-mine-aliases", dest="mine_aliases", action="store_false", default=True,
        help=(
            "Skip the automatic corpus-synonym refresh that normally follows a "
            "successful ingest. The refresh is free ($0, no LLM) but always scans "
            "the WHOLE corpus (~1 min per 2,500 chunks), which is wasted work "
            "during a --limit smoke test. Run `mine-aliases` yourself before "
            "querying if you skip it here."
        ),
    )
    p_reg.set_defaults(func=_cmd_register_documents)

    p_del = sub.add_parser(
        "delete-document",
        help="Soft-delete (default) or hard-delete a document by IRI.",
    )
    p_del.add_argument("--iri", required=True, help="Document IRI.")
    p_del.add_argument(
        "--hard", action="store_true",
        help="Hard delete (removes the row + cascades to chunks).",
    )
    p_del.set_defaults(func=_cmd_delete_document)

    p_upd = sub.add_parser(
        "update-document",
        help=(
            "Replace a document's content. No-op if the new file has "
            "the same sha256 as the existing one."
        ),
    )
    p_upd.add_argument("--iri", required=True, help="Existing document IRI.")
    p_upd.add_argument(
        "--path", type=Path, required=True,
        help="Path to the new file.",
    )
    p_upd.set_defaults(func=_cmd_update_document)

    p_list = sub.add_parser(
        "list-documents",
        help="List documents in the graphrag schema.",
    )
    p_list.add_argument(
        "--status", choices=("ACTIVE", "STALE", "DELETED"), default=None,
        help="Filter by status.",
    )
    p_list.add_argument(
        "--limit", type=int, default=None,
        help="Cap rows returned.",
    )
    p_list.set_defaults(func=_cmd_list_documents)

    # ---------- Phase 2: Milestone D (temporal) ----------
    p_time = sub.add_parser(
        "enrich-time",
        help=(
            "Milestone D: scan chunks for date references, mint "
            "time_instances + chunk->time edges. No LLM cost."
        ),
    )
    p_time.add_argument(
        "--limit", type=int, default=None,
        help="Cap chunks scanned (smoke testing).",
    )
    p_time.add_argument(
        "--highest-level",
        choices=("year", "quarter", "month"), default="year",
        help="Top of the time hierarchy to materialize.",
    )
    p_time.add_argument(
        "--lowest-level",
        choices=("month", "day"), default="month",
        help="Bottom of the time hierarchy + gap-fill granularity.",
    )
    p_time.add_argument(
        "--from-fulltext", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Scan ONLY the verbatim full-text chunks (--from-fulltext) or ONLY "
            "the summary chunks (--no-from-fulltext). Default: summary chunks "
            "always, plus full-text chunks when the corpus has them."
        ),
    )
    p_time.set_defaults(func=_cmd_enrich_time)

    # ---------- Phase 2: Milestone C (entity extraction) ----------
    p_ext = sub.add_parser(
        "extract-entities",
        help=(
            "Milestone C: extract named entities from chunks. For each "
            "chunk, vector-finds top-K candidate ontology classes, "
            "asks gpt-4o-mini to identify proper-noun entities + pick "
            "the right class IRI from that list. Mints entities, "
            "writes Chunk->viao:assertsAbout->Entity and "
            "Entity->rdf:type->OntologyClass edges. Idempotent."
        ),
    )
    p_ext.add_argument(
        "--scope-iri", default=None,
        help="Restrict to chunks of one document IRI.",
    )
    p_ext.add_argument(
        "--limit", type=int, default=None,
        help="Cap number of chunks processed (smoke testing).",
    )
    p_ext.add_argument(
        "--candidate-classes", type=int, default=50,
        help="How many candidate ontology classes to give the LLM per chunk.",
    )
    p_ext.add_argument(
        "--concurrency", type=int, default=None,
        help="Concurrent LLM calls. Unset => concurrency.entity_extraction in config.yaml. Wall time scales ~linearly with this; raise it on OpenAI tier 3+ (cost is unchanged), lower it on tier 1-2 where large concurrent calls throttle.",
    )
    p_ext.add_argument(
        "--max-cost-usd", type=float, default=5.0,
        help="Abort if LLM spend exceeds this within the run.",
    )
    p_ext.add_argument(
        "--batch-size", type=int, default=None,
        help=(
            "Process chunks in COMMITTED batches of this size instead of one "
            "all-or-nothing pass. Each batch's entities, relationships and edges "
            "are written before the next starts, so a kill, a crash or a "
            "--max-cost-usd trip keeps everything already paid for; re-running "
            "resumes automatically because chunk selection skips chunks that "
            "already have entity edges (no checkpoint file). Recommended for "
            "long/expensive runs: the single-shot path holds a 282-chunk, $8.75, "
            "17-minute run entirely in memory with nothing durable until the "
            "final second. Trade-off: variant-spelling collapse and the class "
            "plurality vote see one batch, not the whole run, so prefer the "
            "largest batch you can afford to lose. Unset => "
            "extraction.batch_size in config.yaml (0 = single-shot)."
        ),
    )
    p_ext.add_argument(
        "--from-fulltext", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Mine entities from the verbatim FULL-TEXT chunks (kind='fulltext') "
            "instead of the summary chunks. Far more complete (captures every "
            "study/entity in the source), but the most expensive switch in the "
            "pipeline: every full-text chunk is another entity+relationship "
            "round trip. Measured on the 42-doc mixed-regression corpus, 282 "
            "summary chunks cost $8.75 while its 1222 full-text chunks project "
            "to ~$38 (~4.3x; ~18x on corpora of long reports). --max-cost-usd "
            "defaults to 5.0, so raise it or the run trips the cap almost "
            "immediately. Retrieval reaches full-text chunks via the "
            "document-mediated bridge either way, so turn this on for entity "
            "RECALL in long documents, not for citation quality. Requires the "
            "corpus was ingested with full-text chunks. Default: OFF "
            "(extraction.from_fulltext). Set independently of the other "
            "stages, which follow the corpus."
        ),
    )
    p_ext.add_argument(
        "--no-relationships", action="store_true",
        help=(
            "Skip entity->entity relationship extraction (a SECOND LLM call "
            "per chunk, after entities are known so the candidate-predicate "
            "menu can be narrowed to their actual classes). Measured on 442 "
            "chunks it is not more expensive than the one-call version -- the "
            "entity prompt shrinks and the second call is skipped for chunks "
            "with under two entities or no fitting predicate. Use this only to "
            "reproduce pre-relationship behaviour."
        ),
    )
    p_ext.add_argument(
        "--no-relationship-gap-pass", action="store_true",
        help=(
            "Skip the SECOND relationship pass, which shows the model the "
            "first pass's accepted relationships and asks only for what it "
            "missed. One pass finds a different ~70%% of a chunk's "
            "relationships on each run. Costs one extra call per chunk."
        ),
    )
    p_ext.add_argument(
        "--no-relationship-orphan-check", action="store_true",
        help=(
            "Skip the orphan check: entities still without a relationship "
            "after both passes are listed, and the model (task "
            "relationship_orphan_check) either returns a relationship the "
            "passage states for each or flags why there is none. Its "
            "relationships face the same gates and the verifier. Costs one "
            "call per chunk that has orphans."
        ),
    )
    p_ext.add_argument(
        "--no-verify-relationships", action="store_true",
        help=(
            "Skip the THIRD pass that checks each relationship's quoted "
            "evidence actually SUPPORTS the claim. The structural checks "
            "verify a quote occurs in the chunk and names both entities; they "
            "cannot tell that 'lawsuits filed against A by B' does not mean A "
            "sued B. On a 30-doc news corpus roughly half of a hand-checked "
            "sample was wrong despite passing every structural gate. Costs one "
            "extra cheap call per chunk that produced relationships."
        ),
    )
    p_ext.add_argument(
        "--rescue-relationships", action="store_true",
        help=(
            "EXPERIMENTAL, OFF by default -- it MEASURED WORSE. Re-asks for "
            "claims whose evidence is sound but whose predicate failed the "
            "domain/range check, using a wider menu (either end matching "
            "instead of both). The motivation is real: the strict menu offered "
            "a median of 8 of 620 predicates on a news corpus. But on that "
            "corpus it rescued 74 claims and precision fell from ~75%% to "
            "~45%% -- the wider menu lets through predicates whose OTHER end "
            "is nonsense ('Nvidia based_near Gaza', 'Warner Music Group "
            "hasSubOrganization David Bowie'). Needs a per-pair menu, not a "
            "per-chunk one, before it earns its place."
        ),
    )
    p_ext.add_argument(
        "--entity-identity", choices=("name", "name-class"), default="name",
        help=(
            "What makes two mentions the SAME entity. 'name' (default): one "
            "node per name, primary class by majority vote, other observed "
            "classes kept as extra rdf:type edges. 'name-class' is the old "
            "behaviour, which split one entity into a node per class -- "
            "measured 18 separate 'Google' nodes on a 30-doc corpus, which "
            "breaks multi-hop traversal."
        ),
    )
    p_ext.add_argument(
        "--validate-entities", action="store_true",
        help=(
            "Turn on the review loop (OFF by default). After entities are "
            "extracted, a DIFFERENT and stronger model (models.yaml task "
            "`entity_validate`) sees the same candidate-class menu plus the "
            "entities just extracted, returns a verdict per entity and any it "
            "thinks were missed, and anything actionable triggers a "
            "re-extraction of that chunk with the critique appended. Catches "
            "what the structural checks cannot: an entity forced under a "
            "same-topic sibling because the menu had nothing better (a "
            "furniture retailer typed ContainerShippingCarrier), and entities "
            "typed to classes that are really individuals ('ChollaUnit4' -- "
            "19 unrelated power plants). Costs up to 2 extra calls per chunk "
            "per round; raise --max-cost-usd accordingly, especially with "
            "--from-fulltext."
        ),
    )
    p_ext.add_argument(
        "--validation-rounds", type=int, default=None,
        help=(
            "How many validate->re-extract rounds per chunk when "
            "--validate-entities is on. Unset => extraction.validation_rounds "
            "in config.yaml (default 2). Each round is one validator call "
            "plus, ONLY when the validator finds something actionable, one "
            "re-extraction call -- so a clean chunk costs one extra call, not "
            "two. 0 disables the loop."
        ),
    )
    p_ext.add_argument(
        # default=None (not False) so an absent flag falls through to
        # extraction.concept_pass in config.yaml; store_true's usual False
        # default would satisfy _resolve_extraction_opt and make the config
        # key dead.
        "--concept-pass", action="store_true", default=None,
        help=(
            "Run a SECOND extraction call per chunk asking only for the "
            "CONCEPTS the passage develops -- freight rates, consolidation, "
            "overcapacity -- rather than the named things it mentions (ON by "
            "default; unset => extraction.concept_pass in config.yaml, which "
            "defaults to true; --no-concept-pass turns it off). "
            "Concept classes (EconomicConcept, Metric, Process, Industry) are "
            "reachable by the main pass too, but one call holding both jobs "
            "spends its attention on the named entities: on a measured "
            "shipping chunk it found 1 concept where the passage developed at "
            "least 5. Costs one extra call per chunk (`concept_extract`, same "
            "cheap tier as entity_extract, ~half the output size)."
        ),
    )
    p_ext.add_argument(
        "--no-concept-pass", dest="concept_pass", action="store_false", default=None,
        help="Skip the concept pass (on by default; see --concept-pass).",
    )
    p_ext.add_argument(
        "--recovery-pool", type=int, default=None,
        help=(
            "How far abstention recovery may reach, in classes, measured by "
            "vector distance from the chunk (unset => extraction.recovery_pool, "
            "default 400; 0 disables). When the model answers NONE_OF_THESE it "
            "names the type it wanted, and ~half the time that class already "
            "exists and merely missed the top-K menu -- the entity was lost to "
            "a ranking miss, not an ontology gap. Bounded to the chunk's "
            "neighbourhood so an exact name match cannot pull in a homonym."
        ),
    )
    p_ext.add_argument(
        "--no-menu-filter", action="store_true",
        help=(
            "Do NOT withhold instance-shaped and disjunction-shaped class "
            "labels from the candidate menu. prune-expand can mint "
            "individuals as classes ('ChollaUnit4') and disjunctions from "
            "unresolved relation endpoints ('SegmentOperatingExpense or "
            "SegmentAsset'); neither is a KIND, so no entity can legitimately "
            "instantiate them, yet both rank high in the vector search "
            "because they are lexically close to the entity. Use this only to "
            "reproduce pre-filter behaviour."
        ),
    )
    p_ext.add_argument(
        "--max-candidate-l2", type=float, default=None,
        help=(
            "Hard L2-distance ceiling for the candidate-class vector search. "
            "Unset => extraction.max_candidate_l2 in config.yaml (default: no "
            "ceiling). Without one, EVERY chunk receives exactly "
            "--candidate-classes classes however unrelated they are, so the "
            "model always has a plausible-looking sibling to force an entity "
            "into. With one, a chunk can get fewer -- or zero, in which case "
            "it is SKIPPED, not failed. Embeddings are unit-normalised, so "
            "the useful range is 0..2; measure with "
            "--report-candidate-distances before setting it."
        ),
    )
    p_ext.add_argument(
        "--no-ancestor-closure", action="store_true",
        help=(
            "Do NOT add the superclass chain of each menu entry to the "
            "candidate menu. Closure is on by default because a pure top-K "
            "menu fills every slot with hyper-specific classes: measured on a "
            "utility 10-K the menu offered 'AESO' and 'MISO' but not "
            "'Organization', and 276 of ~340 entity mentions were abstained "
            "for want of a general class. Use this only to reproduce "
            "pre-closure behaviour."
        ),
    )
    p_ext.add_argument(
        "--report-candidate-distances", action="store_true",
        help=(
            "Diagnostic: print the distribution of chunk->class embedding "
            "distances by rank, then exit without extracting. Use it to pick "
            "--max-candidate-l2 from measurement rather than guesswork."
        ),
    )
    p_ext.add_argument(
        "--orphan-batch-size", type=int, default=None,
        help="Orphans per relationship_orphan_check call (default 8; unset => "
             "extraction.orphan_batch_size in config.yaml). One call for ALL "
             "of a chunk's orphans loses recall badly as the list grows -- "
             "measured, a 31-orphan call proposed 2 rescues where the same "
             "model asked about one orphan found the edge at 0.95 confidence. "
             "Smaller batches trade calls for recall.",
    )
    p_ext.add_argument(
        "--no-embed-relationships", action="store_true",
        help=(
            "Skip the post-insert relationship embedding pass. Retrieval's "
            "relationship-aware hop and relation-filtered class search then "
            "fall back to the broad walk for this run's edges; "
            "`embed-relationships` can backfill later."
        ),
    )
    p_ext.add_argument(
        "--structured-data", type=Path, default=None, metavar="DIR",
        help=(
            "Opt-in: after extraction, load the structured tables in DIR as "
            "Postgres tables (graphrag.<table>) and link each table's metadata "
            "node to ontology classes and existing entities. Metadata comes from "
            "the cache written by prune-expand --structured-data (no LLM calls); "
            "a table missing from the cache is profiled now. Default: OFF."
        ),
    )
    p_ext.add_argument("--structured-limit", type=int, default=None, metavar="N",
                       help="Load only the first N tables (alphabetical) -- smoke testing.")
    p_ext.add_argument("--structured-table", action="append", default=None, metavar="NAME",
                       help=("Load/profile only this table (repeatable). NAME is the table name "
                             "discovery assigns over the whole folder (printed at start)."))
    p_ext.add_argument("--table-profile-concurrency", type=int, default=None, metavar="N",
                       help="Concurrent table_profile calls for cache misses (default config).")
    p_ext.add_argument("--refresh-table-metadata", action="store_true",
                       help="Re-profile tables even when cached metadata exists.")
    p_ext.add_argument("--structured-only", action="store_true",
                       help="Skip entity extraction; only load/link --structured-data.")
    p_ext.set_defaults(func=_cmd_extract_entities)

    # ---------- structured data: review loop ----------
    p_tme = sub.add_parser(
        "table-metadata-export",
        help="Write the loaded tables' metadata (descriptions, metrics, filters, "
             "SQL, lookups) as one editable Markdown file per table.",
    )
    p_tme.add_argument("--table", action="append", default=None, metavar="NAME",
                       help="Table to export (repeatable). Default: every loaded table.")
    p_tme.add_argument("-o", "--output-dir", required=True, type=Path,
                       help="Folder for the <table>.md files (created if missing).")
    p_tme.set_defaults(func=_cmd_table_metadata_export)

    p_tmi = sub.add_parser(
        "table-metadata-import",
        help="Read edited table-metadata Markdown back: validate every SQL "
             "statement (guard + EXPLAIN), show the diff, update the metadata "
             "node + embedding, rebuild its graph edges, and keep the edit in "
             "the metadata cache (edited: true).",
    )
    p_tmi.add_argument("paths", nargs="+", type=Path,
                       help="Markdown file(s) or folder(s) of <table>.md files.")
    p_tmi.add_argument("--dry-run", action="store_true",
                       help="Validate and show the diff; change nothing.")
    p_tmi.add_argument("--no-entity-links", action="store_true",
                       help="Rebuild only the class edges (skip matching key values to entities).")
    p_tmi.set_defaults(func=_cmd_table_metadata_import)

    p_tmr = sub.add_parser(
        "table-metadata-refine",
        help="Second metadata pass on LOADED tables: measure each table's "
             "structure with SQL (grain, columns that only identify the report "
             "a value came from), define its MEASURES with one LLM call, then "
             "test every stored query on the data (repair once, drop what "
             "still fails). Runs automatically after extract-entities "
             "--structured-data; already-refined tables make no LLM call.",
    )
    p_tmr.add_argument("--table", action="append", default=None, metavar="NAME",
                       help="Table to refine (repeatable). Default: every loaded table.")
    p_tmr.add_argument("--refresh", action="store_true",
                       help="Refine again even when the metadata is already refined.")
    p_tmr.add_argument("--relink", action="store_true",
                       help="For already-refined tables: NO model and NO embedding call; re-compile "
                            "and re-test every stored query, re-derive query tags and the graph links "
                            "(classes, entities, periods, places). Verdicts whose SQL changed become "
                            "stale (a later run without --relink re-verifies them).")
    p_tmr.add_argument("--no-verify", action="store_true",
                       help="Skip the independent verification (task table_verify) of the column "
                            "metadata and of every stored query against its label/description.")
    p_tmr.add_argument("--reverify", action="store_true",
                       help="Verify again even when the metadata is already verified.")
    p_tmr.add_argument("--no-entity-links", action="store_true",
                       help="Rebuild only the class edges (skip matching key values to entities).")
    p_tmr.add_argument("--json", action="store_true", help="Print the per-table reports as JSON.")
    p_tmr.set_defaults(func=_cmd_table_metadata_refine)

    p_tou = sub.add_parser(
        "table-ontology-update",
        help="Add the class proposals that table-metadata-refine persisted for the FINAL "
             "verified catalogs (concepts no existing class matched) to a NEW ontology "
             "version (existing dedup/parent resolution, configured base IRI), import it, "
             "resolve the catalogs to the new IRIs and verify catalog = DB = OWL. "
             "No measure discovery is re-run; repeating it reuses IRIs.",
    )
    p_tou.add_argument("--input", type=Path, required=True,
                       help="Ontology version folder to extend (holds merged.json).")
    p_tou.add_argument("--output-dir", type=Path, default=Path("output_ontologies"))
    p_tou.add_argument("--no-import", action="store_true",
                       help="Write the version folder only; do not import it or relink catalogs.")
    p_tou.add_argument("--json", action="store_true")
    p_tou.set_defaults(func=_cmd_table_ontology_update)

    p_tq = sub.add_parser(
        "table-query",
        help="Build and run one table query with no LLM: a stored metric/filter/"
             "query/lookup by id, or a JSON query spec. The SQL is compiled "
             "deterministically from the spec and runs read-only.",
    )
    p_tq.add_argument("table", help="Loaded table name (see table-metadata-export).")
    g_tq = p_tq.add_mutually_exclusive_group(required=True)
    g_tq.add_argument("--query-id", help="Stored item id from the table's metadata.")
    g_tq.add_argument("--spec", type=Path, help="JSON file holding a query spec.")
    p_tq.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                      help="Parameter value (repeatable). Lists: comma-separated.")
    p_tq.add_argument("--sql-only", action="store_true", help="Print the compiled SQL; do not run it.")
    p_tq.add_argument("--max-rows", type=int, default=50)
    p_tq.add_argument("--json", action="store_true", help="Print the result as JSON.")
    p_tq.set_defaults(func=_cmd_table_query)

    # ---------- Phase 2: Milestone E (artifacts) ----------
    p_art = sub.add_parser(
        "generate-artifacts",
        help=(
            "Milestone E: generate intelligence artifacts. Default = "
            "Claim+Finding+Observation per chunk plus per-doc Summary."
        ),
    )
    p_art.add_argument(
        "--type",
        choices=("Claim", "Finding", "Observation", "Event", "Summary",
                 "Insight", "Recommendation"),
        default=None,
        action="append",
        help=(
            "Restrict to specific types (repeatable). Default = the five "
            "ground-level types (Claim, Finding, Observation, Event, "
            "Summary). Insight + Recommendation must be opted in "
            "explicitly (they use gpt-4.1; cost ~$2 for full corpus)."
        ),
    )
    p_art.add_argument(
        "--min-claims-per-class", type=int, default=10,
        help="Insight only: minimum Claims+Findings per ontology class "
             "for a cluster to qualify.",
    )
    p_art.add_argument(
        "--top-insights", type=int, default=15,
        help="Recommendation only: how many top Insights to synthesize from.",
    )
    p_art.add_argument(
        "--theme-label", default="Corpus-wide synthesis",
        help="Recommendation only: thematic label for the synthesis run.",
    )
    p_art.add_argument(
        "--scope-iri", default=None,
        help="Restrict to one document IRI.",
    )
    p_art.add_argument(
        "--limit", type=int, default=None,
        help="Cap chunks/docs processed.",
    )
    p_art.add_argument(
        "--concurrency", type=int, default=None,
        help="Concurrent LLM calls.",
    )
    p_art.add_argument(
        "--max-cost-usd", type=float, default=5.0,
        help="Abort if LLM spend exceeds this within the run.",
    )
    p_art.add_argument(
        "--batch-size", type=int, default=None,
        help=(
            "Per-chunk artifacts (Claim/Finding/Observation/Event) in COMMITTED "
            "batches of this size instead of one all-or-nothing pass. A kill or "
            "a --max-cost-usd trip keeps every finished batch, and re-running "
            "resumes automatically (chunks with artifacts are skipped). Memory "
            "stays flat regardless of corpus size. Unset => "
            "artifact_generation.batch_size in config.yaml (0 = single-shot)."
        ),
    )
    p_art.add_argument(
        "--no-entities", action="store_true",
        help=(
            "Skip entity grounding -- run with the generic prompt. "
            "By default generate-artifacts looks up each chunk's "
            "entities (from extract-entities) and feeds them to the "
            "LLM so artifact text names them specifically. Without "
            "this flag, if `graphrag.entities` is empty the command "
            "errors with a hint to run extract-entities first."
        ),
    )
    p_art.add_argument(
        "--from-fulltext", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Extract per-chunk artifacts (Claim/Finding/Observation/Event) from "
            "the verbatim FULL-TEXT chunks instead of the summary chunks. "
            "Default: FOLLOW EXTRACTION — whichever chunk kind carries "
            "viao:assertsAbout edges, because artifacts are ENTITY-GROUNDED "
            "and a chunk kind with no entity edges yields artifacts no entity "
            "can reach. Measured 2026-09-27: forcing full-text on a "
            "summary-extracted corpus reported `0/583 chunks have >=1 entity` "
            "and wrote 7,384 artifacts with 0.9%% entity-linked; over the "
            "summary chunks it was 25.3%%. Pass the flag (or "
            "--no-from-fulltext) to force one anyway."
        ),
    )
    # ---- Hierarchical clustered rollups (post-processing over existing artifacts) ----
    p_art.add_argument(
        "--rollup", action="store_true",
        help=(
            "After the base stages, cluster semantically-similar artifacts and "
            "mint NEW lossless rollup artifacts (originals retained; linked via "
            "viao:referencesArtifact). Gives retrieval a coarse-to-fine layer. "
            "Uses gpt-4.1 (artifact_merge). Smoke-test with --scope-iri/--limit "
            "+ --rollup-layers 1 and check db-size before a full run."
        ),
    )
    p_art.add_argument(
        "--rollup-layers", type=int, default=2,
        help="Rollup hierarchy depth: leaves -> L1 -> L2 ... (default 2).",
    )
    p_art.add_argument(
        "--rollup-threshold", type=float, default=0.35,
        help="Max L2 embedding distance for two artifacts to cluster "
             "(smaller = tighter/fewer merges). Default 0.35; tune per corpus.",
    )
    p_art.add_argument(
        "--rollup-min-cluster", type=int, default=2,
        help="Minimum artifacts in a cluster to produce a rollup (default 2).",
    )
    p_art.add_argument(
        "--rollup-max-neighbors", type=int, default=25,
        help="Max same-type neighbors fetched per artifact when clustering "
             "(default 25).",
    )
    p_art.add_argument(
        "--rollup-eval-rounds", type=int, default=None,
        help="Lossless-merge revise passes per rollup cluster (default from "
             "config summarization.rollup_eval_rounds = 2). After each merge an "
             "LLM checks for dropped facts and a reviser adds them back. 0 = merge "
             "only (faster, may lose data). Higher = safer + more LLM cost.",
    )
    p_art.add_argument(
        "--rollup-type",
        choices=("Claim", "Finding", "Observation", "Event", "Summary",
                 "Insight", "Recommendation", "StructuredTable"),
        default=None, action="append",
        help="Artifact types to roll up (repeatable). Default = ALL types "
             "except StructuredTable. Clustering is homogeneous within each type.",
    )
    p_art.set_defaults(func=_cmd_generate_artifacts)

    p_relink = sub.add_parser(
        "relink-artifact-entities",
        help=(
            "Add artifact -> assertsAbout -> entity edges using entity aliases "
            "as well as full names (e.g. an artifact saying 'FTX' links to "
            "FTX Trading Ltd.). For builds made before alias-aware linking. "
            "No LLM calls; additive."
        ),
    )
    p_relink.add_argument("--dry-run", action="store_true",
                          help="Report how many edges would be added; write nothing.")
    p_relink.set_defaults(func=_cmd_relink_artifact_entities)

    p_geo = sub.add_parser(
        "enrich-geo",
        help=(
            "Build the place hierarchy a region question walks down. First, "
            "with no model: places matching a geography class follow its "
            "partOfClass chain, and the containers on it become entities "
            "(Japan -> East Asia -> Asia). Then a cheap model links cities and "
            "other names between existing entities (Frankfurt -> Germany). The "
            "edges are world knowledge, not corpus evidence: they are labelled "
            "as such and never cited. ~1 cheap call per 40 places."
        ),
    )
    p_geo.add_argument(
        "--dry-run", action="store_true",
        help="Report how many place entities were found and how many batches "
             "would run; no LLM calls, no writes.",
    )
    p_geo.add_argument("--limit", type=int, default=None,
                       help="Consider at most N place entities (smoke test).")
    p_geo.add_argument(
        "--ontology-only", action="store_true",
        help="Stop before the model step. Costs only the embedding of any new "
             "containers; for adding the hierarchy to an existing graph.",
    )
    p_geo.add_argument(
        "--class-labels", nargs="+", default=None,
        help="Ontology class labels that denote a place (subclasses included). "
             "Unset => geo_enrichment.class_labels in config.yaml, else a "
             "generic default (Place/Country/City/Region/...).",
    )
    p_geo.set_defaults(func=_cmd_enrich_geo)

    p_embrel = sub.add_parser(
        "embed-relationships",
        help=(
            "Backfill graphrag.graph_relationships.embedding for extracted "
            "entity->entity edges: one vector over '<source> <relation> "
            "<target>. <evidence>'. Retrieval uses it for relationship-aware "
            "hopping and for ranking a class's members by a relation phrase. "
            "Idempotent (only NULL embeddings by default); embeddings-only, "
            "so a few cents per 100k edges."
        ),
    )
    p_embrel.add_argument(
        "--all", dest="only_missing", action="store_false", default=True,
        help="Re-embed every extracted edge, not just those with no vector. "
             "Use after changing how the edge text is built.",
    )
    p_embrel.add_argument("--limit", type=int, default=None,
                          help="Embed at most N edges (smoke test).")
    p_embrel.add_argument(
        "--dry-run", action="store_true",
        help="Report how many edges would be embedded and print sample texts; "
             "no API calls, no writes.",
    )
    p_embrel.set_defaults(func=_cmd_embed_relationships)

    p_regen = sub.add_parser(
        "regenerate-stale-artifacts",
        help=(
            "Regenerate artifacts for documents whose OLD versions left STALE "
            "artifacts behind (from update / soft-delete): regenerate scoped to "
            "the ACTIVE successor document, then retire the stale rows."
        ),
    )
    p_regen.add_argument(
        "--dry-run", action="store_true",
        help="Report how many STALE artifacts + updated docs would be acted on; no writes.",
    )
    p_regen.add_argument(
        "--max-cost-usd", type=float, default=10.0,
        help="Cost cap passed to the scoped regeneration.",
    )
    p_regen.add_argument("--concurrency", type=int, default=None,
                         help="Concurrent LLM calls. Unset => concurrency.artifact_generation in config.yaml. Wall time scales ~linearly with this; raise it on OpenAI tier 3+ (cost is unchanged), lower it on tier 1-2 where large concurrent calls throttle.")
    p_regen.add_argument(
        "--no-retire", dest="retire", action="store_false", default=True,
        help="Regenerate but keep the STALE rows instead of retiring them (status -> DELETED).",
    )
    p_regen.set_defaults(func=_cmd_regenerate_stale_artifacts)

    # ---------- Phase 2: corpus-mined synonyms ----------
    p_ma = sub.add_parser(
        "mine-aliases",
        help=(
            "Extract synonym pairs from the corpus -- parenthetical "
            "apposition ('MOUNJARO (tirzepatide) injection'), explicit alias "
            "phrases, and the skos:altLabel annotations already imported with "
            "the ontology -- then have the LLM mode's `alias_judge` model drop "
            "pairs that are not two names for one thing (verdicts cached; "
            "~$0.17-0.26 per 600 new pairs). Populates graphrag.term_aliases, "
            "which retrieval uses to expand query terms."
        ),
    )
    p_ma.add_argument(
        "--dry-run", action="store_true",
        help="Print the pairs and write NOTHING. Run this first to eyeball "
             "precision before anything lands in the database.",
    )
    p_ma.add_argument(
        "--limit", type=int, default=None,
        help="Scan at most N chunks (smoke test). Ontology annotations are "
             "always scanned in full -- they are already in the DB and cheap.",
    )
    p_ma.add_argument(
        "--min-occurrences", type=int, default=1,
        help="Drop pairs seen fewer than this many times. 1 (default) keeps "
             "everything; the parenthetical convention is high-precision, so a "
             "single well-formed mention is usually real.",
    )
    p_ma.add_argument(
        "--show", type=int, default=40,
        help="How many pairs to print (default 40).",
    )
    p_ma.add_argument(
        "--no-judge", dest="judge", action="store_false", default=True,
        help="Skip the LLM judge and write every mined pair (the pre-0013 "
             "behaviour). Not for real corpora: about 7 in 10 pairs mined "
             "from web text were false on the 2026-10-19 build.",
    )
    p_ma.add_argument("--verbose", action="store_true", help="Per-page progress.")
    p_ma.set_defaults(func=_cmd_mine_aliases)

    # ---------- Phase 2: Milestone F (retrieval + answer synthesis) ----------
    p_q = sub.add_parser(
        "query",
        help=(
            "Milestone F: run the 12-step retrieval pipeline against a "
            "natural-language question and synthesize an answer with "
            "citations. Persists retrieval_runs + retrieval_evidence."
        ),
    )
    p_q.add_argument("question", help="The user question, in quotes.")
    p_q.add_argument(
        "--mode",
        choices=("simple_qa", "deep_research", "artifact_only", "artifact-only"),
        default="deep_research",
        help=(
            "deep_research (default): structured 7-section output "
            "(SPECIFICS / ANALYSIS / ANSWER / CONTRADICTIONS / "
            "CLAIMS / DATA COVERAGE MISMATCH / KEY INSIGHTS). "
            "simple_qa: tight 1-3 sentence direct answer. "
            "artifact_only: same structured output, but retrieves ONLY from the "
            "intelligence artifacts (all types, entity-linked + global vector), "
            "never chunks."
        ),
    )
    p_q.add_argument(
        "--top-k", type=int, default=None,
        help="How many candidates to surface as evidence. Defaults to "
             "30 for deep_research, 20 for simple_qa.",
    )
    p_q.add_argument(
        "--hops", type=int, default=None,
        help="Graph BFS depth from seed nodes. Default from config.yaml qa.hops.",
    )
    p_q.add_argument(
        "--max-cost-usd", type=float, default=1.0,
        help="Abort if LLM spend exceeds this within the run.",
    )
    p_q.add_argument(
        "--no-decompose", action="store_true",
        help="Skip step 9a query decomposition; use original query as single probe.",
    )
    p_q.add_argument(
        "--max-probes", type=int, default=5,
        help="Cap on number of vector-search probes (incl. the original query).",
    )
    p_q.add_argument(
        "--rerank", action="store_true",
        help=(
            "Re-sort the fused chunk pool by distance to the QUESTION "
            "embedding before truncating to --top-k. RRF fuses rank order and "
            "discards distance, so a chunk that placed well across several "
            "probes can outrank one that is genuinely closer to the question; "
            "this restores that signal and raises precision. Costs no extra LLM "
            "call (the question is already embedded), just one SQL query. "
            "Unset => qa.rerank_after_fusion in config.yaml (default off)."
        ),
    )
    p_q.add_argument(
        "--no-concepts", action="store_true",
        help=(
            "Turn off the concept layer for this query: concept seeds, "
            "concept-name seeds, terminal concepts and the seed co-occurrence "
            "voter (all ON by default; qa.concept_seeds / concept_name_seeds / "
            "concept_terminal / seed_cooccurrence: false turn them off one by one)."
        ),
    )
    p_q.add_argument(
        "--use-structured-data", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Let simple_qa / deep_research read the loaded data tables "
            "(extract-entities --structured-data): tables reached through the "
            "graph walk are offered to one selection call that picks stored "
            "SQL; results are row-capped (qa.structured_max_rows) and cited. "
            "Unset => qa.use_structured_data (off)."
        ),
    )
    p_q.add_argument(
        "--json", action="store_true",
        help="Print the full response envelope as JSON.",
    )
    p_q.add_argument(
        "--verbose", action="store_true",
        help="Print debug info from each pipeline step.",
    )
    p_q.add_argument(
        "--no-persist", dest="persist", action="store_false", default=True,
        help=(
            "Do not write retrieval_runs / retrieval_evidence rows. Makes the "
            "run read-only against the database, so a local build can be tested "
            "against a deployed corpus without leaving test traffic in it."
        ),
    )
    p_q.add_argument(
        "--single-round", dest="multi_round", action="store_false", default=True,
        help=(
            "Disable the 2-round iterative retrieval (deep_research only). By "
            "default, a planner detects dependent multi-part questions (e.g. "
            "'compare X to its competitors, which is fastest?') and runs a bridge "
            "round to discover entities first. This flag forces a single round."
        ),
    )
    p_q.set_defaults(func=_cmd_query)

    # ---------- Phase 2: Eval framework (LLM-as-judge) ----------
    p_ev = sub.add_parser(
        "evaluate-queries",
        help=(
            "Run a question file through the F retrieval pipeline N "
            "times per question, then score each answer on 4 LLM-judged "
            "metrics (comprehensiveness, no-hallucination, consistency, "
            "gap detection) plus wall-time. Writes JSON + optional MD log."
        ),
    )
    p_ev.add_argument("--questions", type=Path, required=True,
                      help="Text file; one question per line; `#` comments; "
                           "`[gap]` tag marks questions the corpus shouldn't "
                           "be able to answer.")
    p_ev.add_argument(
        "--mode",
        choices=("simple_qa", "deep_research", "artifact_only", "artifact-only"),
        default="deep_research",
    )
    p_ev.add_argument("--runs-per-question", type=int, default=3)
    p_ev.add_argument(
        "--use-structured-data", action=argparse.BooleanOptionalAction, default=None,
        help="Answer with the loaded data tables too (see `query --use-structured-data`). "
             "Unset => qa.use_structured_data (off).",
    )
    p_ev.add_argument(
        "--judge-model",
        default=None,
        metavar="[PROVIDER:]MODEL",
        help="Run the four judge_* tasks on this model instead of the ones in "
             "config/models.yaml (default). Any model: the provider is inferred "
             "from the name (claude-* -> anthropic, gpt-*/o* -> openai, org/model "
             "-> deepinfra) or given as provider:model (e.g. groq:openai/gpt-oss-"
             "120b). Its API key must be set.",
    )
    p_ev.add_argument("--output", type=Path, default=None,
                      help="Detailed JSON log.")
    p_ev.add_argument("--output-md", type=Path, default=None,
                      help="Human-readable markdown summary.")
    p_ev.add_argument("--max-cost-usd", type=float, default=10.0,
                      help="Whole-run cost cap; aborts mid-run.")
    p_ev.add_argument("--query-max-cost-usd", type=float, default=0.20,
                      help="Per-query cost cap inside the eval loop.")
    p_ev.add_argument("--concurrency", type=int, default=None,
                      help="Concurrent LLM calls. Unset => concurrency.evaluation in config.yaml. Wall time scales ~linearly with this; raise it on OpenAI tier 3+ (cost is unchanged), lower it on tier 1-2 where large concurrent calls throttle.")
    p_ev.add_argument("--verbose", action="store_true")
    p_ev.set_defaults(func=_cmd_evaluate_queries)

    # ---------- Phase 2: Milestone G (conversation-aware QA) ----------
    p_conv = sub.add_parser(
        "conversation",
        help=(
            "Multi-turn QA. `start` opens a conversation; `turn` adds "
            "a follow-up resolved against prior turns; `show` replays."
        ),
    )
    conv_sub = p_conv.add_subparsers(dest="conv_cmd", required=True)

    conv_sub.add_parser(
        "setup",
        help=(
            "Give conversations their own database (CONVERSATIONS_DATABASE_URL in .env): "
            "creates it, then copies the conversations in the graph database. Safe to repeat."
        ),
    ).set_defaults(func=_cmd_conversation_setup)
    p_conv_start = conv_sub.add_parser("start", help="Open a new conversation.")
    p_conv_start.add_argument(
        "--title", default=None,
        help="Optional title (stored in conversations.extra_metadata.title).",
    )
    p_conv_start.add_argument(
        "--json", action="store_true",
        help="Print full JSON envelope instead of just the IRI.",
    )
    p_conv_start.set_defaults(func=_cmd_conversation_start)

    p_conv_turn = conv_sub.add_parser(
        "turn", help="Add one turn (a question) to a conversation."
    )
    p_conv_turn.add_argument("--conv", required=True, help="Conversation IRI.")
    p_conv_turn.add_argument("question", help="The user question in quotes.")
    p_conv_turn.add_argument(
        "--mode",
        choices=("simple_qa", "deep_research", "artifact_only", "artifact-only"),
        default="deep_research",
    )
    p_conv_turn.add_argument("--top-k", type=int, default=None)
    p_conv_turn.add_argument("--hops", type=int, default=None,
                             help="Graph BFS depth. Default from config.yaml qa.hops.")
    p_conv_turn.add_argument(
        "--max-cost-usd", type=float, default=0.50,
        help=(
            "Per-turn cost cap. Default 0.50: a deep_research turn runs the "
            "2-round bridge + several gpt-4.1 synthesis calls, which the old "
            "0.20 cap could truncate. simple_qa turns stay well under it."
        ),
    )
    p_conv_turn.add_argument("--no-decompose", action="store_true")
    p_conv_turn.add_argument("--max-probes", type=int, default=5)
    p_conv_turn.add_argument(
        "--rerank", action="store_true",
        help="Vector-rerank the fused pool against the question embedding "
             "before truncation (see `query --rerank`).",
    )
    p_conv_turn.add_argument(
        "--no-concepts", action="store_true",
        help="Turn off the concept layer for this turn (see `query --no-concepts`).",
    )
    p_conv_turn.add_argument(
        "--use-structured-data", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Let simple_qa / deep_research read the loaded data tables "
            "(extract-entities --structured-data): tables reached through the "
            "graph walk are offered to one selection call that picks stored "
            "SQL; results are row-capped (qa.structured_max_rows) and cited. "
            "Unset => qa.use_structured_data (off)."
        ),
    )
    p_conv_turn.add_argument(
        "--history-window", type=int, default=3,
        help="How many prior turns to feed into follow-up resolution.",
    )
    p_conv_turn.add_argument("--json", action="store_true")
    p_conv_turn.add_argument("--verbose", action="store_true")
    p_conv_turn.set_defaults(func=_cmd_conversation_turn)

    p_conv_show = conv_sub.add_parser(
        "show", help="Replay a conversation."
    )
    p_conv_show.add_argument("--conv", required=True, help="Conversation IRI.")
    p_conv_show.add_argument("--json", action="store_true")
    p_conv_show.set_defaults(func=_cmd_conversation_show)

    # ---- Phase 3: Render lifecycle CLI -----------------------------------
    p_rb = sub.add_parser(
        "render-bootstrap",
        help=(
            "One-time setup helper: list Render owners to find your "
            "RENDER_OWNER_ID."
        ),
    )
    p_rb.add_argument("--json", action="store_true")
    p_rb.set_defaults(func=_cmd_render_bootstrap)

    p_ri = sub.add_parser(
        "render-init",
        help=(
            "First-time CLI deploy: create backend + frontend services on "
            "Render from render.yaml + .env, no dashboard click-through."
        ),
    )
    p_ri.add_argument(
        "--branch", default=None,
        help=("Git branch to deploy (default: current local branch). Also moves "
              "EXISTING services to this branch, e.g. --branch main after a "
              "feature branch is merged and deleted."),
    )
    p_ri.add_argument(
        "--repo", default=None,
        help="GitHub repo URL (default: parsed from 'origin' remote).",
    )
    p_ri.add_argument(
        "--no-deploy", action="store_true",
        help="Create services + env vars but skip the initial deploy trigger.",
    )
    p_ri.add_argument(
        "--llm-mode", default=None, choices=sorted(_RENDER_MODES),
        help=("LLM mode the deployed backend runs (default: the last mode "
              "select_llm_mode.py recorded, else openai). Sets "
              "MODELS_CONFIG_PATH and pushes only that mode's provider keys."),
    )
    p_ri.set_defaults(func=_cmd_render_init)

    p_rs = sub.add_parser(
        "render-status",
        help="Show the state of one or all Render services.",
    )
    p_rs.add_argument(
        "--service", default="all",
        help="Service name (backend / frontend) or 'all' (default).",
    )
    p_rs.add_argument("--json", action="store_true")
    p_rs.set_defaults(func=_cmd_render_status)

    p_rd = sub.add_parser(
        "render-deploy",
        help="Trigger a fresh deploy of a Render service.",
    )
    p_rd.add_argument(
        "--service", default="backend",
        help="Service name (backend / frontend). Default: backend.",
    )
    p_rd.add_argument(
        "--wait", action="store_true",
        help="Poll until the deploy reaches 'live' or 'failed'.",
    )
    p_rd.add_argument(
        "--clear-cache", action="store_true",
        help="Pass clearCache:'clear' to the deploy.",
    )
    p_rd.add_argument("--json", action="store_true")
    p_rd.set_defaults(func=_cmd_render_deploy)

    p_rsus = sub.add_parser(
        "render-suspend",
        help="Suspend a Render service (stops compute immediately).",
    )
    p_rsus.add_argument("--service", help="Service name.")
    p_rsus.add_argument(
        "--all", action="store_true",
        help="Suspend backend + frontend together.",
    )
    p_rsus.set_defaults(func=_cmd_render_suspend)

    p_rres = sub.add_parser(
        "render-resume",
        help="Resume a previously-suspended Render service.",
    )
    p_rres.add_argument("--service", help="Service name.")
    p_rres.add_argument(
        "--all", action="store_true",
        help="Resume backend + frontend together.",
    )
    p_rres.set_defaults(func=_cmd_render_resume)

    p_rl = sub.add_parser(
        "render-logs",
        help="Fetch recent log lines from a Render service.",
    )
    p_rl.add_argument("--service", required=True, help="Service name.")
    p_rl.add_argument(
        "--since", default="30m",
        help="Look back this far (e.g. 5m, 1h, 24h). Default: 30m.",
    )
    p_rl.add_argument("--limit", type=int, default=100)
    p_rl.add_argument("--json", action="store_true")
    p_rl.set_defaults(func=_cmd_render_logs)

    p_rtd = sub.add_parser(
        "render-takedown",
        help=(
            "Suspend (default) or delete the backend + frontend services. "
            "Requires --yes."
        ),
    )
    p_rtd.add_argument(
        "--hard", action="store_true",
        help="Delete the services entirely (irreversible). Default: suspend.",
    )
    p_rtd.add_argument(
        "--yes", action="store_true",
        help="Confirm the takedown without an interactive prompt.",
    )
    p_rtd.set_defaults(func=_cmd_render_takedown)

    return parser


# ---------- Subcommand handlers (lazy-import pipeline so `merge` doesn't pull
# in openai/groq SDKs and `pipeline.py` can stay self-contained).


def _cmd_merge(args: argparse.Namespace) -> int:
    from backend.app.services.pipeline import run_merge

    version_dir = run_merge(input_ontologies=args.ontology, output_root=args.output_dir,
                            link_equivalents=args.link_equivalents)
    supervised.report(folder=str(version_dir))
    print(f"\nMERGED ontology written to: {version_dir}")
    return 0


def _cmd_prune(args: argparse.Namespace) -> int:
    from backend.app.services.pipeline import run_prune

    version_dir = asyncio.run(
        run_prune(
            input_folder=args.input,
            documents_dir=args.documents,
            output_root=args.output_dir,
            max_hops=args.max_hops,
            max_cost_usd=args.max_cost_usd,
            dry_run=args.dry_run,
            compact_descriptions=args.compact_descriptions,
        )
    )
    print(f"\nPRUNED ontology written to: {version_dir}")
    return 0


def _cmd_expand(args: argparse.Namespace) -> int:
    from backend.app.services.pipeline import run_expand

    version_dir = asyncio.run(
        run_expand(
            input_folder=args.input,
            documents_dir=args.documents,
            output_root=args.output_dir,
            max_hops=args.max_hops,
            max_cost_usd=args.max_cost_usd,
            dry_run=args.dry_run,
            compact_descriptions=args.compact_descriptions,
            suggested_new_classes=args.suggested_new_classes,
        )
    )
    print(f"\nEXPANDED ontology written to: {version_dir}")
    return 0


def _pe_kwargs(args: argparse.Namespace) -> dict:
    """Keyword arguments shared by prune-expand / expand-only / build."""
    return dict(
        documents_dir=args.documents,
        output_root=args.output_dir,
        max_hops=args.max_hops,
        max_cost_usd=args.max_cost_usd,
        dry_run=args.dry_run,
        compact_descriptions=args.compact_descriptions,
        suggested_new_classes=args.suggested_new_classes,
        extract_tables=getattr(args, "tables", False),
        mine_table_concepts=getattr(args, "table_mining", False),
        table_vision=getattr(args, "table_vision", True),
        single_pass_summaries=getattr(args, "single_pass_summaries", False),
        select_subset=getattr(args, "select_subset", False),
        selection_yes=getattr(args, "yes", False),
        use_selection=getattr(args, "use_selection", None),
        selection_sha256=getattr(args, "selection_sha256", None),
        selection_k_max=getattr(args, "selection_k_max", None),
        selection_outlier_sigma=getattr(args, "outlier_sigma", None),
        selection_concurrency=getattr(args, "selection_concurrency", None),
        summarization_concurrency=getattr(args, "summarization_concurrency", None),
        table_mining_concurrency=getattr(args, "table_mining_concurrency", None),
        expansion_concurrency=getattr(args, "expansion_concurrency", None),
        classification_concurrency=getattr(args, "classification_concurrency", None),
        proposal_concurrency=getattr(args, "proposal_concurrency", None),
        dedup_concurrency=getattr(args, "dedup_concurrency", None),
        structured_data=getattr(args, "structured_data", None),
        structured_limit=getattr(args, "structured_limit", None),
        table_profile_concurrency=getattr(args, "table_profile_concurrency", None),
        refresh_table_metadata=getattr(args, "refresh_table_metadata", False),
        source_class_relations=getattr(args, "source_class_relations", True),
        source_class_relations_report=getattr(args, "source_class_relations_report", False),
    )


def _cmd_prune_expand(args: argparse.Namespace) -> int:
    from backend.app.services.pipeline import run_prune_and_expand

    version_dir = asyncio.run(
        run_prune_and_expand(input_folder=args.input, **_pe_kwargs(args))
    )
    supervised.report(folder=str(version_dir))
    print(f"\nPRUNED+EXPANDED ontology written to: {version_dir}")
    _print_ontology_stats(version_dir)
    return 0


def _cmd_expand_only(args: argparse.Namespace) -> int:
    from backend.app.services.pipeline import run_expand_only

    version_dir = asyncio.run(
        run_expand_only(input_folder=args.input, **_pe_kwargs(args))
    )
    supervised.report(folder=str(version_dir))
    print(f"\nEXPANDED (no prune) ontology written to: {version_dir}")
    _print_ontology_stats(version_dir)
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    from backend.app.services.pipeline import run_build

    version_dir = asyncio.run(
        run_build(
            input_ontologies=args.ontology,
            expand_only=getattr(args, "expand_only", False),
            **_pe_kwargs(args),
        )
    )
    print(f"\nBUILT ontology written to: {version_dir}")
    return 0


def _cmd_summarize_descriptions(args: argparse.Namespace) -> int:
    from backend.app.services.pipeline import run_summarize_descriptions

    summary = asyncio.run(
        run_summarize_descriptions(
            input_folder=args.input,
            max_cost_usd=args.max_cost_usd,
        )
    )
    print(f"\nSUMMARIZE-DESCRIPTIONS DONE -> {summary['output_folder']}")
    print(f"  classes total:       {summary['classes_total']}")
    print(f"  classes summarized:  {summary['classes_summarized']}")
    print(f"  classes skipped:     {summary['classes_skipped']}")
    print(f"  LLM calls:           {summary['llm_calls']}")
    print(f"  cost:                ${summary['cost_usd']:.4f}")
    return 0


def _cmd_apply_ontology_edits(args: argparse.Namespace) -> int:
    from backend.app.services.ontology_edits import apply_changes, apply_edits, find_edits
    from backend.app.services.folder_io import read_merged_json

    changes = find_edits(args.input)
    if not changes:
        print(f"No edits in {args.input / 'merged.owl'}. Keep using this folder.")
        return 0
    apply_changes(read_merged_json(args.input), changes)  # stops here when something cannot be applied
    print(f"Changes in {args.input / 'merged.owl'}:")
    for line in changes.lines():
        print(f"  {line}")
    if not args.yes:
        if not sys.stdin.isatty():
            print("\nNothing was written. Check the list, then run the command again with --yes.")
            return 1
        if input("\nApply these changes to a new folder? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Nothing was written.")
            return 1
    out = apply_edits(args.input, args.input.resolve().parent, changes)
    print(f"\nEDITED ontology written to: {out}\nUse this folder for the next step.")
    return 0


def _cmd_audit_classifications(args: argparse.Namespace) -> int:
    from backend.app.services.pipeline import run_audit_classifications

    asyncio.run(run_audit_classifications(input_folder=args.input))
    return 0


def _cmd_repair_output(args: argparse.Namespace) -> int:
    from backend.app.services.pipeline import run_repair_output

    asyncio.run(run_repair_output(
        input_folder=args.input,
        do_foaf_cleanup=not args.skip_foaf_cleanup,
        do_rebrand=not args.skip_rebrand,
        do_person_convert=not args.skip_person_convert,
    ))
    return 0


def _cmd_import_ontology(args: argparse.Namespace) -> int:
    from backend.app.services.db_ontology_import import import_ontology_folder

    summary = asyncio.run(import_ontology_folder(
        input_folder=args.input,
        limit=args.limit,
        dry_run=args.dry_run,
        removed_class_choices=dict(args.removed_class),
    ))
    print(f"\nDB-IMPORT SUMMARY -> {args.input}")
    print(f"  classes seen      : {summary.classes_total}")
    print(f"  classes embedded  : {summary.classes_embedded}")
    print(f"  obj_props seen    : {summary.obj_props_total}")
    print(f"  data_props seen   : {summary.data_props_total}")
    print(f"  instances seen    : {summary.instances_total}")
    print(f"  embed cost        : ${summary.cost_usd:.4f}")
    if summary.dry_run:
        print("  (DRY RUN -- no DB writes happened)")
    return 0


def _cmd_db_size(args: argparse.Namespace) -> int:
    from backend.app.services.db_size import report_db_size

    asyncio.run(report_db_size())
    return 0


def _concept_roots_from_config() -> list[str]:
    roots = _extraction_cfg().get("concept_class_roots")
    return [r for r in (roots or []) if isinstance(r, str)]


def _print_ontology_stats(version_dir: Path) -> None:
    from backend.app.services.run_stats import format_ontology_stats, ontology_stats

    try:
        stats = ontology_stats(version_dir, _concept_roots_from_config())
    except (OSError, ValueError) as exc:
        print(f"[graph-stats] no ontology counts for {version_dir}: {exc}")
        return
    print(f"\nONTOLOGY COUNTS ({version_dir.name})")
    print(format_ontology_stats(stats))


def _cmd_graph_stats(args: argparse.Namespace) -> int:
    from sqlalchemy.engine import make_url

    from backend.app.core.config import get_settings
    from backend.app.db.session import session_scope
    from backend.app.services.run_stats import (
        diff_against_snapshot,
        format_graph_stats,
        format_ontology_stats,
        graph_stats,
        ontology_stats,
    )

    roots = _concept_roots_from_config()
    out: dict[str, Any] = {}
    if args.ontology is not None:
        out["ontology"] = ontology_stats(args.ontology, roots)
    if not args.no_db:
        async def _go() -> dict[str, int]:
            async with session_scope() as session:
                return await graph_stats(session, roots)

        now = asyncio.run(_go())
        url = make_url(get_settings().database_url)
        db_name = f"{url.host or 'local'}_{url.port or ''}_{url.database or ''}"
        out["database"] = now
        out["database_delta"] = diff_against_snapshot(db_name, now)
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    if "ontology" in out:
        print(f"ONTOLOGY COUNTS ({args.ontology.name})")
        print(format_ontology_stats(out["ontology"]))
    if "database" in out:
        print("GRAPH COUNTS (database)")
        print(format_graph_stats(out["database"], out["database_delta"]))
    return 0


async def _run_corpus_eval() -> dict[str, Any]:
    from backend.app.db.session import session_scope
    from backend.app.evals.corpus_eval import corpus_eval

    async with session_scope() as session:
        return await corpus_eval(session)


def _print_corpus_eval(report: dict[str, Any], out: Path | None = None, *,
                       upload: bool = True, label: str = "") -> str | None:
    """Returns what became of the upload, or None when there was none."""
    from backend.app.evals import langsmith_sync
    from backend.app.evals.common import save_report
    from backend.app.evals.corpus_eval import format_corpus_eval

    print("CORPUS EVALUATION")
    print(format_corpus_eval(report))
    print(f"[eval-corpus] saved {save_report('corpus', report, out)}")
    return langsmith_sync.maybe_upload_corpus(report, label=label) if upload else None


def _cmd_eval_corpus(args: argparse.Namespace) -> int:
    report = asyncio.run(_run_corpus_eval())
    if args.classes_created is not None:
        report["classes_created"] = args.classes_created
    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return 0
    uploaded = _print_corpus_eval(report, args.out, upload=not args.no_langsmith, label=args.label)
    supervised.report(corpus=report, langsmith=uploaded)
    return 0


def _cmd_eval_typing(args: argparse.Namespace) -> int:
    from backend.app.db.session import session_scope
    from backend.app.evals import langsmith_sync
    from backend.app.evals.judge_evals import format_judge_eval, save_typing, typing_eval
    from backend.app.services.llm_router import LLMRouter

    async def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        async with session_scope() as session:
            return await typing_eval(session, LLMRouter(), limit=args.limit)

    report, items = asyncio.run(run())
    summary, _log = save_typing(report, items)
    print("TYPING EVALUATION (LLM judge)")
    print(format_judge_eval(report))
    print(f"[eval-typing] saved {summary}")
    if not args.no_langsmith:
        langsmith_sync.maybe_upload_judge(report, label=args.label)
    return 0


def _cmd_eval_ontology(args: argparse.Namespace) -> int:
    from backend.app.evals import langsmith_sync
    from backend.app.evals.judge_evals import format_judge_eval, ontology_eval, save_ontology
    from backend.app.services.llm_router import LLMRouter

    if not (args.folder / "merged.json").exists():
        print(f"[eval-ontology] no merged.json in {args.folder}")
        return 2
    report, items = asyncio.run(ontology_eval(
        args.folder, LLMRouter(), _concept_roots_from_config(), limit=args.limit))
    summary, _log = save_ontology(report, items)
    print("ONTOLOGY EVALUATION (LLM judge)")
    print(format_judge_eval(report))
    print(f"[eval-ontology] saved {summary}")
    if not args.no_langsmith:
        langsmith_sync.maybe_upload_judge(report, label=args.label or args.folder.name)
    return 0


def _cmd_eval_questions(args: argparse.Namespace) -> int:
    from backend.app.evals.common import save_report
    from backend.app.evals.question_eval import (
        describe,
        format_question_eval,
        runs_from_logs,
        traces_by_retrieval,
        traces_from_runs,
    )
    from backend.app.evals.testset import load_testset

    if args.batch_questions:  # child of a batched run (traces_in_batches)
        from backend.app.evals.question_eval import run_batch_file

        asyncio.run(run_batch_file(args.batch_questions, args.batch_out,
                                   mode=args.mode, answer=args.answer,
                                   structured=args.use_structured_data,
                                   concurrency=args.concurrency or 1))
        return 0

    runs = [(r, "") for r in (args.run_ids or [])]
    runs += runs_from_logs(args.logs) if args.logs else []
    if not runs and args.questions is None and not args.dataset:
        print("eval-questions: give a test set or question file, --dataset, "
              "--run-ids or --logs", file=sys.stderr)
        return 2
    try:
        if args.dataset:
            from backend.app.evals.langsmith_sync import pull_testset

            testset = pull_testset(args.dataset)
        else:
            path = args.testset or (args.questions if not runs else None)
            testset = load_testset(path) if path else None
    except Exception as exc:
        print(f"eval-questions: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    from datetime import UTC, datetime

    from backend.app.evals.common import REPORT_ROOT, configured_batch_size, database_name
    from backend.app.evals.question_eval import traces_in_batches

    batch_size = args.batch_size if args.batch_size is not None else configured_batch_size()
    # Same knob as evaluate-queries: concurrency.evaluation, sized from the
    # key's own TPM/RPM by scripts/tpm_check.py and capped to the DB pool.
    concurrency = 1 if runs else _resolve_concurrency(args, "evaluation")
    if not runs:
        print(f"[eval-questions] concurrency = {concurrency} (questions at once)")
    structured = bool(args.use_structured_data or (testset and testset.use_structured_data))
    questions = [] if runs else [q.question for q in testset.questions]
    batched = bool(questions) and batch_size > 0 and len(questions) > batch_size
    pre: tuple[list[dict[str, Any]], float] | None = None
    if batched:
        traces_dir = args.traces_dir or (
            REPORT_ROOT / database_name()
            / f"traces-{testset.name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}")
        print(f"[eval-questions] {len(questions)} questions in batches of {batch_size}; "
              f"traces in {traces_dir}")
        try:
            pre = traces_in_batches(questions, mode=args.mode, answer=args.answer,
                                    batch_size=batch_size, traces_dir=traces_dir,
                                    structured=structured, concurrency=concurrency)
        except (RuntimeError, ValueError) as exc:
            print(f"eval-questions: {exc}", file=sys.stderr)
            return 1

    async def _go() -> dict[str, Any]:
        cost = 0.0
        if pre is not None:
            traces, cost = pre
        elif runs:
            traces = await traces_from_runs(runs)
        else:
            traces, cost = await traces_by_retrieval(
                questions, mode=args.mode, answer=args.answer, structured=structured,
                concurrency=concurrency)
        report = await describe(traces, testset, args.k)
        report["summary"]["cost_usd"] = None if cost is None else round(cost, 4)
        return report

    report = asyncio.run(_go())
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print("QUESTION EVALUATION")
        print(format_question_eval(report))
        cost = report["summary"]["cost_usd"]
        print(f"[eval-questions] {'unknown cost' if cost is None else f'cost ${cost:.4f}'}; "
              f"saved {save_report('questions', report, args.out)}")
    if not args.no_langsmith:
        from backend.app.evals.langsmith_sync import maybe_upload
        from backend.app.evals.question_eval import _testset_for

        # Finished runs carry their own mode; label the experiment with it.
        modes = {r.get("mode") for r in report["questions"]} - {None}
        mode = modes.pop() if len(modes) == 1 else args.mode
        maybe_upload(report, _testset_for([r["question"] for r in report["questions"]],
                                          testset, "query-runs"), mode=mode)
    return 0


def _cmd_eval_dataset(args: argparse.Namespace) -> int:
    from backend.app.evals import langsmith_sync as ls
    from backend.app.evals.testset import load_testset

    try:
        if args.eds_cmd == "push":
            out = ls.push_testset(load_testset(args.testset))
            print(f"[eval-dataset] {out['dataset']}: "
                  f"{'created, ' if out['created'] else ''}{out['added']} question(s) added, "
                  f"{out.get('updated', 0)} updated, {out['already_there']} already there")
        elif args.eds_cmd == "pull":
            ts = ls.pull_testset(args.name)
            path = args.out or Path("eval_questions/testsets") / f"{ts.name}.json"
            ts.save(path)
            print(f"[eval-dataset] {len(ts.questions)} question(s) -> {path}")
        else:
            for d in ls.list_datasets():
                print(f"{d['name']}\t{d['examples']}\t{d['description'][:60]}")
    except Exception as exc:
        print(f"[eval-dataset] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_db_migrate(args: argparse.Namespace) -> int:
    """Wraps `alembic upgrade <revision>`."""
    from alembic import command
    from alembic.config import Config as AlembicConfig

    cfg = AlembicConfig("alembic.ini")
    print(f"[db-migrate] upgrading to revision: {args.revision}")
    command.upgrade(cfg, args.revision)
    print("[db-migrate] DONE")
    return 0


def _cmd_db_downgrade(args: argparse.Namespace) -> int:
    """Wraps `alembic downgrade <revision>`."""
    from alembic import command
    from alembic.config import Config as AlembicConfig

    cfg = AlembicConfig("alembic.ini")
    print(f"[db-downgrade] target revision: {args.revision}")
    command.downgrade(cfg, args.revision)
    print("[db-downgrade] DONE")
    return 0


def _cmd_db_status(args: argparse.Namespace) -> int:
    from backend.app.services.db_status import report_db_status

    asyncio.run(report_db_status())
    return 0


def _cmd_db_init(args: argparse.Namespace) -> int:
    """One-shot: migrate -> (optional) wipe -> (optional) import -> status.

    Idempotent. Safe to re-run -- the migration is no-op if already
    applied; default mode 'upsert' makes the ontology tables match the folder.
    """
    from alembic import command
    from alembic.config import Config as AlembicConfig

    from backend.app.db.engine import reset_engine_cache
    from backend.app.services.db_status import report_db_status

    if args.input is not None:
        # Before the wipe of --mode replace.
        from backend.app.services.ontology_edits import require_no_edits

        require_no_edits(args.input)

    print("=" * 64)
    print("DB-INIT: step 1/4 -- migrate (alembic upgrade head)")
    print("=" * 64)
    cfg = AlembicConfig("alembic.ini")
    command.upgrade(cfg, "head")
    print("[db-init] migrate DONE")
    print()

    # Alembic ran its own asyncio loop; that loop is now closed. Drop
    # the cached engine so the next get_engine() builds fresh against
    # the new loop. Can't await dispose_engine() here -- it would try
    # to close connections bound to the dead loop.
    reset_engine_cache()

    # ---- Optional wipe (--mode replace) ----
    if args.input is not None and args.mode == "replace" and not args.dry_run:
        print("=" * 64)
        print("DB-INIT: step 2/4 -- wipe ontology tables (--mode replace)")
        print("=" * 64)

        from backend.app.services.db_ontology_wipe import wipe_ontology_tables

        try:
            asyncio.run(wipe_ontology_tables(confirm=args.yes))
            reset_engine_cache()
        except RuntimeError as exc:
            print(f"\n[db-init] WIPE REFUSED: {exc}")
            print("[db-init] Either clear the corpus first, or use --mode upsert.")
            return 1
        print()
    else:
        # `--mode replace` without `--input` used to fall through here and do
        # nothing at all -- no wipe, no import, no warning. Say so.
        if args.input is None and args.mode == "replace" and not args.dry_run:
            print("[db-init] --mode replace requires --input (the wipe only runs "
                  "as part of an import); nothing was wiped.")
        if args.input is not None and not args.dry_run:
            print("=" * 64)
            print("DB-INIT: step 2/4 -- mode=upsert, no wipe needed")
            print("=" * 64)
            print()

    if args.input is not None and not args.dry_run:
        from backend.app.services.db_ontology_import import import_ontology_folder
        print("=" * 64)
        print(f"DB-INIT: step 3/4 -- import from {args.input}")
        print("=" * 64)
        asyncio.run(import_ontology_folder(
            input_folder=args.input,
            limit=args.limit,
            dry_run=False,
            removed_class_choices=dict(args.removed_class),
        ))
        print()
        reset_engine_cache()
    elif args.input is not None and args.dry_run:
        print("=" * 64)
        print("DB-INIT: step 3/4 -- import SKIPPED (--dry-run set)")
        print("=" * 64)
        print(f"  would have imported: {args.input}")
        print()
    else:
        print("=" * 64)
        print("DB-INIT: step 3/4 -- no --input given, skipping import")
        print("=" * 64)
        print()

    print("=" * 64)
    print("DB-INIT: step 4/4 -- report status")
    print("=" * 64)
    asyncio.run(report_db_status())
    return 0


def _cmd_clear_corpus(args: argparse.Namespace) -> int:
    from backend.app.services.db_corpus_wipe import wipe_corpus

    try:
        asyncio.run(wipe_corpus(confirm=args.yes))
    except RuntimeError as exc:
        print(f"[clear-corpus] REFUSED: {exc}")
        return 1
    return 0


def _cmd_register_documents(args: argparse.Namespace) -> int:
    from backend.app.services.db_document_ingest import ALIAS_REFRESH_FAILED, ingest_documents_folder

    concurrency = _resolve_concurrency(args, "summarization")
    print(f"[register-documents] summarization concurrency = {concurrency}")

    summary = asyncio.run(
        ingest_documents_folder(
            folder=args.input,
            limit=args.limit,
            dry_run=args.dry_run,
            summarization_threshold=args.summarization_threshold,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            concurrency=concurrency,
            extract_tables=getattr(args, "tables", False),
            table_vision=getattr(args, "table_vision", True),
            full_text_chunks=_resolve_bool_opt(
                args, "full_text_chunks", "chunking", "full_text_chunks", True
            ),
            summarization_method=(
                "single_pass" if getattr(args, "single_pass_summaries", False) else None
            ),
            eval_rounds=getattr(args, "eval_rounds", None),
            mine_aliases=getattr(args, "mine_aliases", True),
        )
    )
    supervised.report(documents=asdict(summary))
    return ALIAS_REFRESH_FAILED if summary.alias_refresh_failed else 0


def _cmd_delete_document(args: argparse.Namespace) -> int:
    from backend.app.services.db_document_ingest import ALIAS_REFRESH_FAILED
    from backend.app.services.db_document_lifecycle import delete_document

    result = asyncio.run(delete_document(iri=args.iri, hard=args.hard))
    return ALIAS_REFRESH_FAILED if result["alias_refresh_failed"] else 0


def _cmd_update_document(args: argparse.Namespace) -> int:
    from backend.app.services.db_document_ingest import ALIAS_REFRESH_FAILED
    from backend.app.services.db_document_lifecycle import update_document

    try:
        result = asyncio.run(update_document(iri=args.iri, new_path=args.path))
    except ValueError as exc:
        print(f"[update-document] {exc}")
        return 1
    print(result)
    return ALIAS_REFRESH_FAILED if result.get("alias_refresh_failed") else 0


def _cmd_list_documents(args: argparse.Namespace) -> int:
    from backend.app.services.db_document_lifecycle import list_documents

    rows = asyncio.run(list_documents(status=args.status, limit=args.limit))
    if not rows:
        print("(no documents)")
        return 0
    print(f"{'status':<10} {'v':<3} {'chunks':<7} {'created_at':<26} title")
    print("-" * 100)
    for r in rows:
        print(
            f"{r['status']:<10} {r['version']:<3} {r['chunks']:<7} "
            f"{r['created_at']:<26} {r['title']}"
        )
    return 0


def _cmd_enrich_time(args: argparse.Namespace) -> int:
    from backend.app.services.db_temporal_enrich import enrich_temporal

    # Summary chunks ALWAYS, full-text too when the corpus has them. Summary
    # chunks carry the entities and artifacts, and retrieval reaches full text
    # only through them (summary -> document -> fulltext), so dating only the
    # full-text set left time and entities on disjoint nodes. An explicit
    # --from-fulltext / --no-from-fulltext still scans just that one kind.
    if getattr(args, "from_fulltext", None) is not None:
        kinds = [_resolve_chunk_kind_following_corpus(args)]
    else:
        kinds = ["summary"]
        if _resolve_chunk_kind_following_corpus(args) == "fulltext":
            kinds.append("fulltext")
    summary = asyncio.run(
        enrich_temporal(
            limit=args.limit,
            highest_level=args.highest_level,
            lowest_level=args.lowest_level,
            chunk_kinds=kinds,
        )
    )
    supervised.report(dates=asdict(summary))
    return 0


def _cmd_extract_entities(args: argparse.Namespace) -> int:
    _conc = _resolve_concurrency(args, "entity_extraction")
    _chunk_kind = (
        "fulltext"
        if _resolve_bool_opt(args, "from_fulltext", "extraction",
                             "from_fulltext", False)
        else "summary"
    )

    if getattr(args, "report_candidate_distances", False):
        from backend.app.services.db_entity_extract import (
            report_candidate_distances,
        )

        asyncio.run(report_candidate_distances(chunk_kind=_chunk_kind))
        return 0

    _rounds = int(_resolve_extraction_opt(
        args, "validation_rounds", "validation_rounds", 2))
    _validate = getattr(args, "validate_entities", False)
    _concepts = bool(_resolve_extraction_opt(
        args, "concept_pass", "concept_pass", True))
    _l2 = _resolve_extraction_opt(
        args, "max_candidate_l2", "max_candidate_l2", None)
    _menu_filter = not getattr(args, "no_menu_filter", False) and bool(
        _extraction_cfg().get("filter_candidate_menu", True))
    _allow = frozenset(
        s.strip().lower()
        for s in (_extraction_cfg().get("menu_filter_allowlist") or [])
        if isinstance(s, str) and s.strip()
    )

    print(f"[extract-entities] concurrency = {_conc}")
    if _validate:
        print(f"[extract-entities] entity review ON, up to {_rounds} round(s)")
    if _concepts:
        print("[extract-entities] concept pass ON (one extra call per chunk)")
    from backend.app.services.db_entity_extract import (
        extract_entities,
        extract_entities_streamed,
    )

    # Batch-streamed when a positive batch size resolves, single-shot otherwise.
    # Streaming commits each batch, so a kill or a cost-cap trip keeps the work
    # already paid for and a re-run resumes from the graph itself.
    _batch = int(_resolve_extraction_opt(args, "batch_size", "batch_size", 0) or 0)
    _runner = extract_entities_streamed if _batch > 0 else extract_entities
    _batch_kw = {"batch_size": _batch} if _batch > 0 else {}

    async def _extract_then_classify() -> None:
        extracted = await _runner(
            **_batch_kw,
            scope_document_iri=args.scope_iri,
            limit=args.limit,
            candidate_classes_per_chunk=args.candidate_classes,
            concurrency=_conc,
            max_cost_usd=args.max_cost_usd,
            chunk_kind=_chunk_kind,
            extract_relationships=not getattr(args, "no_relationships", False),
            verify_relationships=not getattr(
                args, "no_verify_relationships", False),
            rescue_relationships=getattr(
                args, "rescue_relationships", False),
            relationship_gap_pass=not getattr(
                args, "no_relationship_gap_pass", False),
            relationship_orphan_check=not getattr(
                args, "no_relationship_orphan_check", False),
            entity_identity=getattr(args, "entity_identity", "name"),
            validate_entities=_validate,
            validation_rounds=_rounds,
            concept_pass=_concepts,
            concept_class_roots=tuple(
                _extraction_cfg().get("concept_class_roots") or ()),
            recovery_pool=int(_resolve_extraction_opt(
                args, "recovery_pool", "recovery_pool", 400)),
            filter_candidate_menu=_menu_filter,
            max_candidate_l2=float(_l2) if _l2 is not None else None,
            menu_filter_allowlist=_allow or None,
            menu_ancestor_closure=not getattr(args, "no_ancestor_closure", False),
            pinned_class_labels=tuple(
                _extraction_cfg().get("pinned_class_labels") or ()),
            embed_relationships=not getattr(
                args, "no_embed_relationships", False),
            orphan_batch_size=int(_resolve_extraction_opt(
                args, "orphan_batch_size", "orphan_batch_size", 8)),
        )
        supervised.report(entities=asdict(extracted))
        if _concepts:
            from backend.app.services.concept_areas import retype_entities_by_term
            from backend.app.services.concept_kinds import classify_concept_kinds
            from backend.app.services.llm_router import LLMRouter

            await retype_entities_by_term(_concept_roots_from_config())
            # Fails soft: extraction is already saved, and an entity with no
            # verdict stays a concept. `classify-concepts` picks up the rest.
            try:
                await classify_concept_kinds(LLMRouter(), _concept_roots_from_config())
            except Exception as exc:
                print(f"[concept-kinds] skipped: {type(exc).__name__}: {exc}")
        # Standing corpus evaluation after every build (database queries only).
        # Fails soft: extraction is already saved.
        try:
            # `ingest` uploads once, for the finished graph.
            _print_corpus_eval(await _run_corpus_eval(), upload=not supervised.running())
        except Exception as exc:
            print(f"[eval-corpus] skipped: {type(exc).__name__}: {exc}")

    _sd = getattr(args, "structured_data", None)
    if _sd is not None:
        # Fail before the paid extraction when the folder is wrong.
        from backend.app.services.structured.prune_expand_hook import check_folder

        check_folder(Path(_sd), getattr(args, "structured_limit", None),
                     when="and load after entity extraction",
                     tables=getattr(args, "structured_table", None))

    async def _structured() -> None:
        from backend.app.services.structured.graph_hook import run_structured_load
        from backend.app.services.structured.prune_expand_hook import resolve_concurrency

        profile, loaded = await run_structured_load(
            Path(_sd),
            limit=getattr(args, "structured_limit", None),
            tables=getattr(args, "structured_table", None),
            concurrency=resolve_concurrency(getattr(args, "table_profile_concurrency", None),
                                            get_settings_app_config()),
            refresh=getattr(args, "refresh_table_metadata", False),
        )
        supervised.report(tables={**profile, "loaded": loaded.loaded, "unchanged": loaded.unchanged,
                                  "not_loaded": loaded.failed})

    async def _all() -> None:
        if not getattr(args, "structured_only", False):
            await _extract_then_classify()
        if _sd is not None:
            await _structured()

    if getattr(args, "structured_only", False) and _sd is None:
        print("[extract-entities] --structured-only needs --structured-data DIR")
        return 2
    asyncio.run(_all())
    return 0


def _cmd_table_metadata_export(args: argparse.Namespace) -> int:
    from backend.app.services.structured.review import export_tables

    written, missing = asyncio.run(export_tables(args.output_dir, args.table))
    for p in written:
        print(f"[table-metadata-export] wrote {p}")
    for n in missing:
        print(f"[table-metadata-export] not loaded: {n}")
    if not written and not missing:
        print("[table-metadata-export] no structured tables are loaded "
              "(extract-entities --structured-data DIR)")
    return 1 if missing else 0


def _cmd_table_metadata_import(args: argparse.Namespace) -> int:
    from backend.app.services.structured.cache import MetadataCache
    from backend.app.services.structured.review import import_markdown

    async def go():
        embed = None
        if not args.dry_run:
            from backend.app.db.embedding_guard import ensure_embedding_model
            from backend.app.services.embeddings import Embedder

            embedder = Embedder()
            await ensure_embedding_model(embedder)
            embed = embedder.embed
        return await import_markdown(args.paths, dry_run=args.dry_run, embed=embed,
                                     cache=MetadataCache(), link_entities=not args.no_entity_links)

    reports = asyncio.run(go())
    bad = 0
    for r in reports:
        name = r.table or r.path.name
        if r.diff:
            print(r.diff, end="" if r.diff.endswith("\n") else "\n")
        if r.errors:
            bad += 1
            print(f"[table-metadata-import] {name}: NOT applied -- {len(r.errors)} error(s):")
            for e in r.errors:
                print(f"    {e}")
        elif not r.changed:
            print(f"[table-metadata-import] {name}: no changes")
        elif r.applied:
            print(f"[table-metadata-import] {name}: applied; edges rebuilt "
                  f"({r.class_edges} class, {r.entity_edges} entity); cache marked edited")
        else:
            print(f"[table-metadata-import] {name}: valid (dry run, nothing changed)")
    if not reports:
        print("[table-metadata-import] no .md files found")
        return 2
    return 1 if bad else 0


def _print_verification(table: str, v: dict) -> None:
    print(f"[table-metadata-refine] {table}: verified -- {len(v['columns_fixed'])} column(s) "
          f"corrected, {len(v['ok'])} ok, {len(v['text_fixed'])} re-described, "
          f"{len(v['query_fixed'])} query fixed, {len(v['dropped'])} dropped, "
          f"{len(v.get('renamed') or [])} renamed, {len(v.get('added') or [])} added, "
          f"{len(v['unverified'])} still pending a verdict"
          + (" (only the items pending from an earlier run)" if v.get("only_pending") else ""))
    for r in v.get("rejected_verdicts") or []:
        print(f"    verdict {r['verdict']!r} not allowed for {r['id']} (allowed: {', '.join(r['allowed'])}); asked again")
    for c in v["columns_fixed"]:
        print(f"    column {c['column']}: {c['problem']}")
    for t in v["text_fixed"]:
        print(f"    re-described {t['id']}: {t['reason']}")
    for q in v["query_fixed"]:
        print(f"    query fixed {q['id']}: {q['reason']}")
    for r in v.get("renamed") or []:
        print(f"    renamed {r['from']} -> {r['to']}")
    for a in v.get("added") or []:
        print(f"    added {a['id']} (from {a['from']}): {a['reason']}")
    for a in v.get("add_failed") or []:
        print(f"    add from {a['from']} failed: {a['error']}")
    for d in v["dropped"]:
        print(f"    dropped {d['section']}/{d['id']}: {d['reason']}"
              + (f" (fix failed: {d['fix_error']})" if d.get("fix_error") else ""))


def _cmd_table_ontology_update(args: argparse.Namespace) -> int:
    from backend.app.core.config import get_settings
    from backend.app.services.structured.concepts import (
        apply_class_proposals,
        check_agreement,
    )
    from backend.app.services.structured.refine import refine_registered

    onto = (get_settings().app_config or {}).get("ontology") or {}
    base_iri = onto.get("default_base_iri") or "https://veerla-ramrao.ai/ontology/merged#"

    async def go():
        rep = await apply_class_proposals(args.input, output_root=args.output_dir, base_iri=base_iri,
                                          parent_iri=onto.get("default_parent_iri"),
                                          import_db=not args.no_import)
        if args.no_import:
            return rep
        from backend.app.db.embedding_guard import ensure_embedding_model
        from backend.app.services.embeddings import Embedder
        from backend.app.services.structured.cache import MetadataCache

        embedder = Embedder()
        await ensure_embedding_model(embedder)
        # relink = no LLM: concepts resolve to the imported IRIs, edges are rebuilt
        rep["relinked"] = await refine_registered(None, relink=True, cache=MetadataCache(),
                                                  embed=embedder.embed)
        rep["agreement"] = await check_agreement(Path(rep["version_dir"]) / "merged.owl")
        return rep

    rep = asyncio.run(go())
    if args.json:
        print(json.dumps(rep, indent=2, default=str))
    supervised.report(folder=rep["version_dir"], proposals=rep["proposals"], created=len(rep["created"]))
    print(f"[table-ontology-update] {rep['proposals']} proposal(s), {len(rep['created'])} new class(es) "
          f"-> {rep['version_dir']}")
    ag = rep.get("agreement")
    if ag:
        print(f"[table-ontology-update] catalog/DB/OWL agreement: {'OK' if ag['ok'] else 'MISMATCH'} "
              f"({ag['checked']} class refs; {len(ag['missing_in_db'])} missing in DB, "
              f"{len(ag['missing_in_owl'])} missing in OWL)")
        return 0 if ag["ok"] else 1
    return 0


def _cmd_table_metadata_refine(args: argparse.Namespace) -> int:
    from backend.app.services.llm_router import LLMRouter
    from backend.app.services.structured.cache import MetadataCache
    from backend.app.services.structured.refine import refine_registered

    async def go():
        embed = None
        if not args.relink:
            # a relink makes NO model or embedding call: the metadata node keeps
            # its stored vector (refresh it with a later non-relink run)
            from backend.app.db.embedding_guard import ensure_embedding_model
            from backend.app.services.embeddings import Embedder

            embedder = Embedder()
            await ensure_embedding_model(embedder)
            embed = embedder.embed
        router = LLMRouter()        # a relink only reads its config (no calls)
        reports = await refine_registered(router, tables=args.table, refresh=args.refresh,
                                          relink=args.relink,
                                          verify=False if args.no_verify else None,
                                          reverify=args.reverify,
                                          cache=MetadataCache(), embed=embed,
                                          link_entities=not args.no_entity_links)
        return reports, router

    reports, router = asyncio.run(go())
    if args.json:
        print(json.dumps(reports, indent=2, default=str))
    for r in reports:
        if "error" in r:
            print(f"[table-metadata-refine] {r['table']}: FAILED -- {r['error']}")
            continue
        if r.get("relinked"):
            t = r.get("test_status") or {}
            print(f"[table-metadata-refine] {r['table']}: "
                  f"{'migrated to the verified catalog' if r.get('migrated') else 'relinked'} (no LLM call)"
                  + (f" -- {t.get('passed', 0)} selectable, {t.get('failed', 0)} failed, "
                     f"{t.get('not_exercised', 0)} not exercised" if t else ""))
            continue
        if r.get("verified"):
            _print_verification(r["table"], r["verified"])
        if r.get("verified_only"):
            continue
        print(f"[table-metadata-refine] {r['table']}: measures {', '.join(r['measures']) or 'none'}; "
              f"repaired {len(r['repaired'])}, dropped {len(r['dropped'])}, "
              f"typical questions {r['questions']}")
        t = r.get("test_status") or {}
        if t:
            print(f"    stored queries: {t.get('passed', 0)} selectable, {t.get('failed', 0)} failed, "
                  f"{t.get('not_exercised', 0)} not exercised (not offered to retrieval)")
        for d in r["dropped"]:
            print(f"    dropped {d['section']}/{d['id']}: {d['error']}")
        for m in r["rejected_measures"]:
            print(f"    measure rejected {m['measure']}: {m['error']}")
        for mid in r.get("failed_measures") or []:
            print(f"    measure unresolved after repair (kept in failed_measures, not selectable): {mid}")
        for mid, notes in (r.get("review") or {}).items():
            for n in notes:
                print(f"    review {mid}: {n}")
    try:
        print(f"[table-metadata-refine] LLM cost ${router.total_cost_usd:.4f}")
    except Exception:
        pass
    return 1 if any("error" in r for r in reports) else 0


def _cmd_table_query(args: argparse.Namespace) -> int:
    from backend.app.services.structured import query_runner as qrun
    from backend.app.services.structured.query_builder import QuerySpecError
    from backend.app.services.structured.sql_guard import SqlGuardError

    try:
        params = qrun.parse_param_args(args.param)
        spec = None
        if args.spec is not None:
            spec = json.loads(args.spec.read_text(encoding="utf-8"))
        if args.sql_only:
            qr = asyncio.run(qrun.prepare(args.table, query_id=args.query_id, spec=spec))
        else:
            qr = asyncio.run(qrun.run(args.table, params, query_id=args.query_id, spec=spec,
                                      max_rows=args.max_rows))
    except (qrun.QueryRunError, QuerySpecError, SqlGuardError, json.JSONDecodeError, OSError) as exc:
        print(f"[table-query] {exc}")
        return 2
    res = qr.result
    if args.json:
        print(json.dumps({"table": qr.table, "query_id": qr.query_id, "sql": qr.built.sql,
                          "params": qr.built.params, **({} if res is None else {
                              "bound": res.params, "columns": res.columns, "rows": res.rows,
                              "row_count": res.row_count, "truncated": res.truncated,
                              "total_rows": res.total_rows, "error": res.error,
                              "seconds": res.seconds})}, indent=2, default=str))
        return 1 if res is not None and res.error else 0
    print(f"[table-query] {qr.table}" + (f" / {qr.query_id}" if qr.query_id else " / spec"))
    print("  params: " + (", ".join(f"{p['name']} ({p['type']}, {p['column'] or '-'})"
                                    for p in qr.built.params) or "none"))
    print("  sql:    " + qr.built.sql)
    if res is None:
        return 0
    if res.error:
        print(f"  error:  {res.error}")
        return 1
    print(f"  bound:  {res.params}  ({res.seconds}s)")
    print(res.as_markdown())
    return 0


def get_settings_app_config() -> dict:
    from backend.app.core.config import get_settings

    return get_settings().app_config


def _cmd_classify_concepts(args: argparse.Namespace) -> int:
    from backend.app.services.concept_areas import retype_entities_by_term
    from backend.app.services.concept_kinds import classify_concept_kinds
    from backend.app.services.llm_router import LLMRouter

    asyncio.run(retype_entities_by_term(_concept_roots_from_config(), dry_run=args.dry_run))
    stats = asyncio.run(classify_concept_kinds(
        LLMRouter(), _concept_roots_from_config(),
        limit=args.limit, recheck=args.recheck, dry_run=args.dry_run,
    ))
    for name in sorted(stats["named_sample"])[:args.show]:
        print(f"  named: {name}")
    return 0


def _cmd_enrich_geo(args: argparse.Namespace) -> int:
    from backend.app.core.config import get_settings
    from backend.app.services.db_geo_enrich import (
        DEFAULT_GEO_CLASS_LABELS,
        enrich_geography,
    )

    labels = tuple(
        args.class_labels
        or (get_settings().app_config.get("geo_enrichment", {}) or {}).get(
            "class_labels")
        or DEFAULT_GEO_CLASS_LABELS
    )
    _geo_cfg = (get_settings().app_config.get("geo_enrichment", {}) or {})
    summary = asyncio.run(
        enrich_geography(
            class_labels=labels,
            batch_size=int(_geo_cfg.get("batch_size") or 15),
            max_containers=int(_geo_cfg.get("max_containers") or 60),
            dry_run=args.dry_run,
            limit=args.limit,
            verbose=True,
            ontology_only=args.ontology_only,
        )
    )
    supervised.report(places=vars(summary))
    print(
        f"[enrich-geo] ontology: matched={summary.ontology_matched} "
        f"containers={summary.ontology_nodes} edges={summary.ontology_edges} "
        f"embedding_cost=${summary.embedding_cost_usd:.5f}"
    )
    print(
        f"[enrich-geo] places={summary.place_entities} "
        f"batches={summary.batches} created={summary.edges_created} "
        f"already_present={summary.edges_existing} "
        f"unresolved={summary.unresolved} "
        f"rejected_by_level={summary.rejected_by_level} "
        f"cost=${summary.cost_usd:.4f}"
    )
    for t in summary.samples:
        print(f"  {t}")
    if summary.unresolved:
        print(
            f"[enrich-geo] {summary.unresolved} containment(s) named a place "
            f"that is not an entity and were skipped -- the model never adds "
            f"a node."
        )
    # Places and containment edges changed: standing corpus evaluation (free).
    if not args.dry_run:
        # the enrichment's asyncio.run loop is dead; its cached engine holds
        # connections bound to it ("attached to a different loop")
        from backend.app.db.engine import reset_engine_cache

        reset_engine_cache()
        try:
            _print_corpus_eval(asyncio.run(_run_corpus_eval()), upload=not supervised.running())
        except Exception as exc:
            print(f"[eval-corpus] skipped: {type(exc).__name__}: {exc}")
    return 0


def _cmd_embed_relationships(args: argparse.Namespace) -> int:
    from backend.app.services.db_relationship_embed import embed_relationships

    summary = asyncio.run(
        embed_relationships(
            only_missing=args.only_missing,
            limit=args.limit,
            dry_run=args.dry_run,
            verbose=True,
        )
    )
    supervised.report(embedded=asdict(summary))
    print(
        f"[embed-relationships] considered={summary.considered} "
        f"embedded={summary.embedded} "
        f"skipped_no_text={summary.skipped_no_text} "
        f"cost=${summary.cost_usd:.4f}"
    )
    if args.dry_run:
        for t in summary.samples:
            print(f"  sample: {t[:160]}")
    return 0


def _cmd_relink_artifact_entities(args: argparse.Namespace) -> int:
    from backend.app.services.db_artifact_gen import relink_artifact_entities
    asyncio.run(relink_artifact_entities(dry_run=args.dry_run))
    return 0


def _cmd_generate_artifacts(args: argparse.Namespace) -> int:
    _conc = _resolve_concurrency(args, "artifact_generation")
    print(f"[generate-artifacts] concurrency = {_conc}")
    from backend.app.db.engine import reset_engine_cache
    from backend.app.services.db_artifact_gen import (
        generate_document_summaries,
        generate_per_chunk_artifacts,
        generate_per_chunk_artifacts_streamed,
    )

    types_requested = tuple(args.type) if args.type else (
        "Claim", "Finding", "Observation", "Event", "Summary"
    )
    per_chunk = tuple(
        t for t in types_requested
        if t in ("Claim", "Finding", "Observation", "Event")
    )
    do_summary = "Summary" in types_requested
    do_insight = "Insight" in types_requested
    do_recommendation = "Recommendation" in types_requested

    use_entities = not args.no_entities
    if per_chunk:
        # Batch-streamed when a positive batch size resolves, single-shot
        # otherwise. Each batch commits, so a re-run resumes from the graph.
        _batch = args.batch_size
        if _batch is None:
            _batch = _config_block("artifact_generation").get("batch_size") or 0
        _batch = int(_batch)
        _runner = (generate_per_chunk_artifacts_streamed if _batch > 0
                   else generate_per_chunk_artifacts)
        _batch_kw = {"batch_size": _batch} if _batch > 0 else {}
        made = asyncio.run(
            _runner(
                **_batch_kw,
                scope_document_iri=args.scope_iri,
                limit=args.limit,
                types=per_chunk,
                concurrency=_conc,
                max_cost_usd=args.max_cost_usd,
                use_entities=use_entities,
                chunk_kind=_resolve_chunk_kind_following_extraction(args),
            )
        )
        supervised.report(artifacts=asdict(made))
        # The above asyncio.run's loop is now dead; drop the cached
        # engine so the next call builds fresh against its own loop.
        reset_engine_cache()

    if do_summary:
        asyncio.run(
            generate_document_summaries(
                scope_document_iri=args.scope_iri,
                limit=args.limit,
                concurrency=_conc,
                max_cost_usd=args.max_cost_usd,
            )
        )
        reset_engine_cache()

    if do_insight:
        from backend.app.services.db_insight_gen import generate_insights
        asyncio.run(
            generate_insights(
                min_claims_per_class=args.min_claims_per_class,
                limit=args.limit,
                concurrency=_conc,
                max_cost_usd=args.max_cost_usd,
            )
        )
        reset_engine_cache()

    if do_recommendation:
        from backend.app.services.db_recommendation_gen import generate_recommendations
        asyncio.run(
            generate_recommendations(
                top_insights=args.top_insights,
                max_cost_usd=args.max_cost_usd,
                theme_label=args.theme_label,
            )
        )
        reset_engine_cache()

    if getattr(args, "rollup", False):
        from backend.app.services.db_artifact_rollup import (
            ALL_ROLLUP_TYPES,
            generate_rollups,
        )
        # A prior stage's asyncio.run loop is now dead; rebuild the engine fresh.
        reset_engine_cache()
        from backend.app.core.config import get_settings
        rollup_types = tuple(args.rollup_type) if args.rollup_type else ALL_ROLLUP_TYPES
        _cfg_eval = int(
            get_settings().app_config.get("summarization", {}).get("rollup_eval_rounds", 2)
        )
        _eval_rounds = (
            args.rollup_eval_rounds if args.rollup_eval_rounds is not None else _cfg_eval
        )
        asyncio.run(
            generate_rollups(
                types=rollup_types,
                layers=args.rollup_layers,
                threshold=args.rollup_threshold,
                min_cluster=args.rollup_min_cluster,
                max_neighbors=args.rollup_max_neighbors,
                concurrency=_conc,
                max_cost_usd=args.max_cost_usd,
                scope_document_iri=args.scope_iri,
                eval_rounds=_eval_rounds,
                verbose=True,
            )
        )

    # The pipeline runs enrich-time BEFORE generate-artifacts, so the artifacts
    # made here have no time edges yet. Copy them from their source chunks.
    from backend.app.services.db_temporal_enrich import propagate_time_to_artifacts

    reset_engine_cache()
    asyncio.run(propagate_time_to_artifacts())
    return 0


def _cmd_regenerate_stale_artifacts(args: argparse.Namespace) -> int:
    _conc = _resolve_concurrency(args, "artifact_generation")
    print(f"[regenerate-stale-artifacts] concurrency = {_conc}")
    from backend.app.services.db_artifact_gen import regenerate_stale_artifacts

    result = asyncio.run(
        regenerate_stale_artifacts(
            dry_run=args.dry_run,
            max_cost_usd=args.max_cost_usd,
            concurrency=_conc,
            retire=args.retire,
        )
    )
    _print_json(result)
    return 0


def _cmd_mine_aliases(args: argparse.Namespace) -> int:
    from backend.app.services.alias_judge import (
        AliasJudgeIncompleteError,
        AliasJudgeNotConfiguredError,
    )
    from backend.app.services.alias_mining import mine_aliases

    try:
        summary = asyncio.run(
            mine_aliases(
                dry_run=args.dry_run,
                limit=args.limit,
                min_occurrences=args.min_occurrences,
                verbose=args.verbose,
                judge=args.judge,
            )
        )
    except (AliasJudgeIncompleteError, AliasJudgeNotConfiguredError) as exc:
        print(f"[mine-aliases] ERROR: {exc}", file=sys.stderr)
        return 1

    supervised.report(aliases={k: getattr(summary, k) for k in (
        "chunks_scanned", "classes_scanned", "pairs_mined", "pairs_found", "pairs_written")})
    print("=" * 72)
    print("MINE-ALIASES" + ("  (DRY RUN -- nothing written)" if args.dry_run else ""))
    print("=" * 72)
    print(f"chunks scanned:   {summary.chunks_scanned:,}")
    print(f"classes scanned:  {summary.classes_scanned:,}")
    j = summary.judge
    if j is not None and j.enabled:
        print(f"pairs mined:      {summary.pairs_mined:,}")
        route = f", {j.hosting}" if j.hosting else ""
        print(f"judge ({j.model}{route}): {j.judged_new:,} new verdict(s), {j.cached:,} cached, "
              f"{j.exempt:,} exempt (ontology), ${j.cost_usd:.4f}")
        print(f"    rejected      {j.rejected:,}")
        if j.unjudged:
            print(f"    unjudged      {j.unjudged:,} (dry run: no LLM calls; listed below as mined)")
    elif not args.judge:
        print("judge:            SKIPPED (--no-judge) -- pairs are unverified")
    print(f"pairs found:      {summary.pairs_found:,}")
    if summary.by_kind:
        for kind, n in sorted(summary.by_kind.items(), key=lambda kv: -kv[1]):
            print(f"    {kind:<16} {n:,}")
    if not args.dry_run:
        print(f"pairs written:    {summary.pairs_written:,}")
        if summary.pairs_pruned:
            print(f"pairs pruned:     {summary.pairs_pruned:,} (no longer qualify)")
    print(f"wall:             {summary.wall_seconds:.1f}s")

    if summary.samples:
        print()
        print(f"top {min(args.show, len(summary.samples))} pair(s):")
        for p in summary.samples[: args.show]:
            print(
                f"  {p.surface_a:<28} <-> {p.surface_b:<28} "
                f"{p.evidence_kind:<14} x{p.occurrences}"
            )
    else:
        # Silence here is a finding, not a success -- retrieval will behave
        # exactly as before, so say so rather than letting it read as "done".
        print()
        print(
            "No pairs found. Retrieval will behave exactly as it does today.\n"
            "Check that the corpus actually appositions its synonyms, e.g.\n"
            "  SELECT text FROM graphrag.chunks WHERE text ILIKE '%(tirzepatide)%' LIMIT 3;"
        )

    if j is not None and j.rejected_samples:
        print()
        print(f"rejected by the judge (first {min(args.show, len(j.rejected_samples))}):")
        for a, b in j.rejected_samples[: args.show]:
            print(f"  {a:<28} <-> {b}")

    if args.dry_run and summary.pairs_found:
        print()
        print("Re-run without --dry-run to write these pairs.")
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    import json as _json

    from backend.app.services.retrieval import retrieve_and_answer

    # Accept the hyphenated spelling (artifact-only) as an alias for the
    # canonical underscore mode name used throughout the code.
    args.mode = args.mode.replace("-", "_")

    result = asyncio.run(
        retrieve_and_answer(
            args.question,
            mode=args.mode,
            top_k=args.top_k,
            hops=args.hops,
            max_cost_usd=args.max_cost_usd,
            decompose=not args.no_decompose,
            max_probes=args.max_probes,
            rerank=True if getattr(args, "rerank", False) else None,
            concepts=False if getattr(args, "no_concepts", False) else None,
            verbose=args.verbose,
            multi_round=getattr(args, "multi_round", True),
            persist=getattr(args, "persist", True),
            use_structured_data=getattr(args, "use_structured_data", None),
        )
    )

    if args.json:
        envelope = {
            "answer": result.answer,
            "mode": result.mode,
            "resolved_query": result.resolved_query,
            "evidence": result.evidence,
            "retrieval_run_id": str(result.retrieval_run_id) if result.retrieval_run_id else None,
            "saved": result.saved,
            "save_problem": result.save_problem,
            "parsed": result.parsed,
            "cost_usd": result.cost_usd,
            "wall_seconds": result.wall_seconds,
            "graph_version": result.graph_version,
            # Citations the synthesis emitted that resolved to nothing and
            # were stripped. Empty is the expected state; anything here is
            # a traceability regression worth investigating.
            "invalid_citations": result.invalid_citations,
        }
        print(_json.dumps(envelope, indent=2, default=str))
        return 0

    # Human-readable text output.
    print("=" * 72)
    print(f"MODE:     {result.mode}")
    print(f"QUERY:    {result.resolved_query}")
    print(f"COST:     ${result.cost_usd:.4f}   wall: {result.wall_seconds:.1f}s")
    print(
        f"RUN_ID:   {result.retrieval_run_id}"
        if result.retrieval_run_id
        else f"RUN_ID:   ({result.save_problem or 'not persisted -- --no-persist'})"
    )
    print("=" * 72)

    if result.answer:
        print("ANSWER:")
        print(result.answer)
        print()
    print(f"EVIDENCE ({len(result.evidence)} items):")
    for ev in result.evidence[:15]:
        kind = ev["kind"]
        line = f"  [{ev['rank']:>2}] [{kind}] {ev['iri']}  (score={ev['score']:.4f})"
        if kind == "chunk":
            line += f"\n        doc: {ev['document_title']}"
            snip = (ev["text"] or "").replace("\n", " ")[:140]
            line += f"\n        > {snip}"
        elif kind == "artifact":
            snip = (ev["text"] or "").replace("\n", " ")[:140]
            line += f"\n        ({ev['artifact_type']}) {snip}"
        elif kind == "sql_result":
            line += (f"\n        table: {ev.get('table')}  query: {ev.get('query_id') or '(new SQL)'}"
                     f"  rows: {ev.get('row_count')}"
                     + (f" of {ev.get('total_rows') or 'more'} (capped)" if ev.get("truncated") else ""))
            line += "\n        sql: " + " ".join((ev.get("sql") or "").split())[:200]
        elif kind == "table_metadata":
            line += f"\n        table: {ev.get('table')}  (metadata: description, columns, measured ranges)"
        print(line)
    # A listing is returned in full, not only through the written answer.
    for ev in result.evidence:
        if ev.get("kind") == "sql_result" and ev.get("listing") and ev.get("rows"):
            print()
            print(f"DATA: table {ev.get('table')} -- {ev.get('row_count')} row(s)"
                  + (f" of {ev.get('total_rows') or 'more'} (capped)" if ev.get("truncated") else ""))
            cols = ev.get("columns") or []
            print("| " + " | ".join(cols) + " |")
            print("|" + "---|" * len(cols))
            for r in ev["rows"]:
                print("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return 0


def _cmd_evaluate_queries(args: argparse.Namespace) -> int:
    _conc = _resolve_concurrency(args, "evaluation")
    print(f"[evaluate-queries] concurrency = {_conc}")
    from backend.app.services.eval_judge import evaluate_questions

    # Accept the hyphenated spelling (artifact-only) as an alias for the
    # canonical underscore mode name used throughout the code.
    args.mode = args.mode.replace("-", "_")

    asyncio.run(
        evaluate_questions(
            questions_path=args.questions,
            mode=args.mode,
            runs_per_question=args.runs_per_question,
            judge_model=args.judge_model,
            use_structured_data=args.use_structured_data,
            output_json=args.output,
            output_md=args.output_md,
            max_cost_usd=args.max_cost_usd,
            query_max_cost_usd=args.query_max_cost_usd,
            concurrency=_conc,
            verbose=args.verbose,
        )
    )
    return 0


def _cmd_conversation_setup(args: argparse.Namespace) -> int:
    from backend.app.services.conversation_store import setup_conversations

    try:
        copied = asyncio.run(setup_conversations())
    except ValueError as exc:
        print(f"{exc}. Add it to .env, for example: "
              "postgresql://USER:PASSWORD@localhost:5432/yegi_conversations")
        return 1
    print("Conversations have their own database. Copied: "
          + (", ".join(f"{n} {t}" for t, n in copied.items()) or "nothing"))
    return 0


def _cmd_conversation_start(args: argparse.Namespace) -> int:
    import json as _json

    from backend.app.services.db_conversation import start_conversation

    result = asyncio.run(start_conversation(title=args.title))
    if args.json:
        print(_json.dumps(result, indent=2))
    else:
        print(f"iri: {result['iri']}")
        if result.get("title"):
            print(f"title: {result['title']}")
    return 0


def _cmd_conversation_turn(args: argparse.Namespace) -> int:
    import json as _json

    from backend.app.services.db_conversation import add_turn

    # Accept the hyphenated spelling (artifact-only) as an alias for the
    # canonical underscore mode name used throughout the code.
    args.mode = args.mode.replace("-", "_")

    result = asyncio.run(
        add_turn(
            conversation_iri=args.conv,
            question=args.question,
            mode=args.mode,
            top_k=args.top_k,
            hops=args.hops,
            max_cost_usd=args.max_cost_usd,
            decompose=not args.no_decompose,
            max_probes=args.max_probes,
            rerank=True if getattr(args, "rerank", False) else None,
            concepts=False if getattr(args, "no_concepts", False) else None,
            use_structured_data=getattr(args, "use_structured_data", None),
            history_window=args.history_window,
            verbose=args.verbose,
        )
    )
    if args.json:
        print(_json.dumps(result, indent=2, default=str))
        return 0
    print("=" * 72)
    print(f"TURN:     {result['turn_index']}")
    print(f"MODE:     {result['mode']}")
    print(f"ASKED:    {result['user_question']}")
    if result["follow_up_resolved"]:
        print(f"RESOLVED: {result['resolved_question']}")
    print(f"COST:     ${result['cost_usd']:.4f}   wall: {result['wall_seconds']:.1f}s")
    print(f"RUN_ID:   {result['retrieval_run_id']}")
    if result["save_problem"]:
        print(f"NOT SAVED: {result['save_problem']}")
    print("=" * 72)
    if result.get("answer"):
        print("ANSWER:")
        print(result["answer"])
    return 0


def _cmd_conversation_show(args: argparse.Namespace) -> int:
    import json as _json

    from backend.app.services.db_conversation import replay_conversation

    result = asyncio.run(replay_conversation(conversation_iri=args.conv))
    if args.json:
        print(_json.dumps(result, indent=2, default=str))
        return 0
    print("=" * 72)
    print(f"CONVERSATION: {result['iri']}")
    if result.get("title"):
        print(f"TITLE:        {result['title']}")
    print(f"TURNS:        {result['turn_count']}")
    print(f"STARTED:      {result['created_at']}")
    print("=" * 72)
    for t in result["turns"]:
        print()
        print(f"  --- turn {t['turn_index']} ({t['mode']}) ---")
        print(f"  ASKED:    {t['user_question']}")
        if t["follow_up_resolved"]:
            print(f"  RESOLVED: {t['resolved_question']}")
        ans = (t["answer"] or "").strip()
        if ans:
            print(f"  ANSWER:   {ans}")
    return 0


# ---------------------------------------------------------------------------
# Phase 3: Render lifecycle handlers
# ---------------------------------------------------------------------------


_RENDER_PHASE3_SERVICES = ("backend", "frontend")


def _iso_minutes_ago(spec: str) -> str:
    """Parse '30m' / '2h' / '24h' / '7d' into an RFC3339 timestamp in UTC."""
    import datetime as _dt
    import re

    m = re.fullmatch(r"\s*(\d+)\s*([mhd])\s*", spec)
    if not m:
        raise SystemExit(f"--since must look like '30m' / '2h' / '7d', got {spec!r}")
    n, unit = int(m.group(1)), m.group(2)
    delta = {
        "m": _dt.timedelta(minutes=n),
        "h": _dt.timedelta(hours=n),
        "d": _dt.timedelta(days=n),
    }[unit]
    return (
        _dt.datetime.now(_dt.UTC) - delta
    ).strftime("%Y-%m-%dT%H:%M:%SZ")


def _print_json(obj: object) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _cmd_render_bootstrap(args: argparse.Namespace) -> int:
    from backend.app.services.render_client import RenderClient

    async def _run() -> list[dict]:
        client = RenderClient()
        return await client.list_owners()

    try:
        owners = asyncio.run(_run())
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1
    if args.json:
        _print_json(owners)
        return 0
    print("Render owners visible to this API key:\n")
    print(f"{'OWNER ID':<24} {'TYPE':<10} NAME")
    print("-" * 72)
    for o in owners:
        print(
            f"{o.get('id', ''):<24} {o.get('type', 'unknown'):<10} "
            f"{o.get('name', '?')}"
        )
    print("\nAdd the desired ID to .env as RENDER_OWNER_ID.")
    return 0


def _git_remote_url() -> str:
    """Read the 'origin' remote, normalize to https://github.com/.../foo."""
    import subprocess
    out = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if out.startswith("git@github.com:"):
        out = "https://github.com/" + out[len("git@github.com:"):]
    return out.removesuffix(".git")


def _git_current_branch() -> str:
    import subprocess
    return subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def _read_env_file(path: str = ".env") -> dict[str, str]:
    """Minimal .env parser. Ignores comments + blank lines. Strips
    surrounding quotes from values. Doesn't expand variable references."""
    from pathlib import Path
    out: dict[str, str] = {}
    p = Path(path)
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        out[k.strip()] = v
    return out


# LLM modes render-init can deploy -> (models preset the image loads, or None
# for the default models.example.yaml; provider keys the mode needs; optional
# extra keys pushed when present). The image ships only the *.example.yaml
# presets, so a non-default mode is selected with MODELS_CONFIG_PATH.
_RENDER_MODES: dict[str, tuple[str | None, tuple[str, ...], tuple[str, ...]]] = {
    "openai": (None, ("OPENAI_API_KEY",), ()),  # the default preset = models.openai.example.yaml
    "groq-openai": ("config/models.groq.example.yaml", ("OPENAI_API_KEY",), ("GROQ_API_KEY",)),
    "anthropic": ("config/models.anthropic.example.yaml", ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"), ()),
    # Q&A runs on serverless DeepSeek / Qwen embeddings: no GPU, no OpenAI key.
    "deepinfra": ("config/models.deepinfra.example.yaml", ("DEEPINFRA_API_KEY",), ()),
}


def _tracked_llm_mode(repo_root) -> str | None:
    """The last `llm-mode` the build tracker recorded (select_llm_mode.py)."""
    import json

    path = repo_root / ".build" / "state.jsonl"
    mode = None
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("step") == "llm-mode":
                mode = (row.get("details") or {}).get("mode")
    return mode


# The server's database: the same address publish-to-server writes to. Never
# .env's DATABASE_URL, which in the containers may be unset or this computer's.
SERVER_DB_KEY = "YEGI_SERVER_DATABASE_URL"


async def _render_apply_env(client, service_id: str, env: list[dict]) -> list[str]:
    """Set each variable render-init owns (DATABASE_URL, BEARER_TOKEN,
    FRONTEND_ORIGIN, LOG_LEVEL, ENV, the mode's provider keys, MODELS_CONFIG_PATH)
    on its own: Render's bulk PUT would replace the whole set, and any other
    variable on the service (set in the dashboard) must stay. MODELS_CONFIG_PATH
    is removed when the mode has no preset file.
    Returns the keys changed, never their values."""
    keys = [e["key"] for e in env]
    for e in env:
        await client.set_env_var(service_id, e["key"], e["value"])
    if "MODELS_CONFIG_PATH" not in keys:
        await client.delete_env_var(service_id, "MODELS_CONFIG_PATH")
        keys.append("MODELS_CONFIG_PATH (removed)")
    return keys


def _render_backend_env(env_file: dict[str, str], mode: str, frontend_origin: str) -> list[dict]:
    """The backend's COMPLETE env-var set for `mode` (Render's PUT replaces the
    whole set, so a mode switch must send everything). Only the mode's own
    provider keys are sent."""
    preset, needed, optional = _RENDER_MODES[mode]
    env = [
        {"key": "DATABASE_URL",    "value": env_file[SERVER_DB_KEY]},
        {"key": "BEARER_TOKEN",    "value": env_file["BEARER_TOKEN"]},
        {"key": "FRONTEND_ORIGIN", "value": frontend_origin},
        {"key": "LOG_LEVEL",       "value": "INFO"},
        {"key": "ENV",             "value": "production"},
    ]
    env += [{"key": k, "value": env_file[k]} for k in needed]
    env += [{"key": k, "value": env_file[k]} for k in optional if env_file.get(k)]
    if preset:
        env.append({"key": "MODELS_CONFIG_PATH", "value": preset})
    return env


async def _render_sync_branch(client, svc: dict, branch: str, explicit: bool) -> None:
    """An existing service keeps the branch it was created with. `--branch`
    moves it (e.g. to main after a feature branch is merged and deleted);
    without the flag a mismatch is only reported, so running render-init from
    a feature branch never repoints a live service by accident."""
    current = svc.get("branch")
    if not current or current == branch:
        return
    name = svc.get("name")
    if explicit:
        await client.update_service(svc["id"], {"branch": branch})
        svc["branch"] = branch
        print(f"~ {name}: deploy branch {current} -> {branch}")
    else:
        print(f"! {name} deploys branch '{current}', not '{branch}'. "
              f"Pass --branch {branch} to switch it.")


def _cmd_render_init(args: argparse.Namespace) -> int:
    """Create backend + frontend services on Render from render.yaml +
    .env, no dashboard click-through. Idempotent: skips services that
    already exist by name. Cross-links FRONTEND_ORIGIN <-> VITE_API_BASE_URL
    after both services have URLs."""
    from pathlib import Path

    import yaml

    from backend.app.services.render_client import RenderClient

    repo_root = Path(__file__).resolve().parents[3]
    rys = repo_root / "render.yaml"
    if not rys.exists():
        print(f"ERROR: {rys} not found.")
        return 1
    with rys.open(encoding="utf-8") as f:
        blueprint = yaml.safe_load(f) or {}

    env_file = _read_env_file(os.environ.get("YEGI_ENV_FILE", str(repo_root / ".env")))
    mode = args.llm_mode or _tracked_llm_mode(repo_root) or "openai"
    if mode not in _RENDER_MODES:
        print(f"ERROR: unknown LLM mode {mode!r}; pass --llm-mode {{{','.join(_RENDER_MODES)}}}")
        return 1
    required_secrets = [SERVER_DB_KEY, "BEARER_TOKEN", *_RENDER_MODES[mode][1]]
    missing = [k for k in required_secrets if not env_file.get(k)]
    if missing:
        print(f"ERROR: missing required env vars in .env for LLM mode {mode!r}: {missing}")
        if SERVER_DB_KEY in missing:
            print(f"  {SERVER_DB_KEY} is the server's database (Supabase: Connect -> Session pooler, port 5432); "
                  "render-init gives it to the backend as its DATABASE_URL. Settings -> Ingestion -> Server checks it.")
        return 1
    from backend.app.core.token_check import MAKE_ONE, token_problem

    if problem := token_problem(env_file.get("BEARER_TOKEN")):
        print(f"ERROR: {problem} A public app on Render would be guarded by it. {MAKE_ONE}")
        return 1
    print(f"→ LLM mode: {mode}" + (f" (MODELS_CONFIG_PATH={_RENDER_MODES[mode][0]})"
                                    if _RENDER_MODES[mode][0] else ""))

    try:
        repo_url = args.repo or _git_remote_url()
        branch = args.branch or _git_current_branch()
    except Exception as exc:
        print(f"ERROR: could not read git remote/branch: {exc}")
        return 1
    print(f"→ repo:   {repo_url}")
    print(f"→ branch: {branch}")

    async def _run() -> int:
        client = RenderClient()
        # The key first, with one free call; nothing is changed before it is OK.
        state, fix, owners = await client.check_key()
        print(f"→ RENDER_API_KEY: {state}")
        if state != "ok":
            print(f"ERROR: {fix}")
            return 1
        if not client._owner_id:
            if len(owners) > 1:
                print(
                    "Multiple Render owners visible. Set RENDER_OWNER_ID in "
                    ".env to disambiguate. Owners: "
                    + ", ".join(f"{o.get('name')} ({o.get('id')})" for o in owners)
                )
                return 1
            client._owner_id = owners[0]["id"]
            print(f"→ owner:  {owners[0].get('name')} ({client._owner_id})")

        existing = {
            s.get("name"): s for s in await client.list_services()
        }

        # Find the backend + frontend service defs from render.yaml.
        svc_defs: dict[str, dict] = {}
        for svc in blueprint.get("services", []):
            name = svc.get("name")
            if name in ("backend", "frontend"):
                svc_defs[name] = svc
        if "backend" not in svc_defs or "frontend" not in svc_defs:
            print("ERROR: render.yaml must declare both 'backend' and 'frontend' services.")
            return 1

        # --- 1. backend (or pick up existing) ---
        backend = existing.get("backend")
        if backend:
            print(f"= backend already exists: {backend.get('id')}")
            await _render_sync_branch(client, backend, branch, bool(args.branch))
        else:
            bdef = svc_defs["backend"]
            backend_env = _render_backend_env(env_file, mode, "http://localhost:5173")
            payload = {
                "type": "web_service",
                "name": "backend",
                "ownerId": client._owner_id,
                "repo": repo_url,
                "branch": branch,
                "autoDeploy": "yes",
                "rootDir": bdef.get("rootDir", "."),
                "envVars": backend_env,
                "serviceDetails": {
                    "env": "docker",
                    "plan": bdef.get("plan", "free"),
                    "region": bdef.get("region", "oregon"),
                    "healthCheckPath": bdef.get("healthCheckPath", "/health"),
                    # Docker-specific fields MUST nest under envSpecificDetails;
                    # the Render API silently ignores them at the top level and
                    # falls back to looking for ./Dockerfile in the repo root,
                    # which fails for our backend/Dockerfile layout.
                    "envSpecificDetails": {
                        "dockerfilePath": bdef.get(
                            "dockerfilePath", "./backend/Dockerfile"
                        ),
                        "dockerContext": ".",
                    },
                },
            }
            print("→ creating backend service...")
            backend = await client.create_service(payload)
            print(f"  created: id={backend.get('id')}")

        # Discover backend URL.
        backend_url = (
            backend.get("serviceDetails", {}).get("url")
            or f"https://{backend.get('name', 'backend')}.onrender.com"
        )
        print(f"→ backend URL: {backend_url}")

        # --- 2. frontend (or pick up existing) ---
        frontend = existing.get("frontend")
        if frontend:
            print(f"= frontend already exists: {frontend.get('id')}")
            await _render_sync_branch(client, frontend, branch, bool(args.branch))
        else:
            fdef = svc_defs["frontend"]
            payload = {
                "type": "static_site",
                "name": "frontend",
                "ownerId": client._owner_id,
                "repo": repo_url,
                "branch": branch,
                "autoDeploy": "yes",
                "rootDir": fdef.get("rootDir", "frontend"),
                "envVars": [
                    {"key": "VITE_API_BASE_URL", "value": backend_url},
                ],
                "serviceDetails": {
                    "buildCommand": fdef.get("buildCommand", "npm ci && npm run build"),
                    "publishPath": fdef.get("staticPublishPath", "./dist"),
                    "pullRequestPreviewsEnabled": "no",
                },
            }
            print("→ creating frontend service...")
            frontend = await client.create_service(payload)
            print(f"  created: id={frontend.get('id')}")

        frontend_url = (
            frontend.get("serviceDetails", {}).get("url")
            or f"https://{frontend.get('name', 'frontend')}.onrender.com"
        )
        print(f"→ frontend URL: {frontend_url}")

        # --- 3. backend env: FRONTEND_ORIGIN cross-link + the LLM mode's keys ---
        # One variable at a time: only the ones render-init owns change; the
        # rest of the service's variables stay as they are.
        new_frontend_origin = f"http://localhost:5173,{frontend_url}"
        changed = await _render_apply_env(
            client, backend["id"], _render_backend_env(env_file, mode, new_frontend_origin))
        print(f"→ backend env set (values not shown): {', '.join(changed)}; LLM mode {mode}; "
              "every other variable on the service is unchanged")

        # --- 4. optionally trigger first deploys ---
        if not args.no_deploy:
            print("→ triggering first deploys")
            try:
                await client.trigger_deploy(backend["id"])
                await client.trigger_deploy(frontend["id"])
            except Exception as exc:
                print(f"  (deploy trigger had a hiccup, ignore if auto-deploy is on: {exc})")

        print("\nDONE. Next steps:")
        print(f"  open {frontend_url} in a browser")
        print("  paste the BEARER_TOKEN from .env into Settings -> Connection (it is not shown here)")
        print("  monitor build progress:")
        print("    uv run python -m backend.app.cli render-status")
        print("    uv run python -m backend.app.cli render-logs --service backend --since 10m")
        return 0

    try:
        return asyncio.run(_run())
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1


def _cmd_render_status(args: argparse.Namespace) -> int:
    from backend.app.services.render_client import RenderClient

    async def _run() -> list[dict]:
        client = RenderClient()
        services = await client.list_services()
        if args.service != "all":
            services = [s for s in services if s.get("name") == args.service]
        return services

    try:
        services = asyncio.run(_run())
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1
    if args.json:
        _print_json(services)
        return 0
    if not services:
        print(f"No services found for --service {args.service!r}.")
        return 1
    print(f"{'NAME':<20} {'TYPE':<10} {'STATE':<14} URL")
    print("-" * 90)
    for s in services:
        state = s.get("suspended", "not_suspended")
        if state == "suspended":
            pretty = "suspended"
        else:
            pretty = s.get("serviceDetails", {}).get("buildStatus", "running")
        print(
            f"{s.get('name', '?'):<20} {s.get('type', '?'):<10} "
            f"{pretty:<14} {s.get('serviceDetails', {}).get('url', '')}"
        )
    return 0


def _cmd_render_deploy(args: argparse.Namespace) -> int:
    from backend.app.services.render_client import RenderClient

    async def _run() -> dict:
        client = RenderClient()
        svc = await client.resolve_service(args.service)
        sid = svc["id"]
        print(f"→ triggering deploy for {svc['name']} ({sid})")
        deploy = await client.trigger_deploy(sid, clear_cache=args.clear_cache)
        if not args.wait:
            return deploy
        deploy_id = deploy.get("id")
        if not deploy_id:
            print(f"WARN: deploy response missing id: {deploy}")
            return deploy
        last_status = ""
        import asyncio as _asy
        while True:
            d = await client.get_deploy(sid, deploy_id)
            status_ = d.get("status", "?")
            if status_ != last_status:
                print(f"  [{status_}]")
                last_status = status_
            if status_ in ("live", "deactivated", "build_failed",
                           "update_failed", "canceled"):
                return d
            await _asy.sleep(10)

    try:
        deploy = asyncio.run(_run())
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1
    if args.json:
        _print_json(deploy)
    else:
        print(
            f"\nDEPLOY ID:  {deploy.get('id', '?')}\n"
            f"STATUS:     {deploy.get('status', '?')}\n"
            f"COMMIT:     {(deploy.get('commit') or {}).get('id', '?')[:12]}"
        )
    return 0 if deploy.get("status") in ("live", "created", "build_in_progress",
                                          "update_in_progress", "queued") else 1


def _cmd_render_suspend(args: argparse.Namespace) -> int:
    return _render_lifecycle(args, action="suspend")


def _cmd_render_resume(args: argparse.Namespace) -> int:
    return _render_lifecycle(args, action="resume")


def _render_lifecycle(args: argparse.Namespace, *, action: str) -> int:
    """Shared driver for suspend/resume that accepts --service or --all."""
    from backend.app.services.render_client import RenderClient

    targets: list[str]
    if args.all:
        targets = list(_RENDER_PHASE3_SERVICES)
    elif args.service:
        targets = [args.service]
    else:
        print("ERROR: pass either --service NAME or --all.")
        return 1

    async def _run() -> list[tuple[str, str]]:
        client = RenderClient()
        results: list[tuple[str, str]] = []
        for name in targets:
            try:
                svc = await client.resolve_service(name)
                sid = svc["id"]
                if action == "suspend":
                    await client.suspend_service(sid)
                else:
                    await client.resume_service(sid)
                results.append((name, f"{action}ed"))
            except Exception as exc:
                results.append((name, f"ERROR: {exc}"))
        return results

    try:
        results = asyncio.run(_run())
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1
    failed = False
    for name, msg in results:
        print(f"  {name:<20} {msg}")
        if msg.startswith("ERROR"):
            failed = True
    return 1 if failed else 0


def _cmd_render_logs(args: argparse.Namespace) -> int:
    from backend.app.services.render_client import RenderClient

    async def _run() -> dict:
        client = RenderClient()
        # The Render /v1/logs endpoint requires ownerId. If the user
        # didn't pin RENDER_OWNER_ID, auto-discover from the API key.
        if not client._owner_id:
            owners = await client.list_owners()
            if not owners:
                raise RuntimeError(
                    "no Render owners visible from this API key"
                )
            if len(owners) > 1:
                raise RuntimeError(
                    "multiple owners visible; pin RENDER_OWNER_ID in .env"
                )
            client._owner_id = owners[0]["id"]
        svc = await client.resolve_service(args.service)
        return await client.fetch_logs(
            svc["id"],
            start_time=_iso_minutes_ago(args.since),
            limit=args.limit,
        )

    try:
        data = asyncio.run(_run())
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1
    if args.json:
        _print_json(data)
        return 0
    logs = data.get("logs") if isinstance(data, dict) else []
    if not logs:
        print(f"(no log lines in the last {args.since} for {args.service})")
        return 0
    for entry in logs:
        ts = entry.get("timestamp", "")
        msg = entry.get("message", "")
        print(f"{ts}  {msg}")
    return 0


def _cmd_render_takedown(args: argparse.Namespace) -> int:
    """Suspend (default) or hard-delete the Phase-3 services. --yes required."""
    from backend.app.services.render_client import RenderClient

    if not args.yes:
        print(
            f"This will {'DELETE' if args.hard else 'SUSPEND'} the following "
            f"Render services: {', '.join(_RENDER_PHASE3_SERVICES)}.\n"
            "Re-run with --yes to confirm."
        )
        return 1

    async def _run() -> list[tuple[str, str]]:
        client = RenderClient()
        out: list[tuple[str, str]] = []
        for name in _RENDER_PHASE3_SERVICES:
            try:
                svc = await client.resolve_service(name)
                sid = svc["id"]
                if args.hard:
                    await client.delete_service(sid)
                    out.append((name, "deleted"))
                else:
                    await client.suspend_service(sid)
                    out.append((name, "suspended"))
            except Exception as exc:
                out.append((name, f"ERROR: {exc}"))
        return out

    try:
        results = asyncio.run(_run())
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 1
    failed = False
    for name, msg in results:
        print(f"  {name:<20} {msg}")
        if msg.startswith("ERROR"):
            failed = True
    if not args.hard:
        print(
            "\nTip: 'render-resume --all' brings them back when you're "
            "ready to use the app again."
        )
    return 1 if failed else 0


def _log_level_from_env() -> None:
    """YEGI_LOG_LEVEL (ingestion.log_level, set by the ingest engine for its
    steps): the level of Python's logging. Unset: logging stays as it was."""
    level = os.environ.get("YEGI_LOG_LEVEL", "").upper()
    if level in ("DEBUG", "INFO", "WARNING", "ERROR"):
        import logging

        logging.basicConfig(level=getattr(logging, level), format="%(levelname)s %(name)s: %(message)s")


def main(argv: list[str] | None = None) -> int:
    supervised.end_with_parent()
    _silence_benign_asyncio_teardown()
    _log_level_from_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    args.raw_argv = list(sys.argv[1:] if argv is None else argv)  # `ingest ... --detach` runs it again
    if getattr(args, "no_concept_heads", False):
        from backend.app.services.concept_heads import DISABLE_ENV

        os.environ[DISABLE_ENV] = "1"
    from backend.app.helpers.ontology_parsing import UnreadableOntologyError
    from backend.app.services.ontology_edits import OntologyEditError, OntologyEditsFound
    from backend.app.services.ontology_removals import RemovedClassesInUse

    try:
        return args.func(args)
    except (OntologyEditError, OntologyEditsFound, RemovedClassesInUse, UnreadableOntologyError) as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
