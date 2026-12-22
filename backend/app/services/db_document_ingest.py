"""Milestone B driver: ingest a folder of documents into the graphrag schema.

Per-doc pipeline:
  1. Read file via document_io.load_document (PDF + TXT today)
  2. Compute sha256 of the ORIGINAL text (the citation anchor)
  3. Dup check: skip if an ACTIVE row with this hash already exists; restore the
     stored copy of a DELETED one (no model calls)
  4. Summarize oversize docs via Phase 1 `summarize_long_documents_async`
     (warm disk cache at ~/.cache/your-end-to-end-graphrag-implementation/doc_summaries/)
  5. Chunk via Phase 1 `chunk_documents`
  6. Embed chunks + doc-level summary via the shared Embedder
  7. Insert each document with its chunks and its chunk -> viao:chunkOf ->
     document edges in ONE transaction, so a killed run never leaves a document
     without its text. Documents an older version left like that are completed.
  8. Optionally extract tables; a document is marked until its tables are stored
  9. Bump graph_version once

Idempotent: re-running over the same folder is a no-op (skip-by-hash).
A document that was replaced by a newer, still active version is not restored by
a re-run; use `update-document` to go back to it.
Generic: no corpus-specific paths or assumptions; the only input is `folder`.
"""
from __future__ import annotations

import hashlib
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import select, text
from sqlalchemy import update as sql_update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from backend.app.core.config import get_settings
from backend.app.db.embedding_guard import ensure_embedding_model
from backend.app.db.graph_version import bump_version, current_version
from backend.app.db.models.artifacts import IntelligenceArtifact
from backend.app.db.models.documents import Chunk, Document
from backend.app.db.models.graph import insert_relationships
from backend.app.db.session import session_scope
from backend.app.services.chunking import chunk_documents
from backend.app.services.db_document_restore import restore_documents, superseded_by_active
from backend.app.services.document_io import LoadedDocument, load_documents
from backend.app.services.embed_compress import (
    EMBED_INPUT_CAP_TOKENS,
    compress_for_embed,
    count_embed_tokens,
    embed_long_texts,
)
from backend.app.services.embeddings import Embedder
from backend.app.services.evaluated_summarizer import (
    evaluated_result_to_chunks,
    evaluated_summarize_documents_async,
    get_encoder,
)
from backend.app.services.llm_router import LLMRouter
from backend.app.services.pipeline_llm import summarize_long_documents_async
from backend.app.services.predicates import (
    VIAO_CHUNK_OF,
    VIAO_DERIVED_FROM_DOCUMENT,
    VIAO_HAS_INTELLIGENCE_ARTIFACT,
)

_VIAO_NS = "https://veerla-ramrao.ai/ontology/intelligence-artifact"

log = logging.getLogger(__name__)

# Embedding-input compression lives in `embed_compress` because corpus
# selection needs the identical behaviour. Local aliases keep the call
# sites below unchanged.
_EMBED_INPUT_CAP_TOKENS = EMBED_INPUT_CAP_TOKENS
_count_embed_tokens = count_embed_tokens
_compress_summary_for_embed = compress_for_embed


@dataclass
class IngestSummary:
    docs_found: int = 0
    docs_skipped_existing: int = 0
    docs_inserted: int = 0
    docs_restored: int = 0
    docs_repaired: int = 0
    chunks_inserted: int = 0
    edges_inserted: int = 0
    tables_inserted: int = 0
    table_extract_cost_usd: float = 0.0
    summarization_cost_usd: float = 0.0
    embedding_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    wall_seconds: float = 0.0
    new_graph_version: int = 0
    per_doc_chunks: list[int] = field(default_factory=list)
    alias_refresh_failed: bool = False


def _document_iri(doc_hash: str) -> str:
    return f"{_VIAO_NS}#Document_{doc_hash[:16]}"


def _clean_text(s: str) -> str:
    """Strip NUL (0x00) bytes. Postgres text/jsonb columns reject them
    ('invalid byte sequence for encoding UTF8: 0x00'), and raw original text
    (esp. pypdf-extracted PDF text) routinely contains them -- unlike the
    LLM-generated summaries, which are always clean. Applied to every chunk
    text before embedding + insert so both summary (for under-threshold docs
    chunked from the original) and full-text chunks are safe."""
    return s.replace("\x00", "") if s else s


def _chunk_iri(doc_hash: str, idx: int) -> str:
    return f"{_VIAO_NS}#Chunk_{doc_hash[:16]}_{idx:04d}"


def _fulltext_chunk_iri(doc_hash: str, idx: int) -> str:
    # Distinct namespace from summary chunks so both sets can coexist for one doc.
    return f"{_VIAO_NS}#Chunk_{doc_hash[:16]}_ft_{idx:04d}"


async def ingest_documents_folder(
    folder: Path,
    *,
    limit: int | None = None,
    dry_run: bool = False,
    summarization_threshold: int = 2000,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    concurrency: int = 4,
    extract_tables: bool = False,
    table_vision: bool = True,
    full_text_chunks: bool = False,
    summarization_method: str | None = None,
    eval_rounds: int | None = None,
    mine_aliases: bool = True,
    batch_text_mb: float | None = None,
) -> IngestSummary:
    """Ingest every supported file in `folder`. See module docstring.

    Documents are read and stored in batches of at most `batch_text_mb` of text
    (`chunking.register_batch_text_mb`, 64 by default), so a corpus larger than
    memory can be loaded. A corpus smaller than one batch is one batch, as before.
    The graph version moves once for the whole call.

    `full_text_chunks` (default False): in ADDITION to the summary chunks
    (kind='summary', what gets embedded + used by entity/artifact extraction),
    also chunk + embed the VERBATIM original text as kind='fulltext' chunks.
    Retrieval prefers fulltext chunks when present (better recall + exact
    citations); entity/artifact extraction still runs over summary chunks only.
    Default off → byte-identical output to before.
    """
    if batch_text_mb is None:
        batch_text_mb = float((_app_config().get("chunking") or {}).get("register_batch_text_mb", 64))
    t0 = time.time()
    total = IngestSummary()
    seen = 0
    for docs in _batches(load_documents(folder), limit, int(batch_text_mb * 1024 * 1024)):
        seen += len(docs)
        part = await ingest_documents(
            docs, dry_run=dry_run, summarization_threshold=summarization_threshold, chunk_size=chunk_size,
            chunk_overlap=chunk_overlap, concurrency=concurrency, extract_tables=extract_tables,
            table_vision=table_vision, full_text_chunks=full_text_chunks,
            summarization_method=summarization_method, eval_rounds=eval_rounds, mine_aliases=False, bump=False)
        _add(total, part)
    total.docs_found = seen
    if not seen:
        print(f"[ingest] no documents to process in {folder}")
        return total
    changed = total.docs_inserted or total.docs_restored
    if changed and not dry_run:
        async with session_scope() as session:
            total.new_graph_version = await bump_version(session)
    if changed and mine_aliases and not dry_run:
        total.alias_refresh_failed = not await _refresh_aliases("ingest")
    total.wall_seconds = time.time() - t0
    return total


def _app_config() -> dict[str, Any]:
    return get_settings().app_config or {}


def _batches(docs: Any, limit: int | None, max_bytes: int) -> Any:
    """Documents in groups of at most `max_bytes` of text (at least one each)."""
    batch: list[LoadedDocument] = []
    size = n = 0
    for doc in docs:
        if limit is not None and n >= limit:
            break
        n += 1
        length = len(doc.text.encode("utf-8"))
        if batch and size + length > max_bytes:
            yield batch
            batch, size = [], 0
        batch.append(doc)
        size += length
    if batch:
        yield batch


_SUMMED = ("docs_skipped_existing", "docs_inserted", "docs_restored", "docs_repaired", "chunks_inserted",
           "edges_inserted", "tables_inserted", "table_extract_cost_usd", "summarization_cost_usd",
           "embedding_cost_usd", "total_cost_usd")


def _add(total: IngestSummary, part: IngestSummary) -> None:
    for name in _SUMMED:
        setattr(total, name, getattr(total, name) + getattr(part, name))
    total.per_doc_chunks.extend(part.per_doc_chunks)


async def ingest_documents(
    docs: list[LoadedDocument],
    *,
    dry_run: bool = False,
    summarization_threshold: int = 2000,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    concurrency: int = 4,
    extract_tables: bool = False,
    table_vision: bool = True,
    full_text_chunks: bool = False,
    summarization_method: str | None = None,
    eval_rounds: int | None = None,
    mine_aliases: bool = True,
    in_transaction: Callable[[Any, dict[str, uuid.UUID]], Awaitable[None]] | None = None,
    bump: bool = True,
) -> IngestSummary:
    """Ingest documents that are already loaded.

    `in_transaction(session, {document IRI: id})` runs inside the transaction
    that stores the documents, before it commits: `update_document` switches
    versions there, so either both happen or neither does.

    `bump=False` leaves the graph version alone: the caller moves it once after
    storing several batches.
    """
    t0 = time.time()
    summary = IngestSummary(docs_found=len(docs))
    docs = [d for d in docs if d.text.strip()]
    if not docs:
        return summary

    hashes = [hashlib.sha256(d.text.encode("utf-8")).hexdigest() for d in docs]
    iris = [_document_iri(h) for h in hashes]

    # Within-batch dedup: corpora sometimes contain duplicate files
    # (e.g. "foo.txt" + "foo (1).txt" with identical contents). Keep
    # the first occurrence so the INSERT doesn't blow up on its own
    # batch.
    seen_in_batch: set[str] = set()
    intra_batch_dups = 0
    keep_for_batch = []
    for i, iri in enumerate(iris):
        if iri in seen_in_batch:
            intra_batch_dups += 1
            continue
        seen_in_batch.add(iri)
        keep_for_batch.append(i)
    if intra_batch_dups:
        print(
            f"[ingest] {intra_batch_dups} duplicate file(s) within input "
            "(same sha256) — keeping first occurrence only"
        )

    # Dup check against rows already in the DB -- ANY status, not just ACTIVE:
    # document_identifier is unique whatever the status, so a soft-deleted row
    # still owns it. The content is the same (same hash -> same IRI), so a
    # deleted one is brought back rather than inserted.
    candidate_iris = [iris[i] for i in keep_for_batch]
    async with session_scope() as session:
        result = await session.execute(
            select(Document.document_identifier, Document.status, Document.id, Document.extra_metadata).where(
                Document.document_identifier.in_(candidate_iris),
            )
        )
        rows = result.all()
        active_ids = [r[2] for r in rows if r[1] == "ACTIVE"]
        # Left by a run that was killed between its two commits (before 2026-12-19).
        incomplete = {r[0]: r[1] for r in (await session.execute(text(
            "SELECT d.document_identifier, d.id FROM graphrag.documents d WHERE d.id = ANY(:ids) "
            "AND NOT EXISTS (SELECT 1 FROM graphrag.chunks c WHERE c.document_id = d.id)"
        ), {"ids": active_ids})).all()}
        superseded = await superseded_by_active(session, [r[2] for r in rows if r[1] != "ACTIVE"])
    existing = {r[0] for r in rows} - set(incomplete)
    replaced = sorted(r[0] for r in rows if r[2] in superseded)
    revivable = {r[0]: r[2] for r in rows if r[1] != "ACTIVE" and r[2] not in superseded}
    tables_pending = [i for i in keep_for_batch if iris[i] in {
        r[0] for r in rows if r[1] == "ACTIVE" and (r[3] or {}).get("tables_pending")}]

    keep = [i for i in keep_for_batch if iris[i] not in existing]
    summary.docs_skipped_existing = len(existing) - len(revivable)
    if replaced:
        print(
            f"[ingest] {len(replaced)} document(s) were replaced by a newer version; "
            f"skipped. To go back to one, run update-document on the newer version "
            f"with that file. First: {replaced[0]}"
        )
    if incomplete:
        print(f"[ingest] {len(incomplete)} document(s) were left without their text by an "
              f"interrupted run; completing them")
    if revivable:
        print(f"[ingest] {len(revivable)} deleted document(s) are in this input again; "
              f"{'would restore' if dry_run else 'restoring'} the stored copies (no model calls)")
    if not dry_run:
        async with session_scope() as session:
            await _repair_chunk_edges(session, active_ids)
            if revivable:
                await restore_documents(session, list(revivable.values()))
                summary.docs_restored = len(revivable)
                if bump:
                    summary.new_graph_version = await bump_version(session)
        if extract_tables and tables_pending:
            print(f"[ingest] {len(tables_pending)} document(s) still need their tables")
            by_iri = {r[0]: r[2] for r in rows}
            await _ingest_tables_for_docs(
                [docs[i] for i in tables_pending], [hashes[i] for i in tables_pending],
                [iris[i] for i in tables_pending], by_iri, summary, table_vision=table_vision)

    if not keep:
        if revivable and not dry_run:
            print(f"[ingest] restored {summary.docs_restored} document(s); nothing else to do")
            if mine_aliases:
                summary.alias_refresh_failed = not await _refresh_aliases("ingest")
        else:
            print(
                f"[ingest] all {len(docs)} doc(s) already loaded "
                f"(matched by sha256); nothing to do"
            )
        return summary

    fresh = [docs[i] for i in keep]
    fresh_hashes = [hashes[i] for i in keep]
    fresh_iris = [iris[i] for i in keep]

    print(
        f"[ingest] {len(fresh)} new doc(s); "
        f"skipped {summary.docs_skipped_existing} existing"
    )

    if dry_run:
        print("[ingest] DRY RUN: would ingest the above; exiting.")
        return summary

    router = LLMRouter()
    cost_before = router.total_cost_usd

    _sum_cfg = get_settings().app_config.get("summarization", {})
    method = summarization_method or _sum_cfg.get("method", "evaluated")
    rounds = eval_rounds if eval_rounds is not None else _sum_cfg.get("eval_rounds", 3)

    chunks_by_doc: list[list[Any]] = []
    if method == "evaluated":
        print(
            f"[ingest] evaluated summarization (eval_rounds={rounds}, "
            f"threshold={summarization_threshold} tok, concurrency={concurrency}) ..."
        )
        ev_results = await evaluated_summarize_documents_async(
            fresh,
            router,
            threshold_tokens=summarization_threshold,
            eval_rounds=rounds,
            questions_per_chunk=_sum_cfg.get("questions_per_chunk", 12),
            max_chunk_tokens=_sum_cfg.get("max_chunk_tokens", 12000),
            overlap_tokens=_sum_cfg.get("overlap_tokens", 500),
            summary_chunk_max_tokens=_sum_cfg.get("summary_chunk_max_tokens", 1200),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            concurrency=concurrency,
            use_cache=_sum_cfg.get("use_summary_cache", True),
        )
        # Each evaluated chunk summary becomes exactly one kind='summary' chunk.
        summarized = [LoadedDocument(path=r.path, text=r.combined) for r in ev_results]
        _enc = get_encoder()
        for r in ev_results:
            cs = evaluated_result_to_chunks(r, _enc)
            chunks_by_doc.append(cs)
            summary.per_doc_chunks.append(len(cs))
    else:
        print(
            f"[ingest] single-pass summarizing (threshold={summarization_threshold} tok, "
            f"concurrency={concurrency}) ..."
        )
        summarized = await summarize_long_documents_async(
            fresh,
            router,
            threshold_tokens=summarization_threshold,
            concurrency=concurrency,
            model_name="gpt-4o-mini",
        )
        # Chunk every summarized doc (paragraph-first).
        for sdoc in summarized:
            cs = list(
                chunk_documents([sdoc], chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            )
            chunks_by_doc.append(cs)
            summary.per_doc_chunks.append(len(cs))

    summary.summarization_cost_usd = router.total_cost_usd - cost_before
    print(f"[ingest] summarization done: ${summary.summarization_cost_usd:.4f}")

    all_chunk_texts: list[str] = []
    for cs in chunks_by_doc:
        all_chunk_texts.extend(_clean_text(c.text) for c in cs)

    if not all_chunk_texts:
        print("[ingest] WARNING: zero chunks produced; bailing")
        return summary

    print(
        f"[ingest] {len(all_chunk_texts)} chunk(s) across "
        f"{len(fresh)} doc(s); embedding ..."
    )

    embedder = Embedder()
    await ensure_embedding_model(embedder)
    chunk_vectors = await embedder.embed(all_chunk_texts)

    # Doc-level vectors: a summary over the 8K embedding cap is split into
    # pieces under the cap, each piece embedded, and the vectors averaged
    # (token-weighted, L2-normalised) -- no LLM call, nothing truncated. The
    # full summary is still stored in documents.text_summary below.
    # (Until 2026-12-01 an LLM loop shrank the summary first: ~100 s per call
    # on long drug labels, and rewriting a summary barely shrank it.)
    doc_vectors, _piece_meta = await embed_long_texts(
        [sd.text for sd in summarized], embedder, target_tokens=_EMBED_INPUT_CAP_TOKENS)
    # Per-document record of what got embedded, stamped into
    # documents.extra_metadata below.
    embed_input_meta: list[dict[str, Any]] = [
        {"compressed": False, "pieces": m["pieces"], "tokens": m["tokens"],
         "truncated": m["truncated"], "method": "split_average" if m["pieces"] > 1 else "whole"}
        for m in _piece_meta
    ]
    for o, m in zip(fresh, embed_input_meta, strict=True):
        if m["pieces"] > 1:
            print(f"[ingest] {o.path.name}: summary {m['tokens']:,} tokens > "
                  f"{_EMBED_INPUT_CAP_TOKENS:,} cap; embedded as {m['pieces']} piece(s), averaged")
    summary.embedding_cost_usd = embedder.total_cost_usd
    print(f"[ingest] embedding done: ${summary.embedding_cost_usd:.4f}")

    # Insert documents.
    doc_payloads = []
    for i, (orig, summ, dhash, diri) in enumerate(
        zip(fresh, summarized, fresh_hashes, fresh_iris, strict=True)
    ):
        doc_payloads.append({
            "id": incomplete.get(diri) or uuid.uuid4(),
            "document_identifier": diri,
            "title": orig.path.stem,
            "file_name": orig.path.name,
            "file_path": str(orig.path.resolve()),
            "file_type": orig.path.suffix.lstrip("."),
            "document_hash": dhash,
            "text_summary": summ.text,
            "embedding": doc_vectors[i] if i < len(doc_vectors) else None,
            "status": "ACTIVE",
            "version": 1,
            "extra_metadata": {
                # Cleared when the tables are stored, so a run killed in between
                # extracts them next time instead of skipping the document.
                **({"tables_pending": True}
                   if extract_tables and orig.path.suffix.lower() == ".pdf" else {}),
                "original_text_bytes": len(orig.text.encode("utf-8")),
                "summary_text_bytes": len(summ.text.encode("utf-8")),
                # What was actually fed to the embedding call for this
                # document: whether it had to be compressed, its final token
                # count, and whether it was still truncated anyway.
                "embed_input": (
                    embed_input_meta[i] if i < len(embed_input_meta) else {}
                ),
            },
        })

    iri_to_doc_id = {d["document_identifier"]: d["id"] for d in doc_payloads}

    chunk_rows: list[list[dict[str, Any]]] = []
    at = 0
    for di, cs in enumerate(chunks_by_doc):
        chunk_rows.append([
            _chunk_row(iri_to_doc_id[fresh_iris[di]], _chunk_iri(fresh_hashes[di], c.index), c, "summary", v)
            for c, v in zip(cs, chunk_vectors[at:at + len(cs)], strict=True)])
        at += len(cs)

    # Opt-in: additionally store verbatim full-text chunks (kind='fulltext').
    if full_text_chunks:
        for di, rows_ft in enumerate(await _fulltext_chunk_rows(
                fresh, fresh_hashes, [d["id"] for d in doc_payloads], summary,
                chunk_size=chunk_size, chunk_overlap=chunk_overlap)):
            chunk_rows[di].extend(rows_ft)

    # A document, its chunks and their links are stored together. Small
    # documents share a transaction: against a remote database every
    # transaction costs about a second.
    for batch in _write_batches([len(c) for c in chunk_rows]):
        async with session_scope() as session:
            gv = await current_version(session)
            for di in batch:
                await _store_document(session, doc_payloads[di], chunk_rows[di], gv,
                                      existing=fresh_iris[di] in incomplete)
            if in_transaction is not None:
                await in_transaction(session, {fresh_iris[di]: doc_payloads[di]["id"] for di in batch})
        summary.docs_inserted += len(batch)
        summary.chunks_inserted += sum(len(chunk_rows[di]) for di in batch)
        summary.edges_inserted += sum(len(chunk_rows[di]) for di in batch)
        print(f"[ingest] stored {summary.docs_inserted}/{len(doc_payloads)} document(s), "
              f"{summary.chunks_inserted} chunk(s)")
    summary.docs_repaired = len(incomplete)

    # Phase 2a opt-in: ingest StructuredTable artifacts for any PDF docs.
    # Uses the disk cache populated by `prune-expand --tables` when
    # available; falls back to inline extraction (paid LLM if vision is
    # on) for cache misses. No-op when `extract_tables=False`.
    if extract_tables:
        await _ingest_tables_for_docs(
            fresh, fresh_hashes, fresh_iris, iri_to_doc_id,
            summary, table_vision=table_vision,
        )

    if bump:
        async with session_scope() as session:
            summary.new_graph_version = await bump_version(session)

    summary.total_cost_usd = (
        summary.summarization_cost_usd
        + summary.embedding_cost_usd
        + summary.table_extract_cost_usd
    )
    summary.wall_seconds = time.time() - t0

    tables_note = (
        f", tables={summary.tables_inserted}" if extract_tables else ""
    )
    print(
        f"[ingest] DONE: docs={summary.docs_inserted}, "
        f"chunks={summary.chunks_inserted}, "
        f"edges={summary.edges_inserted}{tables_note}, "
        f"cost=${summary.total_cost_usd:.4f}, "
        f"wall={summary.wall_seconds:.1f}s, "
        f"graph_version -> {summary.new_graph_version}"
    )

    # Refresh corpus-mined synonyms. New documents bring new brand/generic
    # pairs and acronym expansions; without this the alias table silently
    # goes stale and retrieval turns vocabulary-blind for exactly the
    # documents just added -- a question asking "tirzepatide" stops reaching
    # a chunk that only says "MOUNJARO", with no signal at query time.
    #
    # Lives here rather than in the CLI handler because `update_document`
    # reaches this function directly; the invariant is "corpus changed =>
    # aliases refreshed", and it has to hold on every path.
    #
    # Free ($0, no LLM) and idempotent -- a full scan replaces the table --
    # but it always rescans the whole corpus, hence the opt-out for
    # `--limit` smoke tests.
    if mine_aliases:
        summary.alias_refresh_failed = not await _refresh_aliases("ingest")

    return summary


async def _refresh_aliases(tag: str) -> bool:
    """Re-mine corpus synonyms, reporting rather than raising. False on failure:
    the CLI then exits with ALIAS_REFRESH_FAILED so a script notices.

    Never let this fail an operation that already succeeded: the documents
    are committed and (for ingest) paid for by this point, and a missing
    `term_aliases` table or a dropped connection is recoverable by hand.
    """
    from backend.app.services.alias_mining import mine_aliases as _mine

    try:
        s = await _mine()
    except Exception as exc:
        print(
            f"[{tag}] WARNING: alias refresh failed ({type(exc).__name__}: {exc}). The documents "
            f"are saved. Run `mine-aliases` before querying, or questions may miss synonyms. "
            f"Has `db-migrate` been run (0006 / 0013)?"
        )
        return False
    print(
        f"[{tag}] aliases refreshed: {s.pairs_written:,} pair(s) across "
        f"{s.chunks_scanned:,} chunk(s)"
        + (f", {s.pairs_pruned:,} pruned" if s.pairs_pruned else "")
        + (f"; judge {s.judge.model} rejected {s.judge.rejected:,} "
           f"(${s.judge.cost_usd:.4f})" if s.judge is not None and s.judge.enabled else "")
    )
    return True


# ---------- Writing one document ----------

# Exit code of register/update/delete-document when the documents were saved but
# the synonym refresh that follows failed.
ALIAS_REFRESH_FAILED = 3

_ROWS_PER_TRANSACTION = 200


def _write_batches(sizes: list[int]) -> list[list[int]]:
    """Consecutive documents grouped up to about 200 chunks; a document is never split."""
    out: list[list[int]] = []
    rows = 0
    for i, n in enumerate(sizes):
        if not out or rows + n > _ROWS_PER_TRANSACTION or len(out[-1]) >= 50:
            out.append([])
            rows = 0
        out[-1].append(i)
        rows += n
    return out


def _chunk_row(doc_id: uuid.UUID, iri: str, c: Any, kind: str, vector: list[float] | None) -> dict[str, Any]:
    return {
        "id": uuid.uuid4(),
        "document_id": doc_id,
        "chunk_identifier": iri,
        "chunk_index": c.index,
        "text": _clean_text(c.text),
        "kind": kind,
        "token_count": c.token_count,
        "embedding": vector,
        "status": "ACTIVE",
        "extra_metadata": {},
    }


async def _store_document(session: Any, doc: dict[str, Any], chunks: list[dict[str, Any]], graph_version: int,
                          *, existing: bool) -> None:
    """One document, its chunks and the chunk -> viao:chunkOf -> document edges,
    in the caller's transaction. `existing`: the row is there, without chunks."""
    if existing:
        await session.execute(sql_update(Document).where(Document.id == doc["id"]).values(
            {k: v for k, v in doc.items() if k not in ("id", "version")}))
    else:
        await session.execute(pg_insert(Document).values(doc))
    for i in range(0, len(chunks), 200):
        await session.execute(pg_insert(Chunk).values(chunks[i : i + 200]))
    edges = [{
        "source_node_type": "chunk",
        "source_node_id": c["id"],
        "target_node_type": "document",
        "target_node_id": doc["id"],
        "predicate_iri": VIAO_CHUNK_OF,
        "predicate_label": "viao:chunkOf",
        "relationship_type": "chunkOf",
        "relationship_source": "DOCUMENT_EXTRACTION",
        "is_authoritative": True,
        "source_document_id": doc["id"],
        "source_chunk_id": c["id"],
        "source_artifact_id": None,
        "graph_version": graph_version,
        "extra_metadata": {},
    } for c in chunks]
    for i in range(0, len(edges), 500):
        await session.execute(insert_relationships(edges[i : i + 500]))


async def _repair_chunk_edges(session: Any, doc_ids: list[uuid.UUID]) -> None:
    """Add the chunk -> document links a killed run left out."""
    added = await session.execute(text("""
        INSERT INTO graphrag.graph_relationships
          (source_node_type, source_node_id, target_node_type, target_node_id, predicate_iri, predicate_label,
           relationship_type, relationship_source, is_authoritative, source_document_id, source_chunk_id,
           graph_version, extra_metadata)
        SELECT 'chunk', c.id, 'document', c.document_id, :p, 'viao:chunkOf', 'chunkOf', 'DOCUMENT_EXTRACTION', true,
               c.document_id, c.id, (SELECT current_value FROM graphrag.graph_version_state WHERE id = 1), '{}'::jsonb
        FROM graphrag.chunks c
        WHERE c.document_id = ANY(:ids) AND NOT EXISTS (
          SELECT 1 FROM graphrag.graph_relationships r
          WHERE r.source_node_type = 'chunk' AND r.source_node_id = c.id AND r.predicate_iri = :p)
        ON CONFLICT DO NOTHING"""), {"p": VIAO_CHUNK_OF, "ids": doc_ids})
    if added.rowcount:
        print(f"[ingest] added {added.rowcount} missing chunk link(s) left by an interrupted run")


# ---------- Optional: ingest verbatim full-text chunks (kind='fulltext') ----------


async def _fulltext_chunk_rows(
    docs: list[LoadedDocument],
    hashes: list[str],
    doc_ids: list[uuid.UUID],
    summary: IngestSummary,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[list[dict[str, Any]]]:
    """Chunk + embed each doc's VERBATIM original text: rows of kind='fulltext'
    per document. Entity/artifact extraction ignore them (they filter
    kind='summary'); retrieval prefers them.
    """
    # Per doc, so chunk indices are 0-based per doc.
    per_doc = [list(chunk_documents([d], chunk_size=chunk_size, chunk_overlap=chunk_overlap)) for d in docs]
    texts = [_clean_text(c.text) for cs in per_doc for c in cs]
    if not texts:
        print("[ingest][fulltext] zero full-text chunks produced; skipping")
        return [[] for _ in docs]
    print(f"[ingest][fulltext] {len(texts)} full-text chunk(s) across {len(docs)} doc(s); embedding ...")
    embedder = Embedder()
    await ensure_embedding_model(embedder)
    vectors = iter(await embedder.embed(texts))
    summary.embedding_cost_usd += embedder.total_cost_usd
    return [[_chunk_row(doc_id, _fulltext_chunk_iri(h, c.index), c, "fulltext", next(vectors)) for c in cs]
            for cs, h, doc_id in zip(per_doc, hashes, doc_ids, strict=True)]


# ---------- Phase 2a: ingest StructuredTable artifacts for PDF docs ----------


def _table_artifact_iri(doc_hash: str, table_index: int) -> str:
    return f"{_VIAO_NS}#StructuredTable_{doc_hash[:16]}_{table_index:04d}"


async def _ingest_tables_for_docs(
    fresh_docs: list,
    fresh_hashes: list[str],
    fresh_iris: list[str],
    iri_to_doc_id: dict[str, Any],
    summary: IngestSummary,
    *,
    table_vision: bool,
) -> None:
    """Per-PDF: load (cache or fresh-extract) tables, embed the flat
    text summary, insert one IntelligenceArtifact row per table, then
    write the StructuredTable -> derivedFromDocument edges. Skips
    non-PDF inputs silently. Soft-fails per doc -- one bad PDF won't
    take down the rest."""
    pdf_indices: list[int] = [
        i for i, d in enumerate(fresh_docs)
        if d.path.suffix.lower() == ".pdf"
    ]
    if not pdf_indices:
        return

    from backend.app.services import table_cache, table_extract, table_jsonld

    print(
        f"[ingest][tables] {len(pdf_indices)} PDF(s) eligible "
        f"(vision={'ON' if table_vision else 'OFF'}, isolation=subprocess)"
    )

    # Phase 2a v2: extract tables via subprocess-per-PDF workers so each
    # PDF's memory state is fully reclaimed by the OS when its worker
    # exits. Replaces the previous in-process extractor which OOM'd
    # under cumulative heap fragmentation. Each worker writes its
    # JSON-LD to the shared user cache; we read from cache for the
    # DB-insert phase below.
    pdf_paths = [fresh_docs[i].path for i in pdf_indices]
    manifests = await table_extract.extract_tables_for_paths_subprocess(
        pdf_paths,
        run_cache_dir=None,
        use_vision=table_vision,
        concurrency=table_extract.table_extraction_concurrency(),
    )
    for m in manifests.values():
        if m.get("source") not in ("cache", "skipped", "spawn-failed", "worker-failed"):
            summary.table_extract_cost_usd += float(m.get("cost_usd", 0.0) or 0.0)

    # Read each worker's persisted JSON-LD bundle from the user cache
    # and assemble the DB-side artifact payloads. The on-disk payloads
    # are the source of truth -- the manifests above only carry counts.
    user_cache = table_cache.user_cache_dir()
    artifact_payloads: list[dict[str, Any]] = []
    artifact_iris_in_order: list[str] = []
    embed_texts: list[str] = []
    artifact_to_doc_id: list[tuple[str, Any]] = []  # (artifact_iri, doc_id)
    extracted: list[Any] = []  # documents whose extraction finished

    for i in pdf_indices:
        doc = fresh_docs[i]
        doc_id = iri_to_doc_id.get(fresh_iris[i])
        if doc_id is None:
            continue
        try:
            _, cache_key = table_extract._hash_pdf_streaming(doc.path)
        except Exception as exc:
            print(
                f"[ingest][tables] {doc.path.name}: hash failed ({exc}); "
                f"skipping"
            )
            continue
        hit = table_cache.load(user_cache, cache_key)
        if hit is None:
            print(f"[ingest][tables] WARNING {doc.path.name}: no extraction result "
                  f"(worker failed or was killed); no tables loaded for it")
            continue
        extracted.append(doc_id)
        if hit.partial:
            print(f"[ingest][tables] WARNING {doc.path.name}: vision failed on page(s) "
                  f"{hit.failed_pages}; loading the {len(hit.tables)} table(s) it did "
                  f"extract. Re-extracting this PDF retries only those pages.")
        if not hit.tables:
            continue
        for t_idx, payload in enumerate(hit.tables):
            errors = table_jsonld.validate_table_jsonld(payload)
            if errors:
                continue
            airi = _table_artifact_iri(fresh_hashes[i], t_idx)
            summary_text = table_jsonld.flat_text_summary(payload, max_cells=40)
            if not summary_text.strip():
                # Empty summary text -- skip to keep embedding meaningful.
                continue
            artifact_payloads.append({
                "artifact_identifier": airi,
                "artifact_type": "StructuredTable",
                "title": (payload.get("caption") or "")[:200] or None,
                "text": summary_text,
                "confidence": None,
                "model_name": payload.get("extractionMethod") or "pdfplumber",
                "prompt_version": "phase2a_table_extract@v1",
                "status": "ACTIVE",
                "graph_version": 0,  # filled in below
                "extra_metadata": payload,
            })
            artifact_iris_in_order.append(airi)
            embed_texts.append(summary_text)
            artifact_to_doc_id.append((airi, doc_id))

    if not artifact_payloads:
        print("[ingest][tables] no extractable tables across the PDF set")
        async with session_scope() as session:
            await _clear_tables_pending(session, extracted)
        return

    embedder = Embedder()
    await ensure_embedding_model(embedder)
    vectors = await embedder.embed(embed_texts)
    summary.embedding_cost_usd += embedder.total_cost_usd

    async with session_scope() as session:
        gv = await current_version(session)
    for p in artifact_payloads:
        p["graph_version"] = gv
    for p, v in zip(artifact_payloads, vectors, strict=False):
        p["embedding"] = v

    ART_BATCH = 200
    # Tables, their links and the "still needs tables" mark change together.
    async with session_scope() as session:
        for i in range(0, len(artifact_payloads), ART_BATCH):
            await session.execute(
                pg_insert(IntelligenceArtifact).values(
                    artifact_payloads[i : i + ART_BATCH]
                )
            )
        rs = await session.execute(
            select(
                IntelligenceArtifact.id,
                IntelligenceArtifact.artifact_identifier,
            ).where(IntelligenceArtifact.artifact_identifier.in_(artifact_iris_in_order))
        )
        iri_to_artifact_id = {iri: aid for aid, iri in rs.all()}

        # Edges: Artifact -> derivedFromDocument -> Document AND
        #        Document -> hasIntelligenceArtifact -> Artifact (inverse).
        table_edges: list[dict[str, Any]] = []
        for airi, doc_id in artifact_to_doc_id:
            aid = iri_to_artifact_id.get(airi)
            if aid is None:
                continue
            # Forward edge.
            table_edges.append({
                "source_node_type": "intelligence_artifact",
                "source_node_id": aid,
                "target_node_type": "document",
                "target_node_id": doc_id,
                "predicate_iri": VIAO_DERIVED_FROM_DOCUMENT,
                "predicate_label": "viao:derivedFromDocument",
                "relationship_type": "derivedFromDocument",
                "relationship_source": "DOCUMENT_EXTRACTION",
                "is_authoritative": True,
                "source_document_id": doc_id,
                "source_chunk_id": None,
                "source_artifact_id": aid,
                "graph_version": gv,
                "extra_metadata": {},
            })
            # Inverse edge.
            table_edges.append({
                "source_node_type": "document",
                "source_node_id": doc_id,
                "target_node_type": "intelligence_artifact",
                "target_node_id": aid,
                "predicate_iri": VIAO_HAS_INTELLIGENCE_ARTIFACT,
                "predicate_label": "viao:hasIntelligenceArtifact",
                "relationship_type": "hasIntelligenceArtifact",
                "relationship_source": "DOCUMENT_EXTRACTION",
                "is_authoritative": True,
                "source_document_id": doc_id,
                "source_chunk_id": None,
                "source_artifact_id": aid,
                "graph_version": gv,
                "extra_metadata": {},
            })

        for i in range(0, len(table_edges), 500):
            await session.execute(insert_relationships(table_edges[i : i + 500]))
        await _clear_tables_pending(session, extracted)

    summary.tables_inserted = len(artifact_payloads)
    print(
        f"[ingest][tables] inserted {summary.tables_inserted} "
        f"StructuredTable artifact(s) "
        f"(extract cost ${summary.table_extract_cost_usd:.4f})"
    )

    summary.edges_inserted += len(table_edges)
    print(f"[ingest][tables] inserted {len(table_edges)} table<->doc edge(s)")


async def _clear_tables_pending(session: Any, doc_ids: list[Any]) -> None:
    await session.execute(text(
        "UPDATE graphrag.documents SET extra_metadata = extra_metadata - 'tables_pending' WHERE id = ANY(:ids)"),
        {"ids": doc_ids})
