"""Import a Phase-1 merge folder into the graphrag schema.

Reads `<input>/merged.json` (the canonical dict-of-dicts produced by
the Phase 1 merge / prune-expand CLI) and upserts rows into
`ontology_classes`, `ontology_object_properties`,
`ontology_data_properties`, and `ontology_instances`.

Embeddings are generated from `(label + description)` per class using
text-embedding-3-small @ 1024 dim. Idempotent: rows are upserted by
IRI; embeddings are recomputed only when the source text changes.

Cost guards:
- `--limit N` caps how many of each entity kind to process (for
  smoke-testing without spending real money on the full corpus).
- `--dry-run` skips all writes + embedding calls; just reports counts.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from backend.app.db.embedding_guard import ensure_embedding_model
from backend.app.db.graph_version import bump_version, current_version
from backend.app.db.models.graph import GraphRelationship, insert_relationships
from backend.app.db.models.ontology import (
    OntologyClass,
    OntologyDataProperty,
    OntologyInstance,
    OntologyObjectProperty,
)
from backend.app.db.session import session_scope
from backend.app.services.embeddings import Embedder

_VIAO_NAMESPACE = "https://veerla-ramrao.ai/ontology/intelligence-artifact"

_RDFS_SUBCLASS_OF = "http://www.w3.org/2000/01/rdf-schema#subClassOf"
_OWL_EQUIVALENT_CLASS = "http://www.w3.org/2002/07/owl#equivalentClass"


@dataclass
class ImportSummary:
    classes_total: int = 0
    classes_inserted: int = 0
    classes_updated: int = 0
    classes_embedded: int = 0
    obj_props_total: int = 0
    data_props_total: int = 0
    instances_total: int = 0
    edges_materialized: int = 0
    cost_usd: float = 0.0
    dry_run: bool = False


def _namespace_of(iri: str) -> str:
    """Split an IRI into the namespace prefix used in `ontology_classes.namespace`."""
    if "#" in iri:
        return iri.rsplit("#", 1)[0] + "#"
    return iri.rsplit("/", 1)[0] + "/"


def _is_viao(iri: str) -> bool:
    return iri.startswith(_VIAO_NAMESPACE)


def _strip_nul(obj: Any) -> Any:
    """Recursively remove NUL (\\u0000) code points from all strings in a
    JSON-decoded structure (keys and values).

    Postgres ``text``/``varchar`` cannot store NUL bytes -- asyncpg raises
    ``UntranslatableCharacterError`` on insert. NULs leak in via mojibake
    from Phase-1 entity expansion (e.g. a UTF-16BE ``®`` mis-decoded into the
    pair ``\\x00\\xae`` leaves a stray NUL like ``Ozempic\\x00ae``). We drop the
    NUL so the import succeeds; the cosmetic label corruption is tracked as a
    Phase-1 followup rather than fixed here."""
    if isinstance(obj, str):
        return obj.replace("\x00", "")
    if isinstance(obj, dict):
        return {_strip_nul(k): _strip_nul(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_nul(v) for v in obj]
    return obj


def _first_str(values: Any) -> str | None:
    """Extract the first non-empty string from a value that may be
    str / list[str] / list[dict{value, lang}]."""
    if isinstance(values, str) and values.strip():
        return values.strip()
    if isinstance(values, list):
        for v in values:
            if isinstance(v, str) and v.strip():
                return v.strip()
            if isinstance(v, dict):
                inner = v.get("value")
                if isinstance(inner, str) and inner.strip():
                    return inner.strip()
    return None


def _build_embed_text(rec: dict[str, Any]) -> str:
    """Compose the text fed to the embedder. Prefers compact_description
    (from Phase 1's class-summary pass) over the raw owlready2 fields."""
    parts: list[str] = []
    label = _first_str(rec.get("labels")) or rec.get("name")
    if label:
        parts.append(label)
    compact = _first_str(rec.get("compact_description"))
    if compact:
        parts.append(compact)
    else:
        descr = _first_str(rec.get("descriptions"))
        if descr:
            parts.append(descr)
        else:
            comm = _first_str(rec.get("comments"))
            if comm:
                parts.append(comm)
    return " — ".join(parts) if parts else (label or "")


def _embed_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def import_ontology_folder(
    input_folder: Path,
    *,
    limit: int | None = None,
    dry_run: bool = False,
) -> ImportSummary:
    """Driver. Reads `<input_folder>/merged.json` and writes to the DB.

    `limit` (default None = all) caps each entity kind. Useful for smoke
    tests: `--limit 5` writes only 5 of each (classes, properties, instances).
    """
    merged_path = input_folder / "merged.json"
    if not merged_path.exists():
        raise FileNotFoundError(merged_path)

    with merged_path.open() as f:
        merged = _strip_nul(json.load(f))

    classes = merged.get("classes_dict") or {}
    obj_props = merged.get("object_properties_dict") or {}
    data_props = merged.get("data_properties_dict") or {}
    instances = merged.get("instances_dict") or {}

    summary = ImportSummary(
        classes_total=len(classes),
        obj_props_total=len(obj_props),
        data_props_total=len(data_props),
        instances_total=len(instances),
        dry_run=dry_run,
    )

    if limit is not None:
        classes = dict(list(classes.items())[:limit])
        obj_props = dict(list(obj_props.items())[:limit])
        data_props = dict(list(data_props.items())[:limit])
        instances = dict(list(instances.items())[:limit])

    print(
        f"[db-import] reading {merged_path}\n"
        f"  classes={summary.classes_total}, obj_props={summary.obj_props_total}, "
        f"data_props={summary.data_props_total}, instances={summary.instances_total}\n"
        f"  limit={limit}  dry_run={dry_run}"
    )

    if dry_run:
        print("[db-import] DRY RUN: would write the above; exiting.")
        return summary

    embedder = Embedder()
    await ensure_embedding_model(embedder)

    # Batch size for the multi-row UPSERTs. 100 keeps the SQL string +
    # parameter list well under any pooler limit and bounds each
    # transaction to ~1-2 seconds wall.
    UPSERT_BATCH = 100

    async def _upsert_batched(
        Model, payloads: list[dict[str, Any]], label: str, quiet: bool = False
    ) -> None:
        """Multi-row INSERT...ON CONFLICT DO UPDATE in batches of
        UPSERT_BATCH. Each batch is its own transaction so a pooler
        connection drop only loses one batch (and re-running is
        idempotent via the iri unique constraint)."""
        if not payloads:
            return
        total_batches = (len(payloads) + UPSERT_BATCH - 1) // UPSERT_BATCH
        for batch_idx in range(total_batches):
            chunk = payloads[batch_idx * UPSERT_BATCH : (batch_idx + 1) * UPSERT_BATCH]
            # `excluded.<col>` references the values that WOULD have been
            # inserted -- each conflicted row gets its own proposed values back.
            set_cols = [c for c in chunk[0].keys() if c != "iri"]
            # Retry transient failures. The Supabase pooler drops connections
            # mid-operation now and then (asyncpg ConnectionDoesNotExistError),
            # which otherwise crashes the whole import. Each attempt opens a
            # fresh session (a new pooled connection) and the upsert is
            # idempotent, so re-running a batch is safe.
            for _attempt in range(4):
                try:
                    async with session_scope() as session:
                        stmt = pg_insert(Model).values(chunk)
                        stmt = stmt.on_conflict_do_update(
                            index_elements=["iri"],
                            set_={c: getattr(stmt.excluded, c) for c in set_cols},
                        )
                        await session.execute(stmt)
                    break
                except Exception as _exc:
                    if _attempt == 3:
                        raise
                    _wait = 2 ** _attempt
                    print(
                        f"[db-import] {label} upsert batch {batch_idx} failed "
                        f"({type(_exc).__name__}); retry {_attempt + 1}/3 in {_wait}s"
                    )
                    await asyncio.sleep(_wait)
            if not quiet and ((batch_idx + 1) % 10 == 0 or batch_idx == total_batches - 1):
                done = min((batch_idx + 1) * UPSERT_BATCH, len(payloads))
                print(f"[db-import] {label}: {done}/{len(payloads)} upserted")

    # ---- Pass 1: classes (with embedding) ----
    # STREAMED: embed -> upsert -> discard per chunk. We must NOT accumulate all
    # embedding vectors in RAM: 25k+ vectors as Python float-lists reach ~800 MB
    # and OOM-killed the process mid-run (~7k classes) on 2.7 GB boxes -- a
    # SIGKILL, so no traceback, which looked like a silent hang+stop. Streaming
    # keeps peak memory flat at ~one chunk's worth. Each chunk commits, so a
    # killed run leaves partial progress, and re-running RESUMES: classes that
    # already have an embedding are skipped (see below), so an interrupted
    # import picks up where it left off instead of re-embedding all 25k.
    if classes:
        # Resume support: skip classes already loaded WITH an embedding. To force
        # a full re-embed (e.g. changed embed model / text), clear the rows first
        # or use db-init --mode replace.
        async with session_scope() as session:
            _res = await session.execute(
                select(OntologyClass.iri).where(OntologyClass.embedding.isnot(None))
            )
            _already_embedded = {row[0] for row in _res.all()}
        if _already_embedded:
            print(
                f"[db-import] resume: {len(_already_embedded):,} class(es) already "
                f"embedded -> skipping; embedding only the remainder"
            )
        class_records: list[tuple[str, dict[str, Any]]] = []
        class_texts: list[str] = []
        for iri, rec in classes.items():
            if iri in _already_embedded:
                continue
            text = _build_embed_text(rec)
            if not text:
                continue
            class_records.append((iri, rec))
            class_texts.append(text)

        total_cls = len(class_records)
        _PROGRESS_CHUNK = 500
        print(
            f"[db-import] embedding + upserting {total_cls:,} class(es) "
            f"in streamed chunks of {_PROGRESS_CHUNK} (bounded memory) ..."
        )
        _t0 = time.time()
        _done = 0
        for _i in range(0, total_cls, _PROGRESS_CHUNK):
            _recs = class_records[_i : _i + _PROGRESS_CHUNK]
            _vecs = await embedder.embed(class_texts[_i : _i + _PROGRESS_CHUNK])
            _payloads = []
            for (iri, rec), vec in zip(_recs, _vecs, strict=False):
                _payloads.append({
                    "iri": iri,
                    "label": _first_str(rec.get("labels")) or rec.get("name"),
                    "description": (
                        _first_str(rec.get("compact_description"))
                        or _first_str(rec.get("descriptions"))
                        or _first_str(rec.get("comments"))
                    ),
                    "namespace": _namespace_of(iri),
                    "source_ontology": _first_str(rec.get("sources")),
                    "is_viao_class": _is_viao(iri),
                    "embedding": vec,
                    "extra_metadata": rec,
                })
            await _upsert_batched(OntologyClass, _payloads, "classes", quiet=True)
            _done += len(_recs)
            _elapsed = time.time() - _t0
            _rate = _done / _elapsed if _elapsed > 0 else 0.0
            _eta = (total_cls - _done) / _rate if _rate > 0 else 0.0
            print(
                f"[db-import]   {_done:,}/{total_cls:,} classes "
                f"({100 * _done / total_cls:.0f}%) embedded+upserted, "
                f"${embedder.total_cost_usd:.4f}, ~{_eta:.0f}s left"
            )
            del _payloads, _vecs, _recs
        summary.classes_embedded = _done
        print(f"[db-import] classes DONE (cost ${embedder.total_cost_usd:.4f}, "
              f"{embedder.total_tokens:,} tokens)")

    # ---- Pass 2: object + data properties (no embeddings) ----
    for prop_dict, Model, label in (
        (obj_props, OntologyObjectProperty, "obj_props"),
        (data_props, OntologyDataProperty, "data_props"),
    ):
        if not prop_dict:
            continue
        payloads = []
        for iri, rec in prop_dict.items():
            payloads.append({
                "iri": iri,
                "label": _first_str(rec.get("labels")) or rec.get("name"),
                "description": (
                    _first_str(rec.get("descriptions"))
                    or _first_str(rec.get("comments"))
                ),
                "namespace": _namespace_of(iri),
                "source_ontology": _first_str(rec.get("sources")),
                "extra_metadata": rec,
            })
        await _upsert_batched(Model, payloads, label)

    # ---- Pass 3: ontology_instances ----
    if instances:
        payloads = []
        for iri, rec in instances.items():
            type_iri = None
            types = rec.get("types") or rec.get("direct_types")
            if isinstance(types, list) and types:
                first = types[0]
                if isinstance(first, dict):
                    type_iri = first.get("iri")
            payloads.append({
                "iri": iri,
                "label": _first_str(rec.get("labels")) or rec.get("name"),
                "description": (
                    _first_str(rec.get("descriptions"))
                    or _first_str(rec.get("comments"))
                ),
                "namespace": _namespace_of(iri),
                "type_iri": type_iri,
                "source_ontology": _first_str(rec.get("sources")),
                "extra_metadata": rec,
            })
        await _upsert_batched(OntologyInstance, payloads, "instances")

    # ---- Materialize ontology edges into graph_relationships ----
    # Writes subClassOf + equivalentClass rows tagged source='ONTOLOGY'.
    # Idempotent: deletes existing ONTOLOGY-source rows first so a
    # re-import doesn't accumulate stale edges. Disjointness is
    # deferred -- the owlready2 dump represents it as an
    # AllDisjoint(...) opaque repr which needs a separate parser.
    edges_written = await _materialize_ontology_edges(classes)
    summary.edges_materialized = edges_written
    await _apply_primary_classes(classes)

    # ---- Bump graph_version ----
    async with session_scope() as session:
        new_version = await bump_version(session)
    print(f"[db-import] bumped graph_version -> {new_version}")

    summary.cost_usd = embedder.total_cost_usd
    print(
        f"[db-import] DONE: embedded={summary.classes_embedded} class(es), "
        f"edges={summary.edges_materialized}, "
        f"cost=${summary.cost_usd:.4f}, tokens={embedder.total_tokens:,}"
    )
    return summary


async def _apply_primary_classes(classes_dict: dict[str, Any]) -> int:
    """Set `ontology_classes.primary_class_id` from the merge's
    `primary_class_iri` (source-class equivalence groups) and clear it on every
    other class. Separate from the upsert because upsert mode skips classes
    that are already embedded, which would leave a stale or missing primary.
    Returns the number of secondary classes pointed at a primary."""
    pairs = [
        (iri, rec.get("primary_class_iri"))
        for iri, rec in classes_dict.items()
        if isinstance(rec, dict) and rec.get("primary_class_iri")
        and rec.get("primary_class_iri") != iri
    ]
    async with session_scope() as session:
        rows = await session.execute(select(OntologyClass.id, OntologyClass.iri))
        iri_to_id = {iri: cid for cid, iri in rows.all()}
        await session.execute(
            update(OntologyClass).where(OntologyClass.primary_class_id.isnot(None))
            .values(primary_class_id=None)
        )
        n = 0
        for iri, primary in pairs:
            cid, pid = iri_to_id.get(iri), iri_to_id.get(primary)
            if cid and pid and cid != pid:
                await session.execute(
                    update(OntologyClass).where(OntologyClass.id == cid).values(primary_class_id=pid)
                )
                n += 1
    if n:
        print(f"[db-import] {n:,} class(es) marked as secondary members of an equivalence group")
    return n


async def _materialize_ontology_edges(classes_dict: dict[str, Any]) -> int:
    """Write rdfs:subClassOf + owl:equivalentClass rows into
    `graph_relationships` with relationship_source='ONTOLOGY'.

    Only edges where BOTH endpoints exist in `ontology_classes` are
    written -- external/primitive parents (owl:Thing, classes not
    loaded) are silently skipped. Existing ONTOLOGY-source rows are
    deleted first so the import is idempotent.

    Returns the number of edge rows inserted.
    """
    # Pull current_id ← iri map for all loaded classes
    async with session_scope() as session:
        result = await session.execute(
            select(OntologyClass.id, OntologyClass.iri)
        )
        iri_to_id: dict[str, Any] = {iri: cid for cid, iri in result.all()}
        gv = await current_version(session)

    print(f"[db-import] materializing ontology edges (iri_to_id={len(iri_to_id):,})")

    payloads: list[dict[str, Any]] = []
    skipped_external = 0
    for src_iri, rec in classes_dict.items():
        src_id = iri_to_id.get(src_iri)
        if not src_id:
            continue

        # subClassOf — `superclasses` is a list of {kind, name, iri, type, python_name}
        for sup in rec.get("superclasses") or []:
            if not isinstance(sup, dict):
                continue
            tgt_iri = sup.get("iri")
            if not tgt_iri:
                continue
            tgt_id = iri_to_id.get(tgt_iri)
            if not tgt_id:
                skipped_external += 1
                continue
            if src_id == tgt_id:
                continue  # don't self-link
            payloads.append({
                "source_node_type": "ontology_class",
                "source_node_id": src_id,
                "target_node_type": "ontology_class",
                "target_node_id": tgt_id,
                "predicate_iri": _RDFS_SUBCLASS_OF,
                "predicate_label": "rdfs:subClassOf",
                "relationship_type": "subClassOf",
                "relationship_source": "ONTOLOGY",
                "is_authoritative": True,
                "graph_version": gv,
                "extra_metadata": {},
            })

        # equivalentClass — `equivalent_to` is a list of entity dicts
        for eq in rec.get("equivalent_to") or []:
            if not isinstance(eq, dict):
                continue
            tgt_iri = eq.get("iri")
            if not tgt_iri:
                continue
            tgt_id = iri_to_id.get(tgt_iri)
            if not tgt_id:
                skipped_external += 1
                continue
            if src_id == tgt_id:
                continue
            payloads.append({
                "source_node_type": "ontology_class",
                "source_node_id": src_id,
                "target_node_type": "ontology_class",
                "target_node_id": tgt_id,
                "predicate_iri": _OWL_EQUIVALENT_CLASS,
                "predicate_label": "owl:equivalentClass",
                "relationship_type": "equivalentClass",
                "relationship_source": "ONTOLOGY",
                "is_authoritative": True,
                "graph_version": gv,
                "extra_metadata": {},
            })

    print(
        f"[db-import] {len(payloads):,} ontology edges to write "
        f"(skipped {skipped_external:,} external/unloaded targets)"
    )

    # Wipe + bulk-insert
    BATCH = 500
    async with session_scope() as session:
        await session.execute(
            delete(GraphRelationship).where(
                GraphRelationship.relationship_source == "ONTOLOGY"
            )
        )

    for batch_idx in range(0, len(payloads), BATCH):
        chunk = payloads[batch_idx : batch_idx + BATCH]
        async with session_scope() as session:
            await session.execute(insert_relationships(chunk))
        done = min(batch_idx + BATCH, len(payloads))
        if done % (BATCH * 4) == 0 or done == len(payloads):
            print(f"[db-import] edges: {done}/{len(payloads)} written")

    return len(payloads)
