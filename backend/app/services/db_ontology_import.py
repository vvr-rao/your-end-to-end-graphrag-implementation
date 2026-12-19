"""Import a Phase-1 merge folder into the graphrag schema.

Reads `<input>/merged.json` (the canonical dict-of-dicts produced by
the Phase 1 merge / prune-expand CLI) and upserts rows into
`ontology_classes`, `ontology_object_properties`,
`ontology_data_properties`, and `ontology_instances`.

Embeddings are generated from `(label + description)` per class using
text-embedding-3-small @ 1024 dim. Idempotent: rows are upserted by
IRI; embeddings are recomputed only when the source text changes. Classes,
properties and instances that are no longer in the folder are removed; see
`ontology_removals` for classes that entities or tables use.

Embeddings are made first, then everything is written in ONE transaction: a
load that fails or is killed leaves the database as it was.

Cost guards:
- `--limit N` caps how many of each entity kind to process (for
  smoke-testing without spending real money on the full corpus).
- `--dry-run` skips all writes + embedding calls; just reports counts.
"""
from __future__ import annotations

import asyncio
import hashlib
import time
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select, text, update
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
from backend.app.services import folder_io
from backend.app.services.embeddings import Embedder
from backend.app.services.ontology_removals import (
    KEEP,
    apply_removals,
    decide,
    find_removed,
    put_back,
)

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
    classes_removed: int = 0
    entities_moved: int = 0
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
    removed_class_choices: dict[str, str] | None = None,
) -> ImportSummary:
    """Driver. Reads `<input_folder>/merged.json` and writes to the DB.

    `removed_class_choices`: class address (or "all") -> "keep", "parent" or a
    parent's address, for classes that are in use but not in the folder.

    `limit` (default None = all) caps each entity kind. Useful for smoke
    tests: `--limit 5` writes only 5 of each (classes, properties, instances).
    """
    merged_path = input_folder / "merged.json"
    if not merged_path.exists():
        raise FileNotFoundError(merged_path)

    merged = _strip_nul(folder_io.load_version_folder(input_folder))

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

    removed, decisions = [], {}
    if limit is None:
        async with session_scope() as session:
            removed = await find_removed(session, classes)
        decisions = decide(removed, classes, removed_class_choices or {})
        if KEEP in decisions.values():
            folder = put_back(input_folder, removed, decisions)
            print(f"[db-import] the kept class(es) are back in the ontology. Use this folder from now on: {folder}")
            return await import_ontology_folder(
                folder, removed_class_choices={k: v for k, v in decisions.items() if v != KEEP})

    embedder = Embedder()
    await ensure_embedding_model(embedder)

    # Batch size for the multi-row UPSERTs. 100 keeps the SQL string +
    # parameter list well under any pooler limit.
    UPSERT_BATCH = 100

    async def _upsert_batched(
        session, Model, payloads: list[dict[str, Any]], label: str, quiet: bool = False
    ) -> None:
        """Multi-row INSERT...ON CONFLICT DO UPDATE in batches of UPSERT_BATCH."""
        for at in range(0, len(payloads), UPSERT_BATCH):
            chunk = payloads[at : at + UPSERT_BATCH]
            # `excluded.<col>` references the values that WOULD have been
            # inserted -- each conflicted row gets its own proposed values back.
            stmt = pg_insert(Model).values(chunk)
            await session.execute(stmt.on_conflict_do_update(
                index_elements=["iri"],
                set_={c: getattr(stmt.excluded, c) for c in chunk[0] if c != "iri"},
            ))
            done = at + len(chunk)
            if not quiet and (done % (UPSERT_BATCH * 10) == 0 or done == len(payloads)):
                print(f"[db-import] {label}: {done}/{len(payloads)} upserted")

    # ---- Embeddings, before anything is written ----
    # Only for classes that are new or whose embedded text changed. Vectors are
    # kept as float32 arrays (4 KB each): as Python lists, 25k of them took
    # ~800 MB and OOM-killed the process on 2.7 GB machines.
    vectors: dict[str, array] = {}
    same_text: set[str] = set()      # changed, but not in what is embedded
    unchanged = 0
    iris = list(classes)
    for at in range(0, len(iris), 500):
        async with session_scope() as session:
            stored = {iri: (rec, has) for iri, rec, has in (await session.execute(
                select(OntologyClass.iri, OntologyClass.extra_metadata, OntologyClass.embedding.isnot(None))
                .where(OntologyClass.iri.in_(iris[at : at + 500])))).all()}
        for iri in iris[at : at + 500]:
            old, has_vector = stored.get(iri, (None, False))
            if has_vector and old == classes[iri]:
                unchanged += 1
            elif has_vector and _build_embed_text(old or {}) == _build_embed_text(classes[iri]):
                same_text.add(iri)
            elif _build_embed_text(classes[iri]):
                vectors[iri] = array("f")
    if unchanged:
        print(f"[db-import] {unchanged:,} class(es) are already loaded and unchanged")
    to_embed = list(vectors)
    _t0 = time.time()
    for at in range(0, len(to_embed), 500):
        part = to_embed[at : at + 500]
        for iri, vec in zip(part, await embedder.embed([_build_embed_text(classes[i]) for i in part]), strict=True):
            vectors[iri] = array("f", vec)
        _done, _elapsed = at + len(part), time.time() - _t0
        print(
            f"[db-import]   {_done:,}/{len(to_embed):,} classes "
            f"({100 * _done / len(to_embed):.0f}%) embedded, ${embedder.total_cost_usd:.4f}, "
            f"~{_elapsed / _done * (len(to_embed) - _done):.0f}s left"
        )
    summary.classes_embedded = len(to_embed)

    def _class_row(iri: str) -> dict[str, Any]:
        rec = classes[iri]
        return {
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
            "extra_metadata": rec,
        }

    async def _write(session) -> None:
        for at in range(0, len(to_embed), UPSERT_BATCH):
            await _upsert_batched(session, OntologyClass, [
                {**_class_row(i), "embedding": vectors[i].tolist()} for i in to_embed[at : at + UPSERT_BATCH]
            ], "classes", quiet=True)
        await _upsert_batched(session, OntologyClass, [_class_row(i) for i in sorted(same_text)], "changed classes")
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
            await _upsert_batched(session, Model, payloads, label)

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
            await _upsert_batched(session, OntologyInstance, payloads, "instances")

        if limit is None:
            await _remove_missing(session, obj_props, data_props, instances)
            summary.entities_moved = await apply_removals(session, removed, decisions)
            summary.classes_removed = len(removed)
            if removed:
                print(f"[db-import] removed {len(removed)} class(es) no longer in the ontology; "
                      f"{summary.entities_moved} entities moved to a parent class")
        # subClassOf + equivalentClass rows tagged source='ONTOLOGY', replacing the
        # ones from the last import. Disjointness is deferred -- the owlready2 dump
        # represents it as an AllDisjoint(...) opaque repr which needs a separate parser.
        summary.edges_materialized = await _materialize_ontology_edges(session, classes)
        await _apply_primary_classes(session, classes)
        print(f"[db-import] bumped graph_version -> {await bump_version(session)}")

    # One transaction, tried again as a whole when the connection drops (the
    # Supabase pooler does that now and then).
    for _attempt in range(4):
        try:
            async with session_scope() as session:
                await _write(session)
            break
        except Exception as _exc:
            if _attempt == 3 or not _connection_lost(_exc):
                raise
            print(f"[db-import] connection lost ({type(_exc).__name__}); writing again, try {_attempt + 2} of 4")
            await asyncio.sleep(2 ** _attempt)

    summary.cost_usd = embedder.total_cost_usd
    print(
        f"[db-import] DONE: embedded={summary.classes_embedded} class(es), "
        f"edges={summary.edges_materialized}, "
        f"cost=${summary.cost_usd:.4f}, tokens={embedder.total_tokens:,}"
    )
    return summary


def _connection_lost(exc: BaseException) -> bool:
    return bool(getattr(exc, "connection_invalidated", False)) or isinstance(exc, (ConnectionError, TimeoutError, OSError))


async def _remove_missing(session, *kept: dict[str, Any]) -> None:
    """Properties and instances the ontology no longer has. Nothing points at them."""
    for Model, records in zip((OntologyObjectProperty, OntologyDataProperty, OntologyInstance), kept, strict=True):
        await session.execute(
            text(f"DELETE FROM graphrag.{Model.__tablename__} WHERE NOT (iri = ANY(:keep))"), {"keep": list(records)})


async def _apply_primary_classes(session, classes_dict: dict[str, Any]) -> int:
    """Set `ontology_classes.primary_class_id` from the merge's
    `primary_class_iri` (source-class equivalence groups) and clear it on every
    other class. Separate from the upsert, which skips unchanged classes.
    Returns the number of secondary classes pointed at a primary."""
    pairs = [
        (iri, rec.get("primary_class_iri"))
        for iri, rec in classes_dict.items()
        if isinstance(rec, dict) and rec.get("primary_class_iri")
        and rec.get("primary_class_iri") != iri
    ]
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


async def _materialize_ontology_edges(session, classes_dict: dict[str, Any]) -> int:
    """Write rdfs:subClassOf + owl:equivalentClass rows into
    `graph_relationships` with relationship_source='ONTOLOGY'.

    Only edges where BOTH endpoints exist in `ontology_classes` are
    written -- external/primitive parents (owl:Thing, classes not
    loaded) are silently skipped. Existing ONTOLOGY-source rows are
    deleted first so the import is idempotent.

    Returns the number of edge rows inserted.
    """
    # Pull current_id ← iri map for all loaded classes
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
    await session.execute(
        delete(GraphRelationship).where(
            GraphRelationship.relationship_source == "ONTOLOGY"
        )
    )

    for batch_idx in range(0, len(payloads), BATCH):
        chunk = payloads[batch_idx : batch_idx + BATCH]
        await session.execute(insert_relationships(chunk))
        done = min(batch_idx + BATCH, len(payloads))
        if done % (BATCH * 4) == 0 or done == len(payloads):
            print(f"[db-import] edges: {done}/{len(payloads)} written")

    return len(payloads)
