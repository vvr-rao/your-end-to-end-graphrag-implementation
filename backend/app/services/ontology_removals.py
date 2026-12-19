"""Classes that are in the database but no longer in the ontology being loaded.

Unused ones are removed. One that entities or tables use needs a decision: keep
it (it returns to the ontology, in a new folder) or move its users to a parent.
Entity addresses never change. Runs in the import's transaction.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import text

from backend.app.core.config import get_settings

KEEP, PARENT, ALL = "keep", "parent", "all"


class RemovedClassesInUse(RuntimeError):
    """The load needs a decision first. Nothing was changed."""


@dataclass
class RemovedClass:
    iri: str
    label: str
    record: dict[str, Any]
    entities: int
    links: int
    targets: list[str]   # nearest remaining ancestors

    @property
    def used(self) -> bool:
        return self.entities > 0 or self.links > 0


def _norm(label: str | None) -> str:
    return "".join(ch for ch in (label or "").lower() if ch.isalnum())


def _required_by_settings() -> dict[str, str]:
    """normalized label -> the setting that names it"""
    cfg = get_settings().app_config.get("extraction") or {}
    return {_norm(str(label)): f"extraction.{key}" for key in ("pinned_class_labels", "concept_class_roots")
            for label in cfg.get(key) or []}


def _parents(record: dict[str, Any]) -> list[str]:
    return [p["iri"] for p in record.get("superclasses") or [] if isinstance(p, dict) and p.get("iri")]


async def find_removed(session: Any, classes: dict[str, Any]) -> list[RemovedClass]:
    """`classes`: the ontology about to be loaded (address -> record)."""
    rows = (await session.execute(text("""
        SELECT c.iri, coalesce(c.label, c.iri) AS label, c.extra_metadata AS record,
          (SELECT count(*) FROM graphrag.entities e WHERE e.class_id = c.id) AS entities,
          (SELECT count(*) FROM graphrag.graph_relationships r
            WHERE r.relationship_source <> 'ONTOLOGY'
              AND ((r.target_node_type = 'ontology_class' AND r.target_node_id = c.id)
                OR (r.source_node_type = 'ontology_class' AND r.source_node_id = c.id))
              -- the type link of an entity counted above
              AND NOT (r.source_node_type = 'entity' AND EXISTS (
                SELECT 1 FROM graphrag.entities e WHERE e.id = r.source_node_id AND e.class_id = c.id))) AS links
        FROM graphrag.ontology_classes c WHERE NOT (c.iri = ANY(:keep)) ORDER BY c.iri"""),
        {"keep": list(classes)})).mappings().all()
    gone = {r["iri"]: r["record"] or {} for r in rows}

    def remaining_ancestors(iri: str) -> list[str]:
        found: list[str] = []
        level, seen = _parents(gone[iri]), {iri}
        while level and not found:
            found = [p for p in dict.fromkeys(level) if p in classes]
            seen.update(level)
            level = [g for p in level if p in gone for g in _parents(gone[p]) if g not in seen]
        return found

    return [RemovedClass(r["iri"], r["label"], r["record"] or {}, r["entities"], r["links"],
                         remaining_ancestors(r["iri"])) for r in rows]


def decide(removed: list[RemovedClass], classes: dict[str, Any], choices: dict[str, str]) -> dict[str, str]:
    """class -> KEEP or the class its entities move to, for every removed class
    in use. Raises when a decision is missing or not possible."""
    required = _required_by_settings()
    still = {_norm((rec.get("labels") or [rec.get("name")])[0]) for rec in classes.values()}
    problems = [f"{c.label} <{c.iri}> is named in the setting {required[_norm(c.label)]}. Put the class back, or "
                f"change the setting first."
                for c in removed if _norm(c.label) in required and _norm(c.label) not in still]
    unknown = set(choices) - {c.iri for c in removed} - {ALL}
    problems += [f"--removed-class names {iri}, which is not a class this load would remove" for iri in sorted(unknown)]
    out: dict[str, str] = {}
    for c in (c for c in removed if c.used):
        choice = choices.get(c.iri) or choices.get(ALL)
        uses = f"{c.entities} entities, {c.links} other links"
        if choice == KEEP:
            out[c.iri] = KEEP
        elif choice == PARENT and len(c.targets) == 1:
            out[c.iri] = c.targets[0]
        elif choice in c.targets:
            out[c.iri] = choice
        else:
            options = [f'--removed-class "{c.iri}={KEEP}"'] + [f'--removed-class "{c.iri}={t}"' for t in c.targets]
            why = "" if choice is None else f" ({choice!r} is not possible here)"
            problems.append(f"{c.label} <{c.iri}> was removed from the ontology but is in use ({uses}){why}. Keep the "
                            f"class, or move its users to a parent:\n      " + "\n      ".join(options))
    if problems:
        raise RemovedClassesInUse("The ontology was not loaded; the database is unchanged.\n  - "
                                  + "\n  - ".join(problems))
    return out


def put_back(folder: Path, removed: list[RemovedClass], decisions: dict[str, str]) -> Path:
    """A new version folder: the ontology in `folder` plus the kept classes."""
    from backend.app.services import folder_io, versioning

    data = folder_io.load_version_folder(folder)
    kept = [c for c in removed if decisions.get(c.iri) == KEEP]
    known = set(data["classes_dict"]) | {c.iri for c in kept}
    for c in kept:
        rec = dict(c.record)
        rec["superclasses"] = [p for p in rec.get("superclasses") or [] if p.get("iri") in known] or [
            {"kind": "entity", "name": t, "iri": t, "python_name": None, "type": "ThingClass"} for t in c.targets]
        data["classes_dict"][c.iri] = rec
    out = versioning.new_version_dir(folder.resolve().parent, "edited")
    folder_io.save_ontology(out, data)
    versioning.write_manifest(out, operation="edited", parent_version=folder,
                              extra={"changes": [f"class kept, the database uses it: <{c.iri}>" for c in kept]})
    versioning.write_stats(out, {"counts": folder_io.count_entities(data)})
    versioning.ensure_audit_log(out)
    return out


async def apply_removals(session: Any, removed: list[RemovedClass], decisions: dict[str, str]) -> int:
    """Move the users, then delete the classes. Returns how many entities moved."""
    moved = 0
    for c in removed:
        target = decisions.get(c.iri)
        if target:
            ids = {"old": c.iri, "new": target}
            res = await session.execute(text("""
                UPDATE graphrag.entities SET class_id = n.id,
                  extra_metadata = entities.extra_metadata || jsonb_build_object('moved_from_class', CAST(:old AS text))
                FROM graphrag.ontology_classes o, graphrag.ontology_classes n
                WHERE o.iri = :old AND n.iri = :new AND entities.class_id = o.id"""), ids)
            moved += res.rowcount
            for end in ("source", "target"):
                # A copy that already exists for the parent stays; the old one goes below.
                await session.execute(text(f"""
                    INSERT INTO graphrag.graph_relationships
                      (source_node_type, source_node_id, target_node_type, target_node_id, predicate_iri,
                       predicate_label, relationship_type, relationship_source, confidence, is_authoritative,
                       source_document_id, source_chunk_id, source_artifact_id, generation_run_id, graph_version,
                       extra_metadata, embedding)
                    SELECT source_node_type, {'n.id' if end == 'source' else 'source_node_id'}, target_node_type,
                       {'n.id' if end == 'target' else 'target_node_id'}, predicate_iri, predicate_label,
                       relationship_type, relationship_source, confidence, is_authoritative, source_document_id,
                       source_chunk_id, source_artifact_id, generation_run_id, graph_version, r.extra_metadata,
                       r.embedding
                    FROM graphrag.graph_relationships r, graphrag.ontology_classes o, graphrag.ontology_classes n
                    WHERE o.iri = :old AND n.iri = :new AND r.relationship_source <> 'ONTOLOGY'
                      AND r.{end}_node_type = 'ontology_class' AND r.{end}_node_id = o.id
                    ON CONFLICT DO NOTHING"""), ids)
    gone = {"gone": [c.iri for c in removed]}
    await session.execute(text("""
        DELETE FROM graphrag.graph_relationships r USING graphrag.ontology_classes c
        WHERE c.iri = ANY(:gone) AND ((r.source_node_type = 'ontology_class' AND r.source_node_id = c.id)
                                   OR (r.target_node_type = 'ontology_class' AND r.target_node_id = c.id))"""), gone)
    await session.execute(text("DELETE FROM graphrag.ontology_classes WHERE iri = ANY(:gone)"), gone)
    return moved
