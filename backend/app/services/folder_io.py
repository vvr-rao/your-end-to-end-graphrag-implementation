"""Read and write the canonical version-folder layout.

A version folder always contains:
    merged.owl       Protégé-readable RDF/XML
    merged.json      canonical dict-of-dicts; the source of truth
    merged.exported.owl.gz  untouched copy of the merged.owl we wrote
    export.json      sha256 of the three files above
    manifest.json    operation, parent_version, inputs, model IDs
    stats.json       class/property/instance counts
    llm_audit.jsonl  per-LLM-call audit (empty for `merge`)
    prompt_outputs/  raw LLM responses, optional (omitted for `merge`)
"""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path
from typing import Any

MERGED_JSON = "merged.json"
MERGED_OWL = "merged.owl"
EXPORTED_OWL = "merged.exported.owl.gz"
EXPORT_RECORD = "export.json"
MANIFEST = "manifest.json"
STATS = "stats.json"


def load_version_folder(folder: Path) -> dict[str, Any]:
    """Read the canonical loaded-ontology dict from a version folder.

    Always merged.json. When the user edited merged.owl (in Protégé, say), this
    raises `OntologyEditsFound`, which lists the edits and how to apply them:
    a step must never run on an ontology that silently lacks them.
    """
    from backend.app.services.ontology_edits import require_no_edits

    data = read_merged_json(folder)
    require_no_edits(folder)
    return data


def read_merged_json(folder: Path) -> dict[str, Any]:
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a version folder: {folder}")
    json_path = folder / MERGED_JSON
    if not json_path.exists():
        raise FileNotFoundError(
            f"{json_path} missing. Re-run the parent operation; {MERGED_OWL} alone cannot replace it."
        )
    return json.loads(json_path.read_text(encoding="utf-8"))


def write_merged_json(version_dir: Path, loaded_ontology: dict[str, Any]) -> Path:
    """Stream the ontology dict to disk. Using `json.dump(obj, file_handle)`
    instead of `path.write_text(json.dumps(obj))` avoids materializing the
    full JSON STRING in memory before writing -- for HP-scale merges that
    string is ~180 MB and used to OOM-kill the process on 2.7 GB machines."""
    path = version_dir / MERGED_JSON
    with path.open("w", encoding="utf-8") as fh:
        json.dump(loaded_ontology, fh, indent=2, default=str)
    return path


def save_ontology(folder: Path, loaded_ontology: dict[str, Any], *, consume: bool = False) -> None:
    """Write merged.json and merged.owl, keep an untouched copy of the OWL and
    record the hashes, so that later edits to merged.owl are found.

    `consume` empties the dict while the OWL is written (it is persisted by
    then); on a 2.7 GB machine a large merge does not fit otherwise."""
    from backend.app.services import ontology_export, versioning

    json_path = write_merged_json(folder, loaded_ontology)
    owl = ontology_export.write_owl(loaded_ontology, folder / MERGED_OWL, consume_dict=consume)
    copy = folder / EXPORTED_OWL
    with owl.open("rb") as src, copy.open("wb") as raw, gzip.GzipFile("", "wb", fileobj=raw, mtime=0) as dst:
        shutil.copyfileobj(src, dst)
    (folder / EXPORT_RECORD).write_text(
        json.dumps({p.name: versioning.sha256_of_file(p) for p in (json_path, owl, copy)}, indent=2), encoding="utf-8")


def read_export_record(folder: Path) -> dict[str, str]:
    path = folder / EXPORT_RECORD
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def read_manifest(folder: Path) -> dict[str, Any]:
    path = folder / MANIFEST
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def count_entities(loaded_ontology: dict[str, Any]) -> dict[str, int]:
    return {
        "classes": len(loaded_ontology.get("classes_dict", {})),
        "object_properties": len(loaded_ontology.get("object_properties_dict", {})),
        "data_properties": len(loaded_ontology.get("data_properties_dict", {})),
        "instances": len(loaded_ontology.get("instances_dict", {})),
    }
