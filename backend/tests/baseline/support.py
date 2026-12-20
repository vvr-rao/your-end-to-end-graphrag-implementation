"""Shared pieces of the baseline tests: snapshots, scripted model replies and a
local stand-in for the embedding model. Nothing here calls a provider."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

from backend.app.services.llm_router import ChatResult

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "backend" / "tests" / "fixtures" / "baseline"
SNAPSHOTS = DATA / "snapshots"


def check_snapshot(name: str, actual: Any) -> None:
    """Compare with the committed JSON. After an INTENDED change, rewrite it with
    YEGI_UPDATE_SNAPSHOTS=1 and review the diff."""
    path = SNAPSHOTS / f"{name}.json"
    text = json.dumps(actual, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    if os.environ.get("YEGI_UPDATE_SNAPSHOTS") == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    assert path.exists(), f"missing snapshot {path.name}; create it with YEGI_UPDATE_SNAPSHOTS=1"
    assert json.loads(text) == json.loads(path.read_text(encoding="utf-8")), (
        f"{path.name} changed. If intended, rerun with YEGI_UPDATE_SNAPSHOTS=1 and review the diff.")


class ScriptedReplies:
    """Hand-written model replies from a JSON file: a list of
    ``{"task", "contains": [...], "reply"}``. A request must match exactly one
    entry on its task and on text its prompt contains; anything else fails the
    test, so a new or changed request is noticed. These replies are invented,
    not recorded from a model."""

    def __init__(self, path: Path) -> None:
        self.entries = json.loads(path.read_text(encoding="utf-8"))
        self.calls: list[str] = []
        self.unexpected: list[str] = []
        self.system_prompts: dict[str, str] = {}

    async def chat(self, _router: Any, task: str, *, system: str, user: str, **_: Any) -> ChatResult:
        hits = [e for e in self.entries if e["task"] == task and all(c in user for c in e.get("contains", []))]
        if len(hits) != 1:
            # Callers may swallow exceptions, so the test also checks this list.
            self.unexpected.append(f"{task}: {len(hits)} matching replies for ...{user[-600:]}")
            raise AssertionError(self.unexpected[-1])
        self.calls.append(task)
        self.system_prompts[task] = hashlib.sha256(system.encode()).hexdigest()[:16]
        reply = hits[0]["reply"]
        if reply == "@same_as_input":  # a duplicate check that finds no duplicates
            reply = user.split("INPUT:\n", 1)[1].split("\n\nReturn", 1)[0]
        return ChatResult(text=reply if isinstance(reply, str) else json.dumps(reply), model="scripted",
                          provider="scripted", prompt_tokens=10, completion_tokens=5, cost_usd=0.0)


def word_vector(text: str, dim: int = 1024) -> list[float]:
    """Unit vector of the text's words, so texts that share words are close."""
    vec = [0.0] * dim
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        vec[int(hashlib.sha256(w.rstrip("s").encode()).hexdigest(), 16) % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in vec))
    if not norm:
        vec[0] = norm = 1.0
    return [x / norm for x in vec]


def use_word_vectors(monkeypatch: Any) -> None:
    from backend.app.services.embeddings import Embedder

    async def embed(_self: Any, texts: list[str]) -> list[list[float]]:
        return [word_vector(t) for t in texts]

    monkeypatch.setattr(Embedder, "__post_init__", lambda self: None)
    monkeypatch.setattr(Embedder, "embed", embed)


def use_shipped_config(monkeypatch: Any, tmp_path: Path) -> None:
    """The example config files and an empty cache, never the developer's own."""
    monkeypatch.setenv("APP_CONFIG_PATH", str(ROOT / "config" / "config.example.yaml"))
    monkeypatch.setenv("MODELS_CONFIG_PATH", str(ROOT / "config" / "models.example.yaml"))
    monkeypatch.setenv("GRAPHRAG_CACHE_ROOT", str(tmp_path / "cache"))


async def graph_summary(s: Any) -> dict[str, Any]:
    """What is in a graph, by name rather than by id, to compare two builds.
    `s`: a session or a connection."""
    from sqlalchemy import text

    out: dict[str, Any] = {}
    for t in ("ontology_classes", "ontology_object_properties", "ontology_data_properties", "ontology_instances",
              "documents", "chunks", "entities", "time_instances", "intelligence_artifacts"):
        out[t] = (await s.execute(text(f"SELECT count(*) FROM graphrag.{t}"))).scalar()
    out["relationships"] = {f"{r[0]}/{r[1]}": r[2] for r in (await s.execute(text(
        "SELECT relationship_source, relationship_type, count(*) FROM graphrag.graph_relationships GROUP BY 1, 2"))).all()}
    out["entity_edges"] = sorted(f"{a} | {p} | {b}" for a, p, b in (await s.execute(text(
        "SELECT a.name, r.predicate_label, b.name FROM graphrag.graph_relationships r "
        "JOIN graphrag.entities a ON a.id = r.source_node_id JOIN graphrag.entities b ON b.id = r.target_node_id "
        "WHERE r.source_node_type = 'entity' AND r.target_node_type = 'entity'"))).all())
    out["entities_by_class"] = sorted(f"{n} ({c})" for n, c in (await s.execute(text(
        "SELECT e.name, c.label FROM graphrag.entities e JOIN graphrag.ontology_classes c ON c.id = e.class_id"))).all())
    out["dates"] = sorted(r[0] for r in (await s.execute(text(
        "SELECT time_identifier FROM graphrag.time_instances"))).all())
    return out
