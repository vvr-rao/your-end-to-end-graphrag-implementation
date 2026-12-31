"""Relate duplicate classes ACROSS source ontologies (prune-expand / expand-only).

`merge` unions classes only when their IRIs are identical, and Stage 3 dedup
only ever sees NEWLY proposed classes. So `foaf:Person` and OCRe's Person, or
`foaf:Organization` / `org:Organization` / OCRe's Organization, all reach the
graph as separate classes. Downstream that splits entities: pinned labels put
every same-label class on every extraction menu, the label index resolves a
new class's parent to whichever copy happens to come first, and retrieval
that seeds one copy never reaches the entities typed under the other.

This pass, run once on the loaded ontology before Stage 1:

  1. CANDIDATES -- pairs of classes from DIFFERENT namespaces that share a
     normalized label / local name, plus pairs whose "label: description"
     embeddings are at or above `threshold` cosine. Pairs already in one
     subClassOf chain are skipped (already related).
  2. DECLARED -- pairs the sources already link with owl:equivalentClass are
     equivalent without asking anyone.
  3. JUDGE -- the rest go to the `source_class_relation_judge` task, which
     answers equivalent / a_subclass_of_b / b_subclass_of_a / siblings (two
     kinds of one named parent) / related (connected, not a kind of) /
     unrelated. Decisions are disk-cached per pair (+ model + the rule asked),
     so re-runs on the same merge cost nothing.
  4. APPLY --
       equivalent -> reciprocal owl:equivalentClass; every group member gets
                     `primary_class_iri`. Primary order: IRI under
                     https://veerla-ramrao.ai/ > core ontology (in the
                     configured priority order) > domain ontology; ties: more
                     subclasses + attached properties, then IRI alphabetical.
       subclass   -> rdfs:subClassOf narrower -> broader, refused when it
                     would create a cycle or contradict owl:disjointWith.
       siblings / related / unrelated -> nothing (both kept, unlinked; the
                     reason and a sibling pair's common parent are reported).

Nothing is deleted: both classes stay, so the merge remains lossless. Stage 2
menus, the label index, prune, entity extraction and retrieval consult
`primary_class_iri` so they treat an equivalence group as one class.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

TASK = "source_class_relation_judge"
PRIMARY_KEY = "primary_class_iri"
VRR_PREFIX = "https://veerla-ramrao.ai/"
OWL_THING = "http://www.w3.org/2002/07/owl#Thing"
OWL_DISJOINT = "http://www.w3.org/2002/07/owl#disjointWith"

# Core ontology files in primary-preference order (scripts/merge_ontology.py
# CORE). Overridden by config.yaml `ontology.core_ontology_priority`.
DEFAULT_CORE_PRIORITY: tuple[str, ...] = (
    "viao_intelligence_artifact_ontology_v2.owl",
    "domain_concepts.owl",
    "foaf.rdf",
    "org.ttl",
    "geography_ontology.owl",
    "geography_features_extension.owl",
    "time.ttl",
    "skos.rdf",
)

SKOS_DEFINITION = "http://www.w3.org/2004/02/skos/core#definition"
RELATIONS = ("equivalent", "a_subclass_of_b", "b_subclass_of_a", "siblings", "related", "unrelated")


# ---------------------------------------------------------------- helpers


def _ref_iri(ref: Any) -> str | None:
    if isinstance(ref, dict):
        v = ref.get("iri")
        return v if isinstance(v, str) else None
    return ref if isinstance(ref, str) else None


def _ref(iri: str, rec: dict[str, Any] | None) -> dict[str, Any]:
    name = (rec or {}).get("name") or re.split(r"[#/]", iri.rstrip("/#"))[-1]
    return {"kind": "entity", "name": name, "iri": iri, "python_name": None, "type": "ThingClass"}


def class_label(iri: str, rec: dict[str, Any]) -> str:
    for lab in rec.get("labels") or []:
        v = lab.get("value") if isinstance(lab, dict) else lab
        if isinstance(v, str) and v.strip():
            return v.strip()
    name = rec.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return re.split(r"[#/]", iri.rstrip("/#"))[-1]


def _label_keys(iri: str, rec: dict[str, Any]) -> set[str]:
    keys = set()
    for lab in rec.get("labels") or []:
        v = lab.get("value") if isinstance(lab, dict) else lab
        if isinstance(v, str):
            keys.add(norm_key(v))
    name = rec.get("name")
    if isinstance(name, str):
        keys.add(norm_key(name))
    if not keys - {""}:
        keys.add(norm_key(re.split(r"[#/]", iri.rstrip("/#"))[-1]))
    return {k for k in keys if k}


def norm_key(label: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(label).lower())


def _words(label: str) -> str:
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", str(label)).replace("_", " ").lower().strip()


def class_description(rec: dict[str, Any], limit: int = 240) -> str:
    text = rec.get("compact_description")
    if not text:
        for field in ("definitions", "descriptions", "comments"):
            vals = rec.get(field) or []
            for v in vals:
                v = v.get("value") if isinstance(v, dict) else v
                if isinstance(v, str) and v.strip():
                    text = v.strip()
                    break
            if text:
                break
    if not text:  # FIBO and Commons define their classes with skos:definition only
        text = next((v.strip() for v in (rec.get("annotations") or {}).get(SKOS_DEFINITION) or []
                     if isinstance(v, str) and v.strip()), "")
    return (text or "")[:limit]


def namespace_of(iri: str, rec: dict[str, Any] | None = None) -> str:
    ns = (rec or {}).get("namespace")
    if isinstance(ns, str) and ns:
        return ns
    m = re.match(r"^(.*[#/])[^#/]*$", iri)
    return m.group(1) if m else iri


def _source_files(rec: dict[str, Any]) -> list[str]:
    """Provenance file names; 'OCRe.zip::OCRe.owl' contributes both parts."""
    out: list[str] = []
    for s in rec.get("sources") or []:
        for part in str(s).split("::"):
            out.append(Path(part).name)
    return out


def _source_key(source: str) -> str:
    """One source ontology: a file, or an archive's top folder ('x.zip::fibo/a/b.rdf'
    -> 'x.zip::fibo', so FIBO's many modules and namespaces count as one)."""
    archive, _, member = str(source).partition("::")
    name = Path(archive).name
    return f"{name}::{member.split('/')[0]}" if member else name


# Files that only annotate classes defined elsewhere: a prebuilt ontology's base
# writes the origin of every class and its links to the core ontologies into
# these (backend/app/prebuilt/catalog.base_files). They define nothing.
ANNOTATION_ONLY_SUFFIXES = ("-origins.owl", "-links.owl")
# A prebuilt ontology's additions define their own classes and only mention the
# base's (as parents, or linked), so they are the source of a class only alone.
ADDITIONS_FILE = "additions.owl"


def source_groups(classes: dict[str, Any]) -> dict[str, frozenset[str]]:
    """{iri: the source ontologies that define it}: a file, or an archive's top
    folder. Annotation-only files are left out. A class with no defining source
    falls back to its namespace (classes added by a build)."""
    out: dict[str, frozenset[str]] = {}
    for iri, rec in classes.items():
        if not isinstance(rec, dict):
            continue
        keys = {_source_key(x) for x in (rec.get("sources") or [])}
        keys = {k for k in keys if not k.endswith(ANNOTATION_ONLY_SUFFIXES)}
        if len(keys) > 1:
            keys.discard(ADDITIONS_FILE)
        out[iri] = frozenset(keys) or frozenset({"ns:" + namespace_of(iri, rec)})
    return out


def _same_source(groups: dict[str, frozenset[str]], a: str, b: str) -> bool:
    return bool(groups.get(a, frozenset()) & groups.get(b, frozenset()))


def superclass_iris(rec: dict[str, Any]) -> list[str]:
    return [i for i in (_ref_iri(s) for s in rec.get("superclasses") or []) if i]


def ancestors(classes: dict[str, Any], iri: str) -> set[str]:
    seen: set[str] = set()
    stack = list(superclass_iris(classes.get(iri) or {}))
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        stack.extend(superclass_iris(classes.get(p) or {}))
    return seen


def _equivalent_iris(rec: dict[str, Any]) -> set[str]:
    return {i for i in (_ref_iri(e) for e in rec.get("equivalent_to") or []) if i}


def _disjoint_iris(rec: dict[str, Any]) -> set[str]:
    out = {i for i in (_ref_iri(d) for d in (rec.get("annotations") or {}).get(OWL_DISJOINT) or []) if i}
    out |= {i for i in (_ref_iri(d) for d in rec.get("disjoints") or []) if i}
    return out


def usage_counts(ontology: dict[str, Any]) -> dict[str, int]:
    """Subclasses + properties attached (domain/range) per class IRI."""
    counts: dict[str, int] = {}
    for rec in (ontology.get("classes_dict") or {}).values():
        for p in superclass_iris(rec):
            counts[p] = counts.get(p, 0) + 1
    for section in ("object_properties_dict", "data_properties_dict"):
        for prop in (ontology.get(section) or {}).values():
            for end in ("domain", "range"):
                for ref in prop.get(end) or []:
                    i = _ref_iri(ref)
                    if i:
                        counts[i] = counts.get(i, 0) + 1
    return counts


OWL_DEPRECATED = "http://www.w3.org/2002/07/owl#deprecated"


def is_deprecated(rec: dict[str, Any] | None) -> bool:
    """owl:deprecated true on the class. Ontologies such as FIBO keep a retired
    name as a stub declared owl:equivalentClass to its replacement; such a stub
    must never become the primary of its group."""
    vals = ((rec or {}).get("annotations") or {}).get(OWL_DEPRECATED) or []
    if not isinstance(vals, list):
        vals = [vals]
    return any(str(v).strip().lower() in ("true", "1") for v in vals)


def primary_sort_key(iri: str, rec: dict[str, Any], core_priority: tuple[str, ...],
                     usage: dict[str, int]) -> tuple:
    """Lower sorts first = preferred primary. A deprecated class sorts after
    every non-deprecated one, whatever its tier (it is chosen only when every
    member of the group is deprecated)."""
    if iri.startswith(VRR_PREFIX):
        tier = 0
    else:
        tier = 2
    files = _source_files(rec)
    ranks = [core_priority.index(f) for f in files if f in core_priority]
    core_rank = min(ranks) if ranks else len(core_priority)
    if tier == 2 and ranks:
        tier = 1
    return (is_deprecated(rec), tier, core_rank, -usage.get(iri, 0), iri)


def tier_name(iri: str, rec: dict[str, Any], core_priority: tuple[str, ...]) -> str:
    t = primary_sort_key(iri, rec, core_priority, {})[1]
    return ("veerla-ramrao", "core", "domain")[t]


def is_secondary(iri: str, rec: dict[str, Any] | None) -> bool:
    p = (rec or {}).get(PRIMARY_KEY)
    return bool(p) and p != iri


def primary_of(classes: dict[str, Any], iri: str) -> str:
    p = (classes.get(iri) or {}).get(PRIMARY_KEY)
    return p if isinstance(p, str) and p in classes else iri


# ---------------------------------------------------------------- candidates


def _related(classes: dict[str, Any], a: str, b: str, anc_cache: dict[str, set[str]]) -> bool:
    for x in (a, b):
        if x not in anc_cache:
            anc_cache[x] = ancestors(classes, x)
    return b in anc_cache[a] or a in anc_cache[b]


def label_candidates(classes: dict[str, Any]) -> list[tuple[str, str]]:
    """Same-name pairs from DIFFERENT source ontologies (not namespaces: FIBO
    alone spans dozens of namespaces, and keeps its own look-alikes apart on
    purpose)."""
    groups = source_groups(classes)
    by_key: dict[str, list[str]] = {}
    for iri, rec in classes.items():
        if iri == OWL_THING or not isinstance(rec, dict):
            continue
        for k in _label_keys(iri, rec):
            by_key.setdefault(k, []).append(iri)
    pairs: set[tuple[str, str]] = set()
    for members in by_key.values():
        if len(members) < 2:
            continue
        members = sorted(set(members))
        if len(members) > 12:  # a generic local name ("Thing", "Entity"): not a duplicate signal
            continue
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                if not _same_source(groups, a, b):
                    pairs.add((a, b))
    return sorted(pairs)


def declared_pairs(classes: dict[str, Any]) -> list[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for a, rec in classes.items():
        if not isinstance(rec, dict):
            continue
        for b in _equivalent_iris(rec):
            if b in classes and b != a:
                pairs.add(tuple(sorted((a, b))))  # type: ignore[arg-type]
    return sorted(pairs)


def _vector_cache_path(model: str, texts: list[str]) -> Path:
    from backend.app.core.config import cache_root

    h = hashlib.sha256((model + "\n" + "\n".join(texts)).encode("utf-8")).hexdigest()[:24]
    return cache_root() / "source_class_relations" / f"vectors-{h}.npy"


async def embedding_candidates(classes: dict[str, Any], *, embedder: Any, threshold: float,
                               max_pairs: int, log: Callable[[str], None] = print,
                               counts: dict[str, Any] | None = None) -> list[tuple[str, str, float]]:
    import numpy as np

    from backend.app.services.class_synonym_merge import candidate_pairs

    iris = [i for i, r in classes.items() if i != OWL_THING and isinstance(r, dict)]
    iris.sort()
    if len(iris) < 2:
        return []
    texts = [f"{_words(class_label(i, classes[i]))}: {class_description(classes[i], 200)}" for i in iris]
    path = _vector_cache_path(str(getattr(embedder, "model", "")), texts)
    vectors = None
    if path.exists():
        try:
            vectors = np.load(path)
            if len(vectors) != len(iris):
                vectors = None
        except Exception:
            vectors = None
    if vectors is None:
        from backend.app.services.semantic_grouping import _embed_compact

        vectors = await _embed_compact(embedder, texts)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.asarray(vectors, dtype=np.float32))
        except OSError:
            pass
    else:
        log(f"[source-classes] class embeddings: cache hit ({len(iris)} classes)")
    # Over-fetch: pairs within one source ontology are left out afterwards, and
    # the rest are counted, so the report says how many the cap dropped.
    fetch = max_pairs * 20
    raw = candidate_pairs(vectors, threshold, fetch)
    groups = source_groups(classes)
    found: list[tuple[str, str, float]] = []
    for i, j, sim in raw:
        a, b = sorted((iris[i], iris[j]))
        if not _same_source(groups, a, b):
            found.append((a, b, float(sim)))
    out = found[:max_pairs]
    if counts is not None:
        counts.update({"embedding_found": len(found), "embedding_kept": len(out),
                       "embedding_dropped_by_cap": len(found) - len(out), "max_pairs": max_pairs,
                       "found_is_a_lower_bound": len(raw) >= fetch})
    if len(found) > len(out):
        log(f"[source-classes] WARNING: {len(found)}{'+' if len(raw) >= fetch else ''} look-alike pairs across "
            f"source ontologies, only the {max_pairs} most similar are judged (max_pairs of task {TASK}); "
            f"{len(found) - len(out)} dropped")
    return out


# ---------------------------------------------------------------- judge


def _judge_prompt(prompt_set: str | None):
    if prompt_set in (None, "", "default", "openai", "anthropic"):
        from backend.app.services.prompts import source_class_relation_judge

        return source_class_relation_judge
    if prompt_set == "deepseek":
        from backend.app.services.prompts_deepseek import deepseek_source_class_relation_judge

        return deepseek_source_class_relation_judge
    return None


def _pair_payload(classes: dict[str, Any], a: str, b: str, core_priority: tuple[str, ...]) -> dict[str, Any]:
    from backend.app.services.structured.class_names import alt_labels

    def side(iri: str) -> dict[str, Any]:
        rec = classes[iri]
        parents = [class_label(p, classes.get(p) or {}) for p in superclass_iris(rec) if p != OWL_THING][:4]
        files = [str(x) for x in (rec.get("sources") or [])][:2]
        also = alt_labels(rec.get("annotations"))[:10]
        return {"label": class_label(iri, rec), "iri": iri, "desc": class_description(rec), **({"also": also} if also else {}),
                "parents": parents, "source": ", ".join(files) or namespace_of(iri, rec)}
    return {"a": side(a), "b": side(b)}


def _decision_cache_path(model: str, rule: str, payload: dict[str, Any]) -> Path:
    """`rule`: the prompt asked. A changed rule asks again instead of reusing old verdicts."""
    from backend.app.core.config import cache_root

    h = hashlib.sha256((model + "\n" + rule + "\n" + json.dumps(payload, sort_keys=True)).encode("utf-8")).hexdigest()[:32]
    return cache_root() / "source_class_relations" / "decisions" / f"{h}.json"


def _parse_json(text: str) -> dict[str, Any]:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.S)
        return json.loads(m.group(0)) if m else {}


async def judge_pairs(router: Any, spec: dict[str, Any], classes: dict[str, Any],
                      pairs: list[tuple[str, str]], core_priority: tuple[str, ...],
                      log: Callable[[str], None] = print,
                      concurrency: int = 1) -> dict[tuple[str, str], dict[str, Any]]:
    """{(a, b): {"relation", "reason", "common_parent" (siblings), "cached"}} for every pair answered."""
    build = _judge_prompt(spec.get("prompt_set"))
    if build is None:
        log(f"[source-classes] judge skipped: no {TASK} prompt for prompt_set={spec.get('prompt_set')!r}")
        return {}
    model = str(spec.get("model", ""))
    rule = build([])[0]
    out: dict[tuple[str, str], dict[str, Any]] = {}
    todo: list[tuple[tuple[str, str], dict[str, Any], Path]] = []
    for a, b in pairs:
        payload = _pair_payload(classes, a, b, core_priority)
        path = _decision_cache_path(model, rule, payload)
        if path.exists():
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
                if rec.get("relation") in RELATIONS:
                    out[(a, b)] = {**rec, "cached": True}
                    continue
            except (OSError, json.JSONDecodeError):
                pass
        todo.append(((a, b), payload, path))
    if out:
        log(f"[source-classes] judge cache: {len(out)} pair(s) reused")
    batch = max(1, int(spec.get("pairs_per_call", 40)))
    from backend.app.services import rate_gate

    sem = asyncio.Semaphore(rate_gate.at_once(max(1, concurrency)))  # each model's gate decides

    async def ask(chunk: list[tuple[tuple[str, str], dict[str, Any], Path]]) -> None:
        system, user = build([{"id": k, **payload} for k, (_, payload, _) in enumerate(chunk)])
        try:
            async with sem:
                res = await router.chat(TASK, system=system, user=user)
            decisions = _parse_json(res.text).get("decisions") or []
        except Exception as exc:
            log(f"[source-classes] judge call failed ({type(exc).__name__}: {exc}); "
                f"{len(chunk)} pair(s) left unrelated")
            return
        for d in decisions:
            try:
                key, _, path = chunk[int(d["id"])]
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            rel = str(d.get("relation", "")).strip().lower()
            if rel not in RELATIONS:
                continue
            rec = {"relation": rel, "reason": str(d.get("reason", ""))[:200]}
            if rel == "siblings" and d.get("common_parent"):
                rec["common_parent"] = str(d["common_parent"])[:120]
            out[key] = {**rec, "cached": False}
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(rec), encoding="utf-8")
            except OSError:
                pass

    await asyncio.gather(*(ask(todo[i:i + batch]) for i in range(0, len(todo), batch)))
    return out


# ---------------------------------------------------------------- apply


def _groups(pairs: list[tuple[str, str]]) -> list[list[str]]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for x in list(parent):
        groups.setdefault(find(x), []).append(x)
    return [sorted(m) for m in groups.values() if len(m) > 1]


def apply_relations(ontology: dict[str, Any], *, equivalent: list[tuple[str, str]],
                    subclass: list[tuple[str, str]], core_priority: tuple[str, ...],
                    protected_prefixes: tuple[str, ...] = ()
                    ) -> dict[str, Any]:
    """Mutates `ontology`. `subclass` pairs are (narrower, broader).

    A class under a protected prefix (config `ontology.protected_iri_prefixes`:
    VIAO, FOAF, ORG, ...) never gains a new PARENT: the app relies on those
    hierarchies (viao:Event is an IntelligenceArtifact; making it a kind of
    domain-concepts:Event would let class walks descend from real-world events
    into artifact classes). Protected classes may still be parents, and may
    still be equivalent (both classes are kept either way).
    Returns {"groups": [...], "subclass_added": [...], "subclass_refused": [...]}."""
    classes = ontology.get("classes_dict") or {}
    usage = usage_counts(ontology)
    groups_out: list[dict[str, Any]] = []
    grouped: dict[str, str] = {}
    for members in _groups(equivalent):
        members = [m for m in members if m in classes]
        if len(members) < 2:
            continue
        # A main class the sources name themselves decides between classes of one tier.
        named = {primary_of(classes, m) for m in members if is_secondary(m, classes[m])} & set(members)

        def order(i: str) -> tuple:
            dep, tier, *rest = primary_sort_key(i, classes[i], core_priority, usage)  # noqa: B023
            return (dep, tier, i not in named, *rest)  # noqa: B023

        primary = min(members, key=order)
        for m in members:
            rec = classes[m]
            rec[PRIMARY_KEY] = primary
            grouped[m] = primary
            have = _equivalent_iris(rec)
            for other in members:
                if other != m and other not in have:
                    rec.setdefault("equivalent_to", []).append(_ref(other, classes[other]))
        groups_out.append({
            "primary": primary,
            "members": [{"iri": m, "label": class_label(m, classes[m]),
                         "tier": tier_name(m, classes[m], core_priority)} for m in members],
        })

    added: list[dict[str, str]] = []
    refused: list[dict[str, str]] = []
    for child, parent in subclass:
        if child not in classes or parent not in classes:
            continue
        why = None
        if grouped.get(child) and grouped.get(child) == grouped.get(parent):
            why = "same equivalence group"
        elif child == parent or child in ancestors(classes, parent) or child == primary_of(classes, parent):
            why = "would create a cycle"
        elif parent in _disjoint_iris(classes[child]) or child in _disjoint_iris(classes[parent]) or (
            _disjoint_iris(classes[child]) & (ancestors(classes, parent) | {parent})
        ):
            why = "contradicts owl:disjointWith"
        elif parent in ancestors(classes, child):
            why = "already a subclass"
        elif any(child.startswith(pfx) for pfx in protected_prefixes):
            why = "protected class: no new parent"
        rec = {"child": child, "parent": parent,
               "child_label": class_label(child, classes[child]),
               "parent_label": class_label(parent, classes[parent])}
        if why:
            refused.append({**rec, "reason": why})
            continue
        sup = [s for s in classes[child].get("superclasses") or [] if _ref_iri(s) != OWL_THING]
        sup.append(_ref(parent, classes[parent]))
        classes[child]["superclasses"] = sup
        added.append(rec)
    return {"groups": groups_out, "subclass_added": added, "subclass_refused": refused}


def link_declared(ontology: dict[str, Any]) -> int:
    """Only the links the sources declare (owl:equivalentClass), without a model:
    what an ontology used as it is needs, since the full pass runs in expand-only.
    Returns the number of groups."""
    from backend.app.core.config import get_settings

    cfg = get_settings().app_config.get("ontology") or {}
    done = apply_relations(ontology, equivalent=declared_pairs(ontology.get("classes_dict") or {}), subclass=[],
                           core_priority=tuple(cfg.get("core_ontology_priority") or DEFAULT_CORE_PRIORITY))
    return len(done["groups"])


# ---------------------------------------------------------------- entry point


def _default_embedder() -> Any:
    """The run's configured embedder (models.yaml `embeddings:`). A function so
    the test suite can block it (backend/tests/conftest.py): tests never embed
    over the network."""
    from backend.app.services.embeddings import Embedder

    return Embedder()


async def run_source_class_relations(
    ontology: dict[str, Any],
    router: Any,
    *,
    app_cfg: dict[str, Any] | None = None,
    apply_changes: bool = True,
    embedder: Any = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the pass on `ontology` (mutated when `apply_changes`). Returns the
    report written to source_class_relations.json."""
    classes = ontology.get("classes_dict") or {}
    onto_cfg = (app_cfg or {}).get("ontology", {}) or {}
    core_priority = tuple(onto_cfg.get("core_ontology_priority") or DEFAULT_CORE_PRIORITY)
    try:
        spec = router.task_spec(TASK)
    except (AttributeError, KeyError):
        spec = None
    report: dict[str, Any] = {"applied": apply_changes, "core_priority": list(core_priority)}

    declared = declared_pairs(classes)
    anc_cache: dict[str, set[str]] = {}
    label_pairs = [p for p in label_candidates(classes) if not _related(classes, *p, anc_cache)]
    emb_pairs: list[tuple[str, str, float]] = []
    judged: dict[tuple[str, str], dict[str, Any]] = {}
    if spec is None:
        log(f"[source-classes] models.yaml has no `{TASK}` task: only owl:equivalentClass links "
            f"already declared by the sources are used (add the task to judge look-alikes)")
    elif not spec.get("enabled", True):
        log(f"[source-classes] `{TASK}` disabled in models.yaml: declared links only")
        spec = None
    if spec is not None:
        threshold = float(spec.get("threshold", 0.83))
        max_pairs = int(spec.get("max_pairs", 300))
        try:
            if embedder is None:
                embedder = _default_embedder()
            cap_counts: dict[str, Any] = {}
            emb_pairs = await embedding_candidates(classes, embedder=embedder, threshold=threshold,
                                                   max_pairs=max_pairs, log=log, counts=cap_counts)
            report["candidates"] = cap_counts
        except Exception as exc:
            log(f"[source-classes] embedding candidates failed ({type(exc).__name__}: {exc}); "
                f"using same-name candidates only")
            emb_pairs = []
        declared_set = set(declared)
        seen: set[tuple[str, str]] = set(declared_set)
        to_judge: list[tuple[str, str]] = []
        for a, b in label_pairs + [(a, b) for a, b, _ in emb_pairs]:
            if (a, b) in seen or _related(classes, a, b, anc_cache):
                continue
            seen.add((a, b))
            to_judge.append((a, b))
        report.setdefault("candidates", {}).update({"declared": len(declared), "same_name": len(label_pairs),
                                                    "to_judge": len(to_judge)})
        log(f"[source-classes] candidates: {len(declared)} declared equivalent, "
            f"{len(label_pairs)} same-name, {len(emb_pairs)} embedding >= {threshold}; "
            f"{len(to_judge)} pair(s) to judge")
        judged = await judge_pairs(router, spec, classes, to_judge, core_priority, log=log)

    equivalent = list(declared) + [k for k, v in judged.items() if v["relation"] == "equivalent"]
    subclass: list[tuple[str, str]] = []
    for (a, b), v in judged.items():
        if v["relation"] == "a_subclass_of_b":
            subclass.append((a, b))
        elif v["relation"] == "b_subclass_of_a":
            subclass.append((b, a))

    sim_of = {(a, b): s for a, b, s in emb_pairs}
    report["judged"] = [
        {"a": a, "b": b, "a_label": class_label(a, classes[a]), "b_label": class_label(b, classes[b]),
         "relation": v["relation"], "reason": v.get("reason", ""), "cached": v.get("cached", False),
         **({"common_parent": v["common_parent"]} if v.get("common_parent") else {}),
         **({"similarity": round(sim_of[(a, b)], 3)} if (a, b) in sim_of else {})}
        for (a, b), v in sorted(judged.items())
    ]
    report["declared_equivalent"] = [{"a": a, "b": b} for a, b in declared]

    target = ontology
    if not apply_changes:
        import copy

        target = copy.deepcopy(ontology)
    protected = tuple(onto_cfg.get("protected_iri_prefixes") or ())
    result = apply_relations(target, equivalent=equivalent, subclass=subclass,
                             core_priority=core_priority, protected_prefixes=protected)
    report.update(result)
    counts: dict[str, int] = {}
    for v in judged.values():
        counts[v["relation"]] = counts.get(v["relation"], 0) + 1
    cand = report.get("candidates") or {}
    report["counts"] = {
        "candidates_found": cand.get("embedding_found", 0) + cand.get("same_name", 0),
        "dropped_by_cap": cand.get("embedding_dropped_by_cap", 0),
        "judged": len(judged), **counts,
        "equivalence_groups": len(result["groups"]),
        "subclass_added": len(result["subclass_added"]),
        "subclass_refused": len(result["subclass_refused"]),
    }
    log(f"[source-classes] {len(result['groups'])} equivalence group(s), "
        f"{len(result['subclass_added'])} subClassOf added, "
        f"{len(result['subclass_refused'])} refused; judged {counts or '{}'}"
        f"{'' if apply_changes else ' (REPORT ONLY -- ontology unchanged)'}")
    for g in result["groups"][:30]:
        log(f"[source-classes]   = {' | '.join(m['label'] + ' <' + m['tier'] + '>' for m in g['members'])}"
            f"  primary {g['primary']}")
    return report
