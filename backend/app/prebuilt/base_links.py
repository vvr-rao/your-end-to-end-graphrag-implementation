"""The kept classes of a build against the classes that were there before them.

The other duplicate checks never compare a new class with the base by meaning:
the source-class pass runs before any new class exists, the merging of proposals
and the synonym request see only new classes, and the filter compares names. So a
new class with another name for a base class stayed a second class.

For every kept class this takes its nearest base classes (by the embedding of
name and description, and by name whatever the word order or spelling) and asks
the source-class judge, with both descriptions, how the two relate:

  equivalent           the new class is linked to the base class, its main class
  a kind of            rdfs:subClassOf, in the direction the judge gives
  siblings / related   nothing is linked; siblings are listed with the parent
                       they share, for the review

A link is permanent and one answer can be chance, so every pair that would be
linked is asked again with the two classes swapped, and is linked only when both
answers agree.

Nothing here names a domain: it works on the names and descriptions it is given.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

from backend.app.prebuilt.spelling import spelling_words
from backend.app.services import source_class_relations as scr
from backend.app.services.structured.class_names import alt_labels

NEIGHBOURS = 4  # nearest base classes judged per kept class
MIN_SIMILARITY = 0.5  # low on purpose: two names of one concept often score 0.6, and the judge decides
_JOINING = {"a", "an", "and", "for", "in", "of", "on", "or", "the", "to"}


def word_key(name: str) -> str:
    """The words of a name in any order, without joining words."""
    return " ".join(sorted(w for w in spelling_words(name) if w not in _JOINING))


def _names(iri: str, rec: dict[str, Any]) -> list[str]:
    return [scr.class_label(iri, rec), *alt_labels(rec.get("annotations"))]


def _text(iri: str, rec: dict[str, Any]) -> str:
    names = [scr._words(n) for n in _names(iri, rec)]
    also = f" ({', '.join(names[1:6])})" if names[1:] else ""
    return f"{names[0]}{also}: {scr.class_description(rec, 200)}"


def candidates(classes: dict[str, Any], new: Iterable[str], vectors: dict[str, Any] | None = None,
               neighbours: int = NEIGHBOURS, least: float = MIN_SIMILARITY) -> list[tuple[str, str, float]]:
    """(new class, base class, similarity), most similar first per new class. A
    pair already in one parent chain is left out; an equivalence group is asked
    about once, by its main class."""
    import numpy as np

    asked = [i for i in dict.fromkeys(new) if i in classes]
    asked_set = set(asked)
    base = [i for i, r in classes.items() if isinstance(r, dict) and i not in asked_set and i != scr.OWL_THING
            and not scr.is_secondary(i, r) and not scr.is_deprecated(r)]
    base_set = set(base)
    by_words: dict[str, list[str]] = defaultdict(list)
    for iri, rec in classes.items():
        main = scr.primary_of(classes, iri)
        if iri not in asked_set and main in base_set:
            for n in _names(iri, rec):
                if (k := word_key(n)) and main not in by_words[k]:
                    by_words[k].append(main)
    matrix = np.asarray([vectors[i] for i in base], dtype=np.float32) if vectors and base else None
    seen: dict[str, set[str]] = {}
    out: list[tuple[str, str, float]] = []
    for a in asked:
        sims = matrix @ np.asarray(vectors[a], dtype=np.float32) if matrix is not None and vectors else None
        at = {b: float(s) for b, s in zip(base, sims, strict=True)} if sims is not None else {}
        near = [b for b in sorted(at, key=lambda b: (-at[b], b))[:neighbours] if at[b] >= least]
        named = [b for n in _names(a, classes[a]) for b in by_words.get(word_key(n), [])]
        out += [(a, b, at.get(b, 0.0)) for b in dict.fromkeys([*named, *near]) if not scr._related(classes, a, b, seen)]
    return out


def decide(classes: dict[str, Any], judged: list[tuple[str, str, float, dict[str, Any]]],
           protected: tuple[str, ...] = ()) -> dict[str, list[dict[str, Any]]]:
    """The links to add, and what was left apart with the reason. A new class is
    equivalent to one base class at most (else it would join two base classes),
    and a protected base class never gains a parent."""
    links: list[dict[str, Any]] = []
    apart: list[dict[str, Any]] = []
    same: dict[str, str] = {}
    order = {"equivalent": 0}
    for a, b, sim, v in sorted(judged, key=lambda x: (order.get(x[3]["relation"], 1), -x[2], x[0], x[1])):
        rel, why = v["relation"], None
        row = {"a": a, "b": b, "reason": v.get("reason", ""), "similarity": round(sim, 3)}
        if rel == "equivalent":
            if a in same:
                why = f"already the same as {scr.class_label(same[a], classes[same[a]])}"
            else:
                same[a] = b
                links.append({**row, "relation": "equivalent"})
        elif rel in ("a_subclass_of_b", "b_subclass_of_a"):
            child, parent = (a, b) if rel == "a_subclass_of_b" else (b, a)
            if same.get(a):
                why = f"already the same as {scr.class_label(same[a], classes[same[a]])}"
            elif child in scr.ancestors(classes, parent):
                why = "would create a cycle"
            elif child == b and b.startswith(protected):
                why = "protected class: no new parent"
            else:
                links.append({**row, "a": child, "b": parent, "relation": "a kind of"})
        else:
            apart.append({**row, "relation": rel, **({"common_parent": v["common_parent"]} if v.get("common_parent") else {})})
        if why:
            apart.append({**row, "relation": rel, "not_linked": why})
    return {"links": links, "apart": apart}


_LINKING = {"equivalent": "equivalent", "a_subclass_of_b": "b_subclass_of_a", "b_subclass_of_a": "a_subclass_of_b"}


async def confirm(router: Any, spec: dict[str, Any], classes: dict[str, Any],
                  said: dict[tuple[str, str], dict[str, Any]], priority: tuple[str, ...], concurrency: int = 1,
                  log: Callable[[str], None] = print) -> dict[tuple[str, str], dict[str, Any]]:
    """`said`, with every linking answer that the swapped question did not repeat
    turned into "unconfirmed"."""
    asked = [(a, b) for (a, b), v in said.items() if v["relation"] in _LINKING]
    again = await scr.judge_pairs(router, spec, classes, [(b, a) for a, b in asked], priority, log=log,
                                  concurrency=concurrency)
    out = dict(said)
    for a, b in asked:
        first, second = said[(a, b)], again.get((b, a)) or {}
        if second.get("relation") != _LINKING[first["relation"]]:
            out[(a, b)] = {"relation": "unconfirmed", "reason": f"{first['relation']}: {first.get('reason', '')} / swapped, "
                           f"{second.get('relation') or 'no answer'}: {second.get('reason', '')}"}
    return out


async def relate(router: Any, classes: dict[str, Any], new: Iterable[str], *, embedder: Any = None,
                 concurrency: int = 1, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Judge every kept class against its nearest base classes (paid: one
    embedding per class and the source_class_relation_judge task)."""
    from backend.app.core.config import get_settings
    from backend.app.services.semantic_grouping import _embed_compact

    try:
        spec = router.task_spec(scr.TASK)
    except (AttributeError, KeyError):
        spec = None
    if spec is None or not spec.get("enabled", True):
        log(f"[prebuilt] no `{scr.TASK}` task: the kept classes were not compared with the base")
        return {"judged": 0, "links": [], "apart": []}
    onto = get_settings().app_config.get("ontology") or {}
    iris = [i for i, r in classes.items() if isinstance(r, dict) and i != scr.OWL_THING]
    vectors = None
    try:
        got = await _embed_compact(embedder or scr._default_embedder(), [_text(i, classes[i]) for i in iris])
        vectors = dict(zip(iris, got, strict=True))
    except Exception as exc:
        log(f"[prebuilt] class embeddings failed ({type(exc).__name__}: {exc}): only classes with the same words are compared")
    pairs = candidates(classes, new, vectors, int(spec.get("neighbours", NEIGHBOURS)),
                       float(spec.get("neighbour_similarity", MIN_SIMILARITY)))
    priority = tuple(onto.get("core_ontology_priority") or scr.DEFAULT_CORE_PRIORITY)
    said = await scr.judge_pairs(router, spec, classes, [(a, b) for a, b, _ in pairs], priority, log=log,
                                 concurrency=concurrency)
    said = await confirm(router, spec, classes, said, priority, concurrency, log)
    out = decide(classes, [(a, b, s, said[(a, b)]) for a, b, s in pairs if (a, b) in said],
                 tuple(onto.get("protected_iri_prefixes") or ()))
    log(f"[prebuilt] kept classes against the base: {len(pairs)} pair(s), {len(said)} judged, {len(out['links'])} link(s)")
    return {"judged": len(said), "unanswered": len(pairs) - len(said), **out}
