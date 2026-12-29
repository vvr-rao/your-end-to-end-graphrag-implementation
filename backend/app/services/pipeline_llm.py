"""LLM-using pipeline: prune, expand, prune+expand, build.

Stage 1 (Groq, cheap)    — chunk_classification: doc chunk -> relevant top-level IRIs.
Stage 2 (OpenAI, focused) — class_proposal: doc chunk + sliced sub-ontology
                            -> {MATCHES FOUND, MATCH NOT FOUND}.
Stage 3 (OpenAI)         — match_dedup: collapse duplicate proposals across chunks.
Stage 4 (deterministic)  — prune_and_extend_loaded_ontology: pure Python over dicts.

The four CLI entry points share most plumbing; they differ only in WHICH
deterministic stage they invoke at the end (prune-only, expand-only, both).
`build_async` chains `run_merge` + `prune_and_expand_async`.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from backend.app.core.config import cache_root, get_settings
from backend.app.core.files import atomic_write_text
from backend.app.helpers.ontology_pruning import (
    _collect_orphan_classes,
    add_new_classes_from_match_not_found,
    add_new_instances_from_match_results,
    add_new_relations_from_match_results,
    apply_concept_grouping,
    collect_full_class_hierarchy,
    collect_related_class_iris,
    concept_root_menu,
    expand_with_relationship_partners,
    extract_detected_iris,
    extract_json_from_output,
    infer_geographic_placement,
    infer_stem_relations,
    merge_llm_jsons_recursive,
    prune_classes_dict,
    prune_data_properties_dict,
    prune_instances_dict,
    prune_object_properties_dict,
    split_disjunction_label,
)
from backend.app.services import (
    document_io,
    folder_io,
    ontology_io,
    rate_gate,
    versioning,
)
from backend.app.services.chunking import TextChunk, chunk_documents
from backend.app.services.document_io import LoadedDocument
from backend.app.services.llm_router import LLMRouter
from backend.app.services.prompts import PROMPTS
from backend.app.services.rented_models import cache_identity
from backend.app.services.semantic_grouping import order_by_semantic_cluster
from backend.app.services.stage_timing import StageTimer, format_duration
from backend.app.services.suggestions import (
    load_suggested_classes,
    merge_suggestions_into_results,
)
from backend.app.services.token_budget import batch_by_token_budget, count_tokens

# ---------- Stage 1: chunk classification ----------


# Generic top-types that owlready2 loads into classes_dict alongside the
# user's real domain classes. They get declared as the superclass of every
# domain root (VIAO InformationSource, geography GeographicEntity, time
# DayOfWeek, ...) which is correct in OWL but masks the domain roots from
# `_top_level_branches`: the function treats any class whose super is in
# the dict as "not a root." Treating these IRIs as outside-the-ontology
# for the containment check lets the real domain roots surface to Stage 1.
_GENERIC_TOP_TYPES: frozenset[str] = frozenset({
    "http://www.w3.org/2002/07/owl#Thing",
})


def _top_level_branches(loaded_ontology: dict[str, Any], max_branches: int = 256) -> list[dict[str, Any]]:
    """Return a small summary of top-level classes (those with no named
    superclass inside the ontology) for the Stage-1 classifier.

    Cap at `max_branches` so the Groq prompt stays well under the model's
    context. If the ontology has more than that many top-level classes,
    we fall back to a representative sample (alphabetical by label).

    Generic top-types (`owl:Thing`, ...) are treated as outside-the-ontology
    when checking superclass containment — otherwise every domain root that
    declares `owl:Thing` as its super gets misclassified as non-root and the
    Stage-1 branch set collapses to whichever ontologies happen NOT to do
    that. `owl:Thing` itself is also excluded from the returned roots.
    """
    classes = loaded_ontology.get("classes_dict", {})
    all_iris = set(classes.keys())
    roots: list[dict[str, Any]] = []
    for iri, record in classes.items():
        if iri in _GENERIC_TOP_TYPES:
            continue
        _p = record.get("primary_class_iri")
        if _p and _p != iri and _p in classes:
            continue  # secondary of an equivalence group: its primary stands in
        supers = record.get("superclasses") or []
        is_root = True
        for s in supers:
            super_iri = (
                s.get("iri") if isinstance(s, dict) else (s if isinstance(s, str) else None)
            )
            if super_iri and super_iri in all_iris and super_iri not in _GENERIC_TOP_TYPES:
                is_root = False
                break
        if is_root:
            label = _first_label(record) or iri
            roots.append({"iri": iri, "label": label})
    roots.sort(key=lambda r: r["label"])
    return roots[:max_branches]


def _first_label(record: dict[str, Any]) -> str | None:
    labels = record.get("labels") or []
    if labels:
        first = labels[0]
        if isinstance(first, str) and first.strip():
            return first.strip()
    name = record.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return None


# Matches both `try again in 7.5s` and `try again in 200ms` (the latter common on
# Groq Dev-tier TPM bursts). Returns seconds in both cases.
_RETRY_AFTER_RE = re.compile(
    r"try again in ([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b",
    re.IGNORECASE,
)


def _parse_retry_after_seconds(exc: BaseException) -> float | None:
    """Best-effort: pull `Please try again in Xs` (or `Xms`) out of a
    Groq/OpenAI 429 message and return the wait in SECONDS. None if not
    a rate-limit error or if no hint found."""
    msg = str(exc)
    if "rate_limit" not in msg.lower() and "429" not in msg:
        return None
    m = _RETRY_AFTER_RE.search(msg)
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    unit = (m.group(2) or "s").lower()
    if unit == "ms":
        return val / 1000.0
    return val


async def _classify_chunk(
    router: LLMRouter,
    branches: list[dict[str, Any]],
    chunk: TextChunk,
    max_retries: int = 4,
) -> list[str]:
    """Stage 1: return relevant top-level IRIs for one chunk.

    Retries on Groq's TPM rate-limit (429) up to `max_retries` times,
    sleeping for the hint Groq embeds in the error message
    (`Please try again in Xs`) plus a small buffer, or 5s if no hint.
    Free-tier llama-3.3-70b is capped at 12k TPM, which a doc-classification
    chunk + 16 top-level branches blows through trivially at concurrency=8.
    """
    system, user = PROMPTS["chunk_classification"](branches, chunk.text)
    attempt = 0
    while True:
        try:
            result = await router.chat("chunk_classification", system=system, user=user)
            break
        except Exception as exc:
            wait = _parse_retry_after_seconds(exc)
            if wait is None or attempt >= max_retries:
                print(f"[stage1] chunk #{chunk.index} ({chunk.source_name}) failed: {exc}")
                return []
            attempt += 1
            # +0.5s buffer so the bucket has time to refill before the retry hits.
            sleep_s = wait + 0.5
            print(
                f"[stage1] chunk #{chunk.index} ({chunk.source_name}) rate-limited; "
                f"retry {attempt}/{max_retries} after {sleep_s:.1f}s"
            )
            await asyncio.sleep(sleep_s)
    data = extract_json_from_output(result.text) or {}
    iris = data.get("relevant_iris") or []
    if not iris and result.text:
        # Salvage path: Groq sometimes truncates mid-string when the
        # relevant_iris list is very long for an exhaustive prompt
        # ("favor recall"). Even if the trailing `]` is missing, we can
        # still extract every fully-quoted IRI before the truncation.
        # Heuristic: find every `"http(s)://..."` token in the raw text.
        salvaged = re.findall(r'"(https?://[^"]+)"', result.text)
        if salvaged:
            print(
                f"[stage1] chunk #{chunk.index} ({chunk.source_name}): "
                f"JSON parse failed; salvaged {len(salvaged)} IRI(s) from "
                f"truncated response"
            )
            iris = salvaged
    cleaned = [i for i in iris if isinstance(i, str) and i]
    # Defense-in-depth: the prompt threatens the model with job loss if
    # it emits > 50 IRIs, but Groq occasionally over-emits anyway. Cap
    # server-side so the downstream slice + the implicit response-budget
    # guarantee both hold even when the model ignores the instruction.
    _STAGE1_HARD_CAP = 50
    if len(cleaned) > _STAGE1_HARD_CAP:
        cleaned = cleaned[:_STAGE1_HARD_CAP]
    return cleaned


# ---------- Stage 2: focused class matching + proposal ----------


# Anchor IRIs that should ALWAYS be available to Stage 2 as candidates,
# regardless of which top-level branches Stage 1 surfaces for a given
# chunk. People + organizations + roles + posts are foundational enough
# that the LLM should never have to invent parents like "BusinessEntity"
# (observed failure mode in pre-fix prune-expand runs). Surfacing them
# via Stage 1 is unreliable because the label "Agent" is too generic for
# the Groq classifier to pick on a domain chunk.
_UNIVERSAL_ANCHOR_IRIS: tuple[str, ...] = (
    "http://xmlns.com/foaf/0.1/Agent",
    "http://xmlns.com/foaf/0.1/Person",
    "http://xmlns.com/foaf/0.1/Organization",
    "http://xmlns.com/foaf/0.1/Group",
    "http://www.w3.org/ns/org#Organization",
    "http://www.w3.org/ns/org#FormalOrganization",
    "http://www.w3.org/ns/org#OrganizationalUnit",
    "http://www.w3.org/ns/org#Role",
    "http://www.w3.org/ns/org#Post",
    "http://www.w3.org/ns/org#Membership",
    "http://www.w3.org/ns/org#Site",
)


# Canonical labels → existing IRIs. When the LLM emits free-text labels
# like "Person" / "Organization" / "Role" for PARENT_LABEL or TYPE_LABEL
# (instead of the full IRI), this map routes them to the canonical
# FOAF/ORG class IRIs in the loaded ontology, preventing orphan-class
# duplication like merged#person and merged#organization.
_CANONICAL_CLASS_LABEL_TO_IRI: dict[str, str] = {
    # FOAF
    "person": "http://xmlns.com/foaf/0.1/Person",
    "organization": "http://xmlns.com/foaf/0.1/Organization",
    "agent": "http://xmlns.com/foaf/0.1/Agent",
    "group": "http://xmlns.com/foaf/0.1/Group",
    "foaf:person": "http://xmlns.com/foaf/0.1/Person",
    "foaf:organization": "http://xmlns.com/foaf/0.1/Organization",
    "foaf:agent": "http://xmlns.com/foaf/0.1/Agent",
    "foaf:group": "http://xmlns.com/foaf/0.1/Group",
    # ORG
    "role": "http://www.w3.org/ns/org#Role",
    "post": "http://www.w3.org/ns/org#Post",
    "membership": "http://www.w3.org/ns/org#Membership",
    "formalorganization": "http://www.w3.org/ns/org#FormalOrganization",
    "formal organization": "http://www.w3.org/ns/org#FormalOrganization",
    "organizationalunit": "http://www.w3.org/ns/org#OrganizationalUnit",
    "organizational unit": "http://www.w3.org/ns/org#OrganizationalUnit",
    "site": "http://www.w3.org/ns/org#Site",
    "org:role": "http://www.w3.org/ns/org#Role",
    "org:post": "http://www.w3.org/ns/org#Post",
    "org:membership": "http://www.w3.org/ns/org#Membership",
    "org:organization": "http://www.w3.org/ns/org#Organization",
    "org:formalorganization": "http://www.w3.org/ns/org#FormalOrganization",
}


# Canonical predicate labels → existing IRIs in the FOAF/ORG ontologies.
# Used to route LLM-emitted MATCH NOT FOUND RELATIONS LABELs to existing
# object_properties instead of minting merged#holds when org:holds
# already exists.
_CANONICAL_PREDICATE_LABEL_TO_IRI: dict[str, str] = {
    # FOAF
    "knows": "http://xmlns.com/foaf/0.1/knows",
    "foaf:knows": "http://xmlns.com/foaf/0.1/knows",
    "member": "http://xmlns.com/foaf/0.1/member",
    "foaf:member": "http://xmlns.com/foaf/0.1/member",
    "topic_interest": "http://xmlns.com/foaf/0.1/topic_interest",
    "topic": "http://xmlns.com/foaf/0.1/topic",
    "interest": "http://xmlns.com/foaf/0.1/interest",
    # ORG
    "holds": "http://www.w3.org/ns/org#holds",
    "heldby": "http://www.w3.org/ns/org#heldBy",
    "held by": "http://www.w3.org/ns/org#heldBy",
    "role": "http://www.w3.org/ns/org#role",
    "haspost": "http://www.w3.org/ns/org#hasPost",
    "has post": "http://www.w3.org/ns/org#hasPost",
    "postin": "http://www.w3.org/ns/org#postIn",
    "post in": "http://www.w3.org/ns/org#postIn",
    "hasmember": "http://www.w3.org/ns/org#hasMember",
    "has member": "http://www.w3.org/ns/org#hasMember",
    "memberof": "http://www.w3.org/ns/org#memberOf",
    "member of": "http://www.w3.org/ns/org#memberOf",
    "hasmembership": "http://www.w3.org/ns/org#hasMembership",
    "has membership": "http://www.w3.org/ns/org#hasMembership",
    "memberduring": "http://www.w3.org/ns/org#memberDuring",
    "member during": "http://www.w3.org/ns/org#memberDuring",
    "organization": "http://www.w3.org/ns/org#organization",
    "hassuborganization": "http://www.w3.org/ns/org#hasSubOrganization",
    "has suborganization": "http://www.w3.org/ns/org#hasSubOrganization",
    "has sub organization": "http://www.w3.org/ns/org#hasSubOrganization",
    "suborganizationof": "http://www.w3.org/ns/org#subOrganizationOf",
    "sub organization of": "http://www.w3.org/ns/org#subOrganizationOf",
    "originalorganization": "http://www.w3.org/ns/org#originalOrganization",
    "original organization": "http://www.w3.org/ns/org#originalOrganization",
    "resultingorganization": "http://www.w3.org/ns/org#resultingOrganization",
    "resulting organization": "http://www.w3.org/ns/org#resultingOrganization",
    "hasprimarysite": "http://www.w3.org/ns/org#hasPrimarySite",
    "has primary site": "http://www.w3.org/ns/org#hasPrimarySite",
    "hassite": "http://www.w3.org/ns/org#hasSite",
    "has site": "http://www.w3.org/ns/org#hasSite",
    "siteof": "http://www.w3.org/ns/org#siteOf",
    "site of": "http://www.w3.org/ns/org#siteOf",
    "changedby": "http://www.w3.org/ns/org#changedBy",
    "resultedfrom": "http://www.w3.org/ns/org#resultedFrom",
    "resultedin": "http://www.w3.org/ns/org#resultedIn",
    "transitivelyhassubord": "http://www.w3.org/ns/org#transitiveSubOrganization",
}


def _coerce_canonical_labels(
    stage2_result: dict[str, Any],
    loaded_ontology: dict[str, Any],
) -> dict[str, Any]:
    """Walk a Stage-2 result (merged + deduped or raw) and coerce
    free-text canonical labels to their existing IRIs.

    - MATCH NOT FOUND classes whose PARENT_LABEL is "Person" /
      "Organization" / "Role" / "Post" / "Membership" (case-insensitive,
      with FOAF/ORG prefix variants) → PARENT_LABEL becomes the
      foaf:Person / foaf:Organization / org:Role / org:Post / org:Membership
      IRI from `loaded_ontology['classes_dict']`.
    - MATCH NOT FOUND INSTANCES with the same TYPE_LABEL stop-list →
      TYPE_LABEL becomes the canonical IRI.
    - MATCH NOT FOUND RELATIONS whose LABEL matches a canonical FOAF/ORG
      predicate (case-insensitive, with prefix variants) → LABEL is left
      alone (predicate-level coercion happens later in
      add_new_relations_from_match_results via the existing-predicate
      lookup), but DOMAIN / RANGE are coerced if they hit the class
      stop-list.

    Coercion only happens when the canonical IRI actually exists in
    loaded_ontology['classes_dict'] (or object_properties_dict for
    predicates). If the merge doesn't carry FOAF or ORG, the labels are
    left as-is so downstream auto-mint still works.

    Mutates the input and returns it for convenience.
    """
    classes_dict = loaded_ontology.get("classes_dict") or {}
    obj_props_dict = loaded_ontology.get("object_properties_dict") or {}

    def _coerce_class(label: Any) -> Any:
        if not isinstance(label, str):
            return label
        norm = label.strip().lower()
        target = _CANONICAL_CLASS_LABEL_TO_IRI.get(norm)
        if target and target in classes_dict:
            # Through the equivalence primary: if foaf:Person was judged
            # equivalent to a preferred class, new children go under that.
            p = (classes_dict.get(target) or {}).get("primary_class_iri")
            return p if isinstance(p, str) and p in classes_dict else target
        return label

    def _coerce_predicate(label: Any) -> Any:
        if not isinstance(label, str):
            return label
        norm = label.strip().lower()
        target = _CANONICAL_PREDICATE_LABEL_TO_IRI.get(norm)
        if target and target in obj_props_dict:
            return target
        return label

    coerced_classes = 0
    coerced_instances = 0
    coerced_relations = 0

    for cls in stage2_result.get("MATCH NOT FOUND") or []:
        if not isinstance(cls, dict):
            continue
        before = cls.get("PARENT_LABEL")
        after = _coerce_class(before)
        if after != before:
            cls["PARENT_LABEL"] = after
            coerced_classes += 1

    for inst in stage2_result.get("MATCH NOT FOUND INSTANCES") or []:
        if not isinstance(inst, dict):
            continue
        before = inst.get("TYPE_LABEL")
        after = _coerce_class(before)
        if after != before:
            inst["TYPE_LABEL"] = after
            coerced_instances += 1

    for rel in stage2_result.get("MATCH NOT FOUND RELATIONS") or []:
        if not isinstance(rel, dict):
            continue
        # Coerce class endpoints (DOMAIN/RANGE)
        for endpoint in ("DOMAIN", "RANGE"):
            before = rel.get(endpoint)
            after = _coerce_class(before)
            if after != before:
                rel[endpoint] = after
        # Coerce predicate LABEL if it matches a canonical FOAF/ORG name.
        before_label = rel.get("LABEL")
        after_label = _coerce_predicate(before_label)
        if after_label != before_label:
            rel["LABEL"] = after_label
            coerced_relations += 1

    if coerced_classes or coerced_instances or coerced_relations:
        print(
            f"[stage3-coerce] canonical-label coercion: "
            f"{coerced_classes} class parents, "
            f"{coerced_instances} instance types, "
            f"{coerced_relations} predicate labels routed to existing IRIs"
        )
    return stage2_result


def _slice_ontology(
    loaded_ontology: dict[str, Any],
    detected_iris: list[str],
    max_hops: int,
) -> dict[str, Any]:
    """Return a sub-dict of `classes_dict` covering the detected IRIs and
    their N-hop neighborhood. Strips heavy fields (raw_axiom_triples) so
    the Stage-2 prompt stays compact.

    Per-class field selection:
      - If the class has a `compact_description` (produced by the
        `summarize-descriptions` step), ship that INSTEAD of the verbose
        `descriptions` + `comments` fields. The compact form is ~15
        words vs the original 60+; saves ~50% per-class slice
        metadata.
      - If no compact_description exists, fall back to the original
        descriptions + comments. So the pipeline still works on
        un-summarized merges -- the compact form is an optional
        optimization the user opts into per merge folder.

    Always-include anchors: the universal FOAF + ORG seed IRIs are
    unioned into `detected_iris` before slicing so Stage 2's
    DATA_CLASSES reliably contains foaf:Person / foaf:Organization /
    org:Organization / org:Role / org:Post / org:Membership for every
    chunk -- the LLM uses them as parents for any people/organization/
    role/post proposals.
    """
    classes = loaded_ontology.get("classes_dict", {})
    if not detected_iris:
        return {}
    # Always include the universal anchors that are present in this merge.
    anchor_iris = [iri for iri in _UNIVERSAL_ANCHOR_IRIS if iri in classes]
    seeds = list(detected_iris) + anchor_iris
    # collect_related_class_iris builds its own graph internally; no need to
    # call build_class_graph separately.
    relevant = collect_related_class_iris(classes, seeds, max_hops=max_hops)
    out: dict[str, Any] = {}
    base_fields = ("name", "iri", "labels", "superclasses")
    for iri in relevant:
        rec = classes.get(iri)
        if rec is None:
            continue
        entry = {k: rec.get(k) for k in base_fields if k in rec}
        compact = rec.get("compact_description")
        if isinstance(compact, str) and compact.strip():
            entry["compact_description"] = compact.strip()
        else:
            # Backward-compatible path for un-summarized merges.
            for k in ("comments", "descriptions"):
                if k in rec:
                    entry[k] = rec.get(k)
        out[iri] = entry
    return out


def _compact_class_entry(rec: dict[str, Any], classes: dict[str, Any], desc_words: int = 12) -> dict[str, Any]:
    """One class as the `ontology_view` sends it: label, parent IRIs, a short
    description. The 1-hop slice ships full superclass objects + raw comments
    (~213 tokens/class on the 375-class core merge, 80k for the whole
    ontology); this form is ~68 tokens/class (25k)."""
    entry: dict[str, Any] = {"label": _first_label(rec) or rec.get("name") or ""}
    parents = []
    for s in rec.get("superclasses") or []:
        p = s.get("iri") if isinstance(s, dict) else (s if isinstance(s, str) else None)
        if p and p in classes and p not in _GENERIC_TOP_TYPES:
            parents.append(p)
    if parents:
        entry["parents"] = parents
    desc = rec.get("compact_description") or " ".join(
        str(x) for x in (rec.get("descriptions") or []) + (rec.get("comments") or []))
    desc = " ".join(str(desc).split()[:desc_words])
    if desc:
        entry["desc"] = desc
    return entry


def _ontology_view(
    loaded_ontology: dict[str, Any],
    detected_iris: list[str],
    max_hops: int,
    view: dict[str, Any] | None,
) -> dict[str, Any]:
    """What Stage 2 is shown of the existing ontology (DATA_CLASSES).

    Without `view` (every preset but deepinfra): the 1-hop `_slice_ontology`.
    With it (user decision 2026-10-18) -- so the model can actually check
    whether a class already exists before proposing one:
      - `full_max_classes`: an ontology this small is sent WHOLE, to every
        chunk. The 1-hop slice showed ~14-32 of 375 classes and hid every
        class two levels below a Stage-1 root (294 of 375 in the core merge,
        incl. the geography ontology's country classes), so the model
        re-proposed classes that already existed.
      - otherwise the Stage-1 roots + anchors, their ANCESTORS, and their full
        subtrees added level by level until `subtree_max_classes`.
    Entries use `_compact_class_entry`.
    """
    if not view:
        return _fold_equivalents(
            _slice_ontology(loaded_ontology, detected_iris, max_hops),
            loaded_ontology.get("classes_dict", {}), compact=False)
    from backend.app.helpers.ontology_pruning import _build_isa_indexes

    classes = loaded_ontology.get("classes_dict", {})
    full_max = int(view.get("full_max_classes") or 0)
    cap = int(view.get("subtree_max_classes") or 0) or full_max or 600
    if full_max and len(classes) <= full_max:
        keep = [i for i in classes if i not in _GENERIC_TOP_TYPES]
    else:
        parent_of, children_of = _build_isa_indexes(classes)
        seeds = [i for i in list(detected_iris) + list(_UNIVERSAL_ANCHOR_IRIS) if i in classes]
        if not seeds:
            return {}
        keep_set: set[str] = set(seeds)
        stack = list(seeds)
        while stack:                        # ancestors: where the seeds sit
            for p in parent_of.get(stack.pop(), ()):
                if p not in keep_set and p in classes:
                    keep_set.add(p)
                    stack.append(p)
        level = list(seeds)
        while level and len(keep_set) < cap:  # subtrees, breadth first
            nxt = []
            for i in level:
                for c in sorted(children_of.get(i, ())):
                    if c not in keep_set and len(keep_set) < cap:
                        keep_set.add(c)
                        nxt.append(c)
            level = nxt
        keep = [i for i in classes if i in keep_set]
    return _fold_equivalents(
        {i: _compact_class_entry(classes[i], classes) for i in keep}, classes, compact=True)


def _fold_equivalents(view: dict[str, Any], classes: dict[str, Any], *, compact: bool) -> dict[str, Any]:
    """Show each owl:equivalentClass group to Stage 2 ONCE, as its primary.

    Secondary members (`primary_class_iri` pointing elsewhere; set by the
    source-class relation pass) are replaced by their primary, whose entry
    lists the secondary labels under `also_known_as`. Two same-named classes
    on one menu is exactly what made matches land on either copy at random."""
    if not view:
        return view
    out: dict[str, Any] = {}
    aka: dict[str, list[str]] = {}
    for iri, entry in view.items():
        p = (classes.get(iri) or {}).get("primary_class_iri")
        if isinstance(p, str) and p != iri and p in classes:
            label = _first_label(classes[iri]) or classes[iri].get("name") or iri
            aka.setdefault(p, []).append(str(label))
            if p not in view and p not in out:
                prec = classes[p]
                out[p] = (_compact_class_entry(prec, classes) if compact else
                          {k: prec.get(k) for k in ("name", "iri", "labels", "superclasses",
                                                     "compact_description") if prec.get(k)})
            continue
        out[iri] = entry
    for p, labels in aka.items():
        if p in out:
            out[p] = {**out[p], "also_known_as": sorted(set(labels))}
    return out


async def _propose_for_chunk(
    router: LLMRouter,
    loaded_ontology: dict[str, Any],
    detected_iris: list[str],
    chunk: TextChunk,
    max_hops: int,
    suggested_new_classes: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Stage 2 for one chunk."""
    try:
        view = router.task_spec("class_proposal").get("ontology_view")
    except (AttributeError, KeyError):  # test doubles without a task map
        view = None
    ontology_slice = _ontology_view(loaded_ontology, detected_iris, max_hops, view)
    if not ontology_slice:
        # Nothing to match against — still try to surface MATCH NOT FOUND
        # proposals against a trivially-empty slice. The prompt still works.
        ontology_slice = {}
    hint = {"user_suggested": suggested_new_classes} if suggested_new_classes else None
    try:
        prompt_set = router.task_spec("class_proposal").get("prompt_set")
    except (AttributeError, KeyError):  # test doubles without a task map
        prompt_set = None
    if prompt_set == "qwen":
        from backend.app.services.prompts_qwen import qwen_class_proposal

        system, user = qwen_class_proposal(ontology_slice, chunk.text, suggested_new_classes=hint)
    elif prompt_set == "deepseek":
        from backend.app.services.prompts_deepseek import deepseek_class_proposal

        system, user = deepseek_class_proposal(ontology_slice, chunk.text, suggested_new_classes=hint)
    else:
        system, user = PROMPTS["class_proposal"](ontology_slice, chunk.text, suggested_new_classes=hint)
    try:
        result = await router.chat("class_proposal", system=system, user=user)
    except Exception as exc:
        print(f"[stage2] chunk #{chunk.index} ({chunk.source_name}) failed: {exc}")
        return None
    parsed = extract_json_from_output(result.text)
    if parsed is None:
        # Diagnostic only: an unparseable reply used to vanish silently, which
        # hid WHY a model lost chunks (cut off at max_tokens vs malformed JSON).
        print(
            f"[stage2] chunk #{chunk.index} ({chunk.source_name}) unparseable reply: "
            f"finish={result.finish_reason} out_tokens={result.completion_tokens} "
            f"chars={len(result.text)} head={result.text[:80]!r} tail={result.text[-80:]!r}"
        )
        if _salvage_enabled(router):
            parsed = _salvage_class_proposal(result.text, chunk)
    try:
        spec = router.task_spec("class_proposal")
    except (AttributeError, KeyError):
        spec = {}
    if parsed and spec.get("junk_filter"):
        # Deterministic junk rules first (deepinfra preset), so loop output
        # does not use up the guard below.
        from backend.app.services.class_junk_filter import filter_reply

        parsed, drops = filter_reply(parsed)
        if drops:
            reasons: dict[str, int] = {}
            for d in drops:
                reasons[d["reason"]] = reasons.get(d["reason"], 0) + 1
            print(f"[stage2] chunk #{chunk.index} ({chunk.source_name}) junk rules dropped "
                  f"{len(drops)}: " + ", ".join(f"{k}={v}" for k, v in sorted(reasons.items())))
    parsed = _ground_relation_endpoints(parsed, spec, chunk, loaded_ontology)
    return _apply_class_budget(parsed, spec, chunk)


def _ground_relation_endpoints(parsed: dict[str, Any] | None, spec: dict[str, Any],
                               chunk: TextChunk, loaded_ontology: dict[str, Any]) -> dict[str, Any] | None:
    """Drop relations whose would-be-new endpoint class is not in the chunk
    text (see relation_endpoint_grounding). On unless the task sets
    `ground_relation_endpoints: false`; `max_new_endpoint_classes` caps the
    new endpoint classes one chunk can create."""
    if not parsed or spec.get("ground_relation_endpoints") is False:
        return parsed
    from backend.app.services import relation_endpoint_grounding as reg

    parsed, stats = reg.ground_relations(
        parsed, chunk.text, reg.known_labels(loaded_ontology),
        max_new=int(spec.get("max_new_endpoint_classes") or reg.DEFAULT_MAX_NEW_ENDPOINTS),
    )
    if stats["ungrounded"] or stats["over_cap"]:
        print(f"[stage2] chunk #{chunk.index} ({chunk.source_name}) relations dropped: "
              f"{stats['ungrounded']} with an endpoint not in the text, {stats['over_cap']} over the "
              f"{spec.get('max_new_endpoint_classes') or reg.DEFAULT_MAX_NEW_ENDPOINTS} new-endpoint cap")
    return parsed


def _apply_class_budget(parsed: dict[str, Any] | None, spec: dict[str, Any],
                        chunk: TextChunk) -> dict[str, Any] | None:
    """Enforce the per-chunk class budget the prompt asks for (opt-in per task:
    `max_new_classes`; off in every preset that does not set it).

    Measured on the 27B web-search build (2026-10-17): 96 of 340 replies ran
    past 62 new classes (OpenAI's largest on the same corpus) and carried 81%
    of 20,174 proposals -- degenerate loops ("AgriculturalShaving{Searching,
    Questing,...}Makers", "H7 ... H0", "Declining, Falling, Swimming").
    The prompt now caps new classes at the budget unless the chunk holds a
    declared LIST (`LISTS` section), whose items are mostly INSTANCES of one
    kind; this keeps the first N entries -- the prompt orders them most
    reusable first -- when the model overruns. A declared list raises the
    class budget to `max_new_classes_with_lists` and allows
    `max_instances_per_list` instances per list.
    """
    cap = spec.get("max_new_classes")
    if not parsed or not cap:
        return parsed
    lists = [x for x in (parsed.get("LISTS") or []) if isinstance(x, dict)]
    class_cap = int(spec.get("max_new_classes_with_lists", cap) if lists else cap)
    inst_cap = int(spec.get("max_new_instances", 80)) + int(spec.get("max_instances_per_list", 40)) * len(lists)
    notes = []
    for key, limit in (("MATCH NOT FOUND", class_cap), ("MATCH NOT FOUND INSTANCES", inst_cap)):
        items = parsed.get(key)
        if isinstance(items, list) and len(items) > limit:
            notes.append(f"{key} {len(items)} -> {limit}")
            parsed[key] = items[:limit]
    if notes:
        listed = f"; lists declared: {len(lists)}" if lists else ""
        print(f"[stage2] chunk #{chunk.index} ({chunk.source_name}) over budget, kept the first: "
              + ", ".join(notes) + listed)
    return parsed


def _ae_enabled(router: Any) -> bool:
    try:
        return bool(router.task_spec("class_proposal").get("adverse_event_taxonomy"))
    except (AttributeError, KeyError):
        return False


def _ae_existing_labels(loaded_ontology: dict[str, Any]) -> set[str]:
    existing: set[str] = set()
    for rec in (loaded_ontology.get("classes_dict") or {}).values():
        existing.update(str(x) for x in (rec.get("labels") or []) if x)
        if rec.get("name"):
            existing.add(str(rec["name"]))
    return existing


def _apply_adverse_event_taxonomy(result: dict[str, Any], router: Any,
                                  loaded_ontology: dict[str, Any], when: str) -> None:
    """Map adverse-event classes onto the canonical hierarchy (see
    adverse_event_taxonomy) when class_proposal sets `adverse_event_taxonomy:
    true`. Dedup merges duplicates but never organises them: one pharma build
    ended with 297 events flat under AdverseEvent, a parallel AdverseReaction
    tree, and DrugSideEffect under EconomicConcept."""
    if not _ae_enabled(router) or not result:
        return
    from backend.app.services import adverse_event_taxonomy as ae

    stats = ae.normalize(result, _ae_existing_labels(loaded_ontology))
    if any(stats.values()):
        print(f"[stage3] adverse-event taxonomy ({when}): {stats['renamed']} class(es) renamed to the "
              f"canonical names, {stats['references']} reference(s) rewritten, {stats['added']} "
              f"type/root class(es) added")


def _salvage_enabled(router: Any) -> bool:
    """Opt-in per task (`salvage_truncated: true`); off keeps today's behaviour."""
    try:
        return bool(router.task_spec("class_proposal").get("salvage_truncated"))
    except (AttributeError, KeyError):
        return False


def _salvage_class_proposal(text: str, chunk: TextChunk) -> dict[str, Any] | None:
    """Keep the complete entries of a cut-off class_proposal reply.

    A reply that ran to max_tokens is usually a runaway: a list that kept
    growing. Salvage keeps every entry written in full before the cut, then
    (1) drops exact repeats and (2) drops MATCHES FOUND whose snippet does not
    occur in the chunk -- the observed runaway walked DATA_CLASSES pairing
    classes with words the text never uses as those concepts.
    """
    from backend.app.helpers.json_salvage import salvage_truncated_json

    data = salvage_truncated_json(text)
    if not data:
        return None
    hay = " ".join(re.sub(r"[*_`#|>]+", " ", chunk.text).split()).lower()
    kept: dict[str, Any] = {}
    counts: list[str] = []
    for section, items in data.items():
        if not isinstance(items, list):
            kept[section] = items
            continue
        seen: set[str] = set()
        out: list[Any] = []
        dropped = 0
        for it in items:
            key = json.dumps(it, sort_keys=True, ensure_ascii=False)
            if key in seen:
                continue
            seen.add(key)
            if section == "MATCHES FOUND" and isinstance(it, dict):
                snip = " ".join(str(it.get("TEXT_SNIPPET") or "").split()).lower()
                if not snip or snip not in hay:
                    dropped += 1
                    continue
            out.append(it)
        kept[section] = out
        counts.append(f"{section}={len(out)}" + (f" (-{dropped} not in text)" if dropped else ""))
    print(f"[stage2] chunk #{chunk.index} ({chunk.source_name}) SALVAGED: " + ", ".join(counts))
    return kept


# ---------- Stage 2 post-filter: drop entity-shaped class proposals ----------
#
# Even with the prompt's "HARD RULE" telling the LLM to emit specific named
# entities as INSTANCES rather than CLASSES, occasional leaks happen at
# gpt-4.1 — proper-noun company names ("BYD Company Ltd."), country names
# ("Myanmar"), and document titles ("Sovereign Risk Tracker") show up
# under MATCH NOT FOUND. The post-filter catches those by label signature
# and demotes them to MATCH NOT FOUND INSTANCES so downstream entity
# extraction can still surface them.

_CORPORATE_SUFFIX_RE = re.compile(
    r"\b(?:Inc|Corp|Corporation|Company|Co|Ltd|Limited|LLC|"
    r"N\.?V\.?|GmbH|AG|S\.?A\.?|S\.?p\.?A\.?|plc|PLC|"
    r"Holdings|Group|Industries|Partners|Bhd|Pty)\b\.?",
    re.IGNORECASE,
)

# Document/report title hint words. The check fires on either a
# whitespace-separated label or a CamelCase label (we split into words
# before testing); so `FertilizerMarketDashboard` and `Fertilizer Market
# Dashboard` both match.
# Two tiers, because a single list demoted legitimate classes.
#
# Measured on a 30-doc run: 51 demotions, and the ones inspected were
# `HealthcareService`, `InjectionSite`, `BodyMassIndex`,
# `CardiologyCareService` -- all genuine abstract classes, not documents.
# "Index", "Site", "Service", "Report" and friends are the natural head
# noun of an enormous number of real classes ("Consumer Price Index",
# "Manufacturing Site", "Adverse Event Report"). A demoted class cannot be
# a `class_iri` target in extract-entities, so entities that belong to it
# are then silently dropped -- an invisible, systematic loss biased against
# one whole shape of class name.
#
# STRONG: publication nouns that essentially never head an abstract class.
# The tail word alone is enough to demote.
_DOCUMENT_TITLE_STRONG_TAILS = (
    "Report", "Factbook", "Dashboard", "Tracker", "Bulletin", "Briefing",
    "Forecast", "Outlook", "Whitepaper", "Yearbook", "Atlas", "Monitor",
    "Hub", "Tool", "Database", "Calendar", "Alert", "Portal", "Platform",
    "Survey", "Directory", "Source", "App", "Review", "Reviews",
    "Newsletter", "Brief", "Memo", "Page",
)
# WEAK: ambiguous nouns that head both documents and real classes. These
# demote ONLY alongside a second document-title signal (see
# `_DOCUMENT_TITLE_SIGNAL_RE`).
#
# "Note" and "Paper" were moved down from STRONG after they mis-fired on a
# finance ontology: `promissory note`, `floating rate note`, `medium term
# note`, `ExchangeableNote`, `JuniorSubordinatedNote` and `commercial paper`
# are all genuine debt-instrument classes, not documents. Same reasoning as
# "Index" / "Site" / "Service" above -- an ambiguous head noun needs a second
# signal, because demoting a real class silently drops every entity that
# would have instantiated it.
_DOCUMENT_TITLE_WEAK_TAILS = (
    "Index", "Site", "Service", "Note", "Paper",
)
# Kept as the union for callers/tests that want the whole vocabulary.
_DOCUMENT_TITLE_TAIL_WORDS = (
    _DOCUMENT_TITLE_STRONG_TAILS + _DOCUMENT_TITLE_WEAK_TAILS
)


def _tail_re(words: tuple[str, ...]) -> re.Pattern[str]:
    # `\s` (NOT `(?:^|\s)`) means the tail word must follow another word.
    # That keeps bare category names like "Forecast" / "Dashboard" /
    # "Alert" as legitimate classes while still catching multi-word /
    # CamelCase named documents like "FoodSecurityTracker".
    return re.compile(r"\s(?:" + "|".join(words) + r")\s*$", re.IGNORECASE)


_DOCUMENT_TITLE_STRONG_RE = _tail_re(_DOCUMENT_TITLE_STRONG_TAILS)
_DOCUMENT_TITLE_WEAK_RE = _tail_re(_DOCUMENT_TITLE_WEAK_TAILS)
# Back-compat: the union pattern, still used by the user-extension hook.
_DOCUMENT_TITLE_TAIL_RE = _tail_re(_DOCUMENT_TITLE_TAIL_WORDS)

# A second signal that a weak-tailed label names a specific DOCUMENT rather
# than a category: an edition year or quarter ("2025 Outlook"), a possessive
# ("Vietnam's ... Report"), or title punctuation ("Trade & Supply Report").
# Deliberately narrow -- a false negative leaves a proper noun as a class,
# which the dedup and classification-audit layers can still catch, whereas a
# false positive silently deletes a class and everything that would attach
# to it.
_DOCUMENT_TITLE_SIGNAL_RE = re.compile(
    r"(?:\b(?:19|20)\d{2}\b"      # a year anywhere: "2025 Outlook"
    r"|\bQ[1-4]\b"                 # a quarter: "Q1 Review"
    r"|\bFY\d{2,4}\b"              # a fiscal year: "FY2025 Report"
    r"|'s\b"                       # possessive: "Vietnam's ... Report"
    r"|[&,:;])",                   # title punctuation
    re.IGNORECASE,
)

# Years with optional descriptor (e.g. "2025 Factbook", "Q1 2024 Outlook")
_YEAR_PREFIX_RE = re.compile(r"^(?:Q[1-4]\s+)?(?:19|20)\d{2}\b")

# ---------------------------------------------------------------------------
# Individual-vs-class shape signals (heuristics 5-7), in TWO tiers.
#
# Measured failure that motivated these: `ChollaUnit4` -- ONE power plant unit
# in Arizona -- was minted as a CLASS and then used to type 18 unrelated plants
# across four states, making it the 5th most-used class in the graph. Alongside
# it, `ASU2019-01` / `ASU2018-07` / `ASU2016-02` (single accounting standards
# updates) typed 37 more entities between them.
#
# These are deliberately SHAPE signals, never domain vocabulary. The corpora
# here span finance, energy, pharma, legal and news; a hard-coded
# `Unit|Plant|Refinery` list is energy-only and a `Protocol|Trial` list is
# pharma-only, so any such list is wrong for most of the corpus.
#
# WHY TWO TIERS. Demoting a genuine class is expensive and silent: it deletes
# the class AND drops every entity that would have instantiated it (the same
# invisible loss documented for the weak document tails above). Pharma is where
# a naive "label contains digits" rule does the most damage -- `Type2Diabetes`,
# `HER2`, `CYP3A4`, `Interleukin6`, `Phase3ClinicalTrial`, `PM2.5`, `CO2`,
# `COVID19` are all genuine KINDS, and several are structurally identical to
# the individuals we want to catch (`Interleukin 6` vs `Building 7`).
#
# So only signals that are decisive on their own demote deterministically:
#
#   STRONG (-> `_looks_like_entity_not_class`, demoted to an INSTANCE here):
#     H5  a SPACED label ending in a bare enumerator. Class labels are
#         CamelCase by prompt convention, so a spaced "Cholla Unit 4" is
#         already off-convention AND enumerated.
#     H7  the proposal's own DESCRIPTION says it is one particular thing.
#
#   WEAK (-> `_looks_like_individual_weak`, routed to the Layer-H
#         `classification_audit` LLM, which owns the CONVERT_TO_INSTANCE
#         verdict):
#     H6  a bare series designator (`ASU2019-01`, `NCT02345678`).
#     H5c a CamelCase label ending in a bare enumerator (`ChollaUnit4`).
#
# The weak tier is where generalization actually lives: no regex can separate
# `COVID19` from `ASU2019-01` by shape, but an LLM reading both labels and
# descriptions can, in any domain, including ones these patterns never
# anticipated. Paying one cheap call beats guessing.

# H5: label ends in a bare enumerator -- arabic number, roman numeral, or
# number pair -- preceded by an alphabetic word. Applied to the camel-split
# form; whether it fires alone depends on the ORIGINAL label having spaces.
# Fires on "Cholla Unit 4", "Craig Unit 2", "Study 301", "Annex IV",
# "Building 7", "Hayden Units 1 and 2", "SEC Rule 10b-5".
# Does NOT fire on "Type 2 Diabetes" / "Phase 3 Clinical Trial" / "Scope 3
# Emission" -- a kind-noun follows the digit, so the number is not trailing,
# which is exactly what separates a category from an enumerated item.
_TRAILING_ENUMERATOR_RE = re.compile(
    r"[A-Za-z]{2,}"                    # a head word...
    r"(?:\s+\S+)*?"                    # ...then anything...
    r"\s+"
    r"(?:"
    r"\d{1,5}[A-Za-z]?(?:[-.]\d{1,4})?"   # "4", "301", "10b-5"
    r"|[IVXLC]{1,6}"                      # roman numeral: "IV", "III"
    r")"
    r"(?:\s+and\s+\d{1,5})?"           # "Units 1 and 2"
    r"\s*$"
)

# H6: a series designator -- an uppercase code immediately followed by a run of
# 2+ digits, as the ENTIRE label. "ASU2019-01", "NCT02345678", "IFRS16".
# The `\d{2,}` requirement is load-bearing: it is what excludes the chemistry
# and biology codes (`CO2`, `HER2`, `PM2.5`, `CYP3A4`, `IL6` all have a single
# digit after the alpha run, or an alpha char inside it). It does NOT exclude
# `COVID19`, which is why this tier only nominates for LLM review.
_SERIES_DESIGNATOR_RE = re.compile(
    r"^[A-Z]{2,6}[-_ ]?\d{2,}(?:[-._]\d{1,4})?$"
)

# A bare all-caps acronym as a CLASS label. Measured on a utility 10-K, 20 of
# 393 minted classes were these -- MISO, AESO, PSALM, CPUC, IPUC, UPSC, WUTC,
# OPUC, IUB, GEMA -- and every one names ONE organization (Midcontinent ISO,
# Alberta Electric System Operator, ...). Extraction then typed each
# organization to its own eponymous class: `AESO` typed `AESO` and `Alberta
# Electric System Operator`, and nothing else, forever.
#
# WEAK only, and necessarily so: an acronym is not reliably an individual.
# GDP, CPI, ESG, EBITDA, NAAQS name genuine concepts, and telling those from
# MISO by shape alone is impossible -- one is an economic measure, the other a
# grid operator, and both are five capital letters. The LLM audit decides.
_BARE_ACRONYM_RE = re.compile(r"^[A-Z]{3,7}$")

# H7: the proposal's own DESCRIPTION says it is one particular thing. The
# highest-precision and most domain-neutral signal available -- it reads the
# model's own words rather than guessing from the label -- and it is already
# present in the data. The live DB has, verbatim:
#   ChollaUnit4 -> "Cholla Unit 4, a specific power plant unit referenced in
#                   Arizona SIP."
# A genuine class description reads "A facility that generates electricity for
# supply to the grid" -- indefinite and general.
# STRONG form: an APPOSITIVE that both describes the subject as one thing AND
# locates it. "Cholla Unit 4, a specific power plant unit referenced in Arizona
# SIP." Only a particular can be "referenced in" / "issued by" / "located at"
# something; a category is not situated anywhere.
_INDIVIDUAL_DESCRIPTION_RE = re.compile(
    r",\s+an?\s+[\w\s-]{3,60}?\b(?:referenced|identified|issued|filed"
    r"|located|operated|designated|promulgated|established|enacted)\s+"
    r"(?:in|by|at|under|pursuant)\b"
    r"|\bthis particular\b"
    r"|\ba single named\b",
    re.IGNORECASE,
)

# WEAK form: a bare "a specific ..." anywhere in the description. Measured
# against the live ontology this is genuinely ambiguous and must NOT decide:
#
#   AffordableCleanEnergyRule "A specific EPA regulation addressing emissions
#                              from power plants."          <- IS an individual
#   ComplianceDeadline        "A specific date by which regulated entities
#                              must comply..."              <- is a CLASS
#   TermLoanB                 "A specific type of term loan" <- is a CLASS
#   SegmentOperatingExpense   "...allocated to a specific business segment"
#                                                           <- "specific"
#                              modifies a DIFFERENT noun, not the subject
#
# Same sentence opening, opposite answers. That is precisely the shape that
# belongs in front of the Layer-H LLM rather than a regex.
_INDIVIDUAL_DESCRIPTION_WEAK_RE = re.compile(
    r"\ba specific\b|\bone specific\b|\bthe specific\b|\ba particular\b",
    re.IGNORECASE,
)

# CamelCase splitter. Splits "FertilizerMarketDashboard" -> ["Fertilizer",
# "Market", "Dashboard"]; preserves acronym runs like "WEO" -> ["WEO"],
# and "EUTrade" -> ["EU", "Trade"]; respects existing whitespace.
_CAMEL_SPLIT_RE = re.compile(
    r"[A-Z]+(?=[A-Z][a-z])"   # acronym before a CamelCase word: "EUT" in "EUTrade"
    r"|[A-Z][a-z]+"            # standard CamelCase token: "Fertilizer"
    r"|[A-Z]+"                 # trailing acronym: "WEO"
    r"|[a-z]+"                 # lowercase token (rare in class labels)
    r"|\d+"                    # digit run: "2025"
)


def _split_camel(label: str) -> str:
    """Return the label with CamelCase boundaries replaced by spaces.

    Already-spaced labels pass through unchanged. Used to canonicalize a
    label before applying tail-word / prefix regexes that key on whole
    words. Examples:
        FertilizerMarketDashboard -> "Fertilizer Market Dashboard"
        EarlyWarningHub           -> "Early Warning Hub"
        WEO                       -> "WEO"
        2025 Factbook             -> "2025 Factbook"
    """
    if " " in label:
        return label
    tokens = _CAMEL_SPLIT_RE.findall(label)
    return " ".join(tokens) if tokens else label


def _looks_like_entity_not_class(
    label: str,
    *,
    description: str = "",
    known_places: frozenset[str] | None = None,
    extra_corporate_suffix_re: re.Pattern[str] | None = None,
    extra_tail_word_re: re.Pattern[str] | None = None,
    allowlist: frozenset[str] | None = None,
    extra_individual_description_re: re.Pattern[str] | None = None,
) -> tuple[bool, str]:
    """Return (is_entity, reason). When `is_entity` is True, the caller
    should demote the MATCH NOT FOUND class proposal to MATCH NOT FOUND
    INSTANCES instead of letting it land in the ontology as a class.

    This is the STRONG tier only -- every signal here is decisive on its
    own, because a demotion silently deletes the class and every entity
    that would have instantiated it. Shapes that are merely suspicious
    (`ASU2019-01`, `ChollaUnit4`) go to `_looks_like_individual_weak`
    instead, which nominates them for the Layer-H LLM audit rather than
    deciding unilaterally.

    `description` is the proposal's DESCRIPTION, used by heuristic 7.
    Optional and defaulted so existing 1-arg callers keep working.

    `known_places` is the set of lowercased place labels that should NOT
    appear as new classes (because the same name already exists as a
    class in the loaded ontology, OR because they're a configured extra).
    Empty set / None -> the place check is skipped.

    `allowlist` is the set of lowercased labels that look entity-shaped
    in this domain but are genuine classes -- the per-domain escape hatch
    from `config/config.yaml`. Checked FIRST, so it overrides everything.

    `extra_corporate_suffix_re` / `extra_tail_word_re` /
    `extra_individual_description_re` are optional user-extensions sourced
    from `config/config.yaml`; same semantics as the built-ins."""
    if not isinstance(label, str):
        return False, ""
    cleaned = label.strip()
    if not cleaned:
        return False, ""
    # Escape hatch first: a domain that legitimately uses an entity-shaped
    # label as a class name says so once in config rather than losing the
    # class on every build.
    if allowlist and cleaned.lower() in allowlist:
        return False, ""
    # Heuristic 1: corporate suffix anywhere in the label (built-in or
    # user-extended).
    if _CORPORATE_SUFFIX_RE.search(cleaned):
        return True, "corporate-suffix"
    if extra_corporate_suffix_re is not None and extra_corporate_suffix_re.search(cleaned):
        return True, "corporate-suffix"
    # Heuristic 2: known proper-noun place (case-insensitive exact match).
    # The source set is built from the loaded ontology at runtime.
    if known_places and cleaned.lower() in known_places:
        return True, "known-place"
    # Heuristic 3: document/report title ending. Works on both spaced
    # and CamelCase labels (we split CamelCase first).
    split = _split_camel(cleaned)
    if _DOCUMENT_TITLE_STRONG_RE.search(split):
        return True, "document-title"
    # Weak tails need corroboration: "Consumer Price Index" and "Injection
    # Site" are classes, "2025 Market Outlook" and "Vietnam's Trade Report"
    # are documents, and only the second signal separates them.
    if _DOCUMENT_TITLE_WEAK_RE.search(split) and _DOCUMENT_TITLE_SIGNAL_RE.search(cleaned):
        return True, "document-title"
    if extra_tail_word_re is not None and extra_tail_word_re.search(split):
        return True, "document-title"
    # Heuristic 4: year prefix (e.g. "2025 Factbook" already caught by
    # heuristic 3; this catches "2025 Strategy Conference" with no tail
    # word). Tested on the CAMEL-SPLIT form so `2025Factbook` is caught
    # alongside `2025 Factbook` -- but still requires a following word, so
    # a bare "2025" stays with the temporal-instance path elsewhere.
    if " " in split and _YEAR_PREFIX_RE.match(split):
        return True, "year-prefix"
    # Heuristic 7: the proposal's own DESCRIPTION says it is one particular
    # thing. Strong enough to fire alone, and the only signal that catches
    # `ChollaUnit4` deterministically ("...a specific power plant unit
    # referenced in Arizona SIP").
    if isinstance(description, str) and description.strip():
        if _INDIVIDUAL_DESCRIPTION_RE.search(description):
            return True, "individual-description"
        if (extra_individual_description_re is not None
                and extra_individual_description_re.search(description)):
            return True, "individual-description"
    # Heuristic 5 (strong form): a SPACED label ending in a bare enumerator.
    # Class labels are CamelCase by prompt convention, so a spaced label that
    # ALSO ends in an enumerator is doubly off-convention -- "Cholla Unit 4",
    # "Study 301", "Annex IV". The CamelCase form of the same shape
    # (`ChollaUnit4`) is only weak evidence, because `Interleukin6` is
    # structurally identical and is a genuine class; that goes to the LLM.
    if " " in cleaned and _TRAILING_ENUMERATOR_RE.search(split):
        return True, "trailing-enumerator"
    return False, ""


def _looks_like_individual_weak(
    label: str,
    *,
    description: str = "",
    allowlist: frozenset[str] | None = None,
) -> tuple[bool, str]:
    """Return (is_suspicious, reason) for label shapes that OFTEN name an
    individual but cannot be decided by shape alone.

    Callers must not demote on this. It nominates a label for the Layer-H
    `classification_audit` LLM, which owns the CONVERT_TO_INSTANCE verdict
    and can read the label and description together.

    The two shapes here are exactly the ones where a regex provably cannot
    win:

      * series designator -- `ASU2019-01` is an individual, `COVID19` is a
        disease class, and nothing about their shape distinguishes them.
      * CamelCase trailing enumerator -- `ChollaUnit4` is one power plant,
        `Interleukin6` is a cytokine class. Identical shape.

    Deciding these deterministically is how a filter built for one domain
    quietly deletes another domain's vocabulary."""
    if not isinstance(label, str):
        return False, ""
    cleaned = label.strip()
    if not cleaned:
        return False, ""
    if allowlist and cleaned.lower() in allowlist:
        return False, ""
    if isinstance(description, str) and _INDIVIDUAL_DESCRIPTION_WEAK_RE.search(
        description
    ):
        return True, "individual-description-weak"
    if _SERIES_DESIGNATOR_RE.match(cleaned):
        return True, "series-designator"
    if _BARE_ACRONYM_RE.match(cleaned):
        return True, "bare-acronym"
    # CamelCase-only form of heuristic 5. The spaced form is already decided
    # (strongly) above, so restrict this to labels with no whitespace.
    #
    # The >=2 multi-character word requirement is a cost control, not a
    # correctness one: without it every `HER2` / `CO2` / `PM2.5` / `CYP3A4` /
    # `Interleukin6` in a pharma corpus is nominated for the paid audit, and
    # all of them come back "keep". A named enumerated item reads as a
    # compound -- `Cholla Unit 4`, `Dave Johnston Unit 4` -- whereas a
    # chemical or gene symbol is one stem plus a number.
    if " " not in cleaned:
        split = _split_camel(cleaned)
        if " " in split and _TRAILING_ENUMERATOR_RE.search(split):
            words = [t for t in split.split() if len(t) >= 2 and t.isalpha()]
            if len(words) >= 2:
                return True, "trailing-enumerator-camel"
    return False, ""


# Class-label substrings that mark a "place-kind" class. Used to walk
# the loaded ontology's class hierarchy and collect the labels of every
# class whose ancestry includes one of these -- those labels become the
# dynamic `known_places` set passed to the heuristic.
_PLACE_KIND_LABELS = frozenset(
    s.lower() for s in (
        "Country", "Continent", "Region", "City", "State", "Province",
        "Territory", "GeopoliticalEntity", "PoliticalRegion",
        "AdministrativeRegion", "GeographicRegion", "GeographicEntity",
        "AdministrativeArea",
    )
)


def _build_known_places_from_ontology(
    loaded_ontology: dict[str, Any] | None,
    *,
    extra_labels: list[str] | None = None,
) -> frozenset[str]:
    """Walk the loaded ontology's class hierarchy and return the set of
    labels (lowercased) of every class whose superclass-chain includes
    a place-kind class (Country / Continent / Region / City / etc.).

    Adapts to any merge: a corpus that imports `geography_ontology.owl`
    yields ~250 country / region labels; one that doesn't yields an
    empty set. `extra_labels` from `config/config.yaml` are unioned on
    top. Returns lowercased + stripped labels for case-insensitive
    exact-match comparison.

    Safe on `None` / missing keys -- returns an empty frozenset."""
    out: set[str] = set()
    classes = (loaded_ontology or {}).get("classes_dict") or {}
    if not isinstance(classes, dict):
        classes = {}

    # First, identify the IRIs of the place-kind ROOT classes by label match.
    place_root_iris: set[str] = set()
    for iri, c in classes.items():
        if not isinstance(c, dict):
            continue
        labels = c.get("labels") or []
        if not isinstance(labels, list):
            continue
        for lbl in labels:
            if not isinstance(lbl, str):
                continue
            normalized = re.sub(r"\s+", "", lbl).lower()
            if normalized in _PLACE_KIND_LABELS:
                place_root_iris.add(iri)
                break

    if not place_root_iris:
        # No geography ontology imported -- just return the extras.
        if extra_labels:
            for lbl in extra_labels:
                if isinstance(lbl, str) and lbl.strip():
                    out.add(lbl.strip().lower())
        return frozenset(out)

    # Walk: for each class, follow its superclass chain. If any ancestor
    # is in place_root_iris, every label of THIS class joins the
    # known-places set. Bounded by class count; ontologies have <10k
    # classes so the O(N * avg-chain-depth) walk is fast enough.
    def _superclass_iris(cls_entry: dict[str, Any]) -> list[str]:
        raw = cls_entry.get("superclasses") or cls_entry.get("superclass_iris") or []
        if not isinstance(raw, list):
            return []
        iris: list[str] = []
        for s in raw:
            if isinstance(s, str):
                iris.append(s)
            elif isinstance(s, dict):
                v = s.get("iri") or s.get("name")
                if isinstance(v, str):
                    iris.append(v)
        return iris

    # Cache: iri -> True if its ancestry hits a place root, False otherwise.
    is_place_class: dict[str, bool] = {iri: True for iri in place_root_iris}

    def _walks_to_place(iri: str, depth: int = 0) -> bool:
        if iri in is_place_class:
            return is_place_class[iri]
        if depth > 50:  # cycle guard
            is_place_class[iri] = False
            return False
        entry = classes.get(iri)
        if not isinstance(entry, dict):
            is_place_class[iri] = False
            return False
        result = any(
            _walks_to_place(parent_iri, depth + 1)
            for parent_iri in _superclass_iris(entry)
        )
        is_place_class[iri] = result
        return result

    for iri, c in classes.items():
        if not isinstance(c, dict):
            continue
        if not _walks_to_place(iri):
            continue
        labels = c.get("labels") or []
        if not isinstance(labels, list):
            continue
        for lbl in labels:
            if isinstance(lbl, str) and lbl.strip():
                out.add(lbl.strip().lower())

    # Extras from config last (union -- never override).
    if extra_labels:
        for lbl in extra_labels:
            if isinstance(lbl, str) and lbl.strip():
                out.add(lbl.strip().lower())

    return frozenset(out)


def _compile_extra_word_regex(words: list[str] | None) -> re.Pattern[str] | None:
    """Compile a `\\s(word1|word2|...)\\s*$` tail-word regex from a
    user-provided list. Returns None when the list is empty. Same
    leading-`\\s` policy as the built-in regex (so bare category names
    matching one of the extras still survive)."""
    if not words:
        return None
    safe = [re.escape(w) for w in words if isinstance(w, str) and w.strip()]
    if not safe:
        return None
    return re.compile(
        r"\s(?:" + "|".join(safe) + r")\s*$",
        re.IGNORECASE,
    )


def _compile_extra_suffix_regex(suffixes: list[str] | None) -> re.Pattern[str] | None:
    """Compile a `\\b(s1|s2|...)\\b\\.?` corporate-suffix regex from a
    user-provided list. Returns None when the list is empty."""
    if not suffixes:
        return None
    safe = [re.escape(s) for s in suffixes if isinstance(s, str) and s.strip()]
    if not safe:
        return None
    return re.compile(
        r"\b(?:" + "|".join(safe) + r")\b\.?",
        re.IGNORECASE,
    )


def _compile_label_allowlist(labels: list[str] | None) -> frozenset[str]:
    """Lowercased exact-match allowlist of labels that look entity-shaped in
    this domain but are genuine classes.

    The per-domain escape hatch. Pharma is the motivating case: a shape rule
    tuned on `ChollaUnit4` also describes `Interleukin6`, and losing a class
    is silent (the class goes AND every entity that would instantiate it is
    dropped). One config line beats a code change per domain."""
    out = {
        lbl.strip().lower()
        for lbl in (labels or [])
        if isinstance(lbl, str) and lbl.strip()
    }
    return frozenset(out)


def _compile_extra_pattern_regex(patterns: list[str] | None) -> re.Pattern[str] | None:
    """Compile a user-supplied list of RAW regex fragments into one
    alternation. Unlike `_compile_extra_word_regex` these are NOT escaped --
    they are patterns, so a domain can express a shape rather than a literal.

    An invalid fragment is skipped with a warning rather than aborting the
    run: a typo in an optional config extra must not kill a paid pipeline."""
    if not patterns:
        return None
    good: list[str] = []
    for p in patterns:
        if not isinstance(p, str) or not p.strip():
            continue
        try:
            re.compile(p)
        except re.error as exc:
            print(f"[stage2-filter] ignoring invalid config pattern {p!r}: {exc}")
            continue
        good.append(p)
    if not good:
        return None
    return re.compile("|".join(f"(?:{p})" for p in good), re.IGNORECASE)


def _filter_entity_shaped_classes(
    stage2_result: dict[str, Any] | None,
    *,
    known_places: frozenset[str] | None = None,
    extra_corporate_suffix_re: re.Pattern[str] | None = None,
    extra_tail_word_re: re.Pattern[str] | None = None,
    allowlist: frozenset[str] | None = None,
    extra_individual_description_re: re.Pattern[str] | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Strip entity-shaped entries from MATCH NOT FOUND in a single
    stage-2 chunk result, promoting each to MATCH NOT FOUND INSTANCES.

    `known_places` is the dynamic place-class label set built from the
    loaded ontology (see `_build_known_places_from_ontology`); pass
    `None`/empty to skip the place check entirely. `extra_*_re` and
    `allowlist` come from `config/config.yaml` user extensions.

    Only the STRONG tier demotes here. Weak shapes are left in place for
    the Layer-H audit -- see `_looks_like_individual_weak`.

    Returns the updated result + a list of demotion records (for audit).
    Safe on `None` / missing keys."""
    demotions: list[dict[str, Any]] = []
    if not isinstance(stage2_result, dict):
        return stage2_result, demotions
    classes = stage2_result.get("MATCH NOT FOUND")
    if not isinstance(classes, list):
        return stage2_result, demotions
    kept_classes: list[Any] = []
    promoted: list[dict[str, Any]] = []
    for entry in classes:
        if not isinstance(entry, dict):
            kept_classes.append(entry)
            continue
        label = entry.get("LABEL", "")
        descr = entry.get("DESCRIPTION", "")
        is_entity, reason = _looks_like_entity_not_class(
            label,
            description=descr if isinstance(descr, str) else "",
            known_places=known_places,
            extra_corporate_suffix_re=extra_corporate_suffix_re,
            extra_tail_word_re=extra_tail_word_re,
            allowlist=allowlist,
            extra_individual_description_re=extra_individual_description_re,
        )
        if not is_entity:
            kept_classes.append(entry)
            continue
        parent = entry.get("PARENT_LABEL") or "NONE"
        promoted.append(
            {
                "LABEL": label,
                "CANONICAL_FORM": label,
                "TYPE_LABEL": parent,
                "DESCRIPTION": entry.get("DESCRIPTION", ""),
            }
        )
        demotions.append({"label": label, "parent": parent, "reason": reason})
    if not promoted:
        return stage2_result, demotions
    stage2_result["MATCH NOT FOUND"] = kept_classes
    existing_instances = stage2_result.get("MATCH NOT FOUND INSTANCES")
    if not isinstance(existing_instances, list):
        existing_instances = []
    existing_instances.extend(promoted)
    stage2_result["MATCH NOT FOUND INSTANCES"] = existing_instances
    return stage2_result, demotions


# ---------- Stage 3: dedup ----------


_DEDUP_KEYS = (
    "MATCH NOT FOUND",
    "MATCH NOT FOUND RELATIONS",
    "MATCH NOT FOUND INSTANCES",
)

# Share of the model's output budget one dedup batch may claim. Dedup echoes
# its input back, so output size tracks input size and the OUTPUT cap -- not
# the context window -- is the binding constraint. 0.6 leaves room for the
# response being somewhat larger than the request (merged DESCRIPTIONs, an
# added common parent from rule 4).
_DEDUP_INPUT_SHARE = 0.6

# Fallback only. dedup runs match_dedup on gpt-4.1 at max_tokens=32768 against
# the ~2M TPM tier, so it wants the same careful value as Stage 2 -- but it is
# a SEPARATE knob because a run can have many dedup batches and few Stage-2
# chunks, or vice versa. Measured: 32 batches took ~15-18 min at 4.
_DEDUP_CONCURRENCY = 4


def resolve_expansion_concurrency(
    app_cfg: dict[str, Any],
    *,
    classification: int | None = None,
    proposal: int | None = None,
    expansion: int | None = None,
) -> tuple[int, int]:
    """(stage1, stage2) concurrency. CLI flag > per-stage config > legacy > 8.

    Stage 1 and Stage 2 must resolve INDEPENDENTLY: chunk_classification runs
    gpt-4.1-mini on a ~10M TPM tier while class_proposal runs gpt-4.1 at
    max_tokens=32768 on ~2M. One shared value pinned the cheap stage to the
    expensive stage's safe limit.

    `expansion` is the legacy single flag; it still applies to BOTH when no
    per-stage value is given, so existing invocations are unchanged.
    """
    conc = app_cfg.get("concurrency", {}) or {}
    legacy = int(
        expansion
        if expansion is not None
        else (app_cfg.get("expansion", {}) or {}).get("max_concurrent_llm_calls", 8)
    )
    s1 = int(classification if classification is not None
             else conc.get("chunk_classification", legacy))
    s2 = int(proposal if proposal is not None
             else conc.get("class_proposal", legacy))
    return max(1, s1), max(1, s2)


def _dedup_concurrency() -> int:
    """concurrency.dedup, falling back to class_proposal then the legacy cap."""
    from backend.app.core.config import get_settings

    cfg = get_settings().app_config
    c = cfg.get("concurrency", {}) or {}
    return max(1, int(c.get(
        "dedup",
        c.get("class_proposal",
              (cfg.get("expansion", {}) or {}).get("max_concurrent_llm_calls",
                                                   _DEDUP_CONCURRENCY)),
    )))


class DedupFailedError(RuntimeError):
    """Dedup could not complete, so the ontology must not be written.

    This used to be a caught-and-printed warning that returned the input
    unchanged. The run then "succeeded" while emitting proposals that had
    never been deduplicated -- 757 classes became 4,942, 3,007 of them
    orphans needing synthetic parents, and entity extraction downstream
    reused only 48 of 4,422 minted entities because duplicate classes
    crowded the fixed top-50 candidate list. A stopped run is far cheaper.
    """


def _existing_concept_names(matches_found: list[dict[str, Any]]) -> list[str]:
    """Local names of already-matched classes, for dedup rule 1.

    MATCHES FOUND entries carry {IRI, TEXT_SNIPPET}; the snippets are the
    bulk of the payload and the model only needs to know which concepts
    exist, so send local names alone.
    """
    names: list[str] = []
    seen: set[str] = set()
    for entry in matches_found or []:
        iri = str(entry.get("IRI", "") or "")
        local = iri.rsplit("#", 1)[-1].rsplit("/", 1)[-1].strip()
        key = local.lower()
        if local and key not in seen:
            seen.add(key)
            names.append(local)
    return names


def _dedup_merge_key(kind: str, entry: dict[str, Any]) -> str:
    """Deterministic identity for cross-batch collapse.

    Batching splits duplicate pairs across requests, so no single LLM call
    sees both halves. This second, free pass catches the exact-match subset
    of what the split hid.
    """
    def norm(v: Any) -> str:
        return " ".join(str(v or "").split()).strip().lower()

    if kind == "MATCH NOT FOUND RELATIONS":
        # Same LABEL with different endpoints is a DIFFERENT relation.
        return f"{norm(entry.get('LABEL'))}|{norm(entry.get('DOMAIN'))}|{norm(entry.get('RANGE'))}"
    if kind == "MATCH NOT FOUND INSTANCES":
        return norm(entry.get("CANONICAL_FORM") or entry.get("LABEL"))
    return norm(entry.get("LABEL"))


def _merge_dedup_batches(
    per_batch: list[dict[str, Any]], existing: set[str]
) -> dict[str, list[dict[str, Any]]]:
    """Collapse per-batch results, first occurrence wins."""
    out: dict[str, list[dict[str, Any]]] = {k: [] for k in _DEDUP_KEYS}
    seen: dict[str, set[str]] = {k: set() for k in _DEDUP_KEYS}
    for result in per_batch:
        for key in _DEDUP_KEYS:
            for entry in result.get(key) or []:
                if not isinstance(entry, dict):
                    continue
                ident = _dedup_merge_key(key, entry)
                if not ident or ident in seen[key]:
                    continue
                # Belt-and-braces on rule 6: never let an already-existing
                # class re-enter as a "new" proposal.
                if key == "MATCH NOT FOUND" and ident in existing:
                    continue
                seen[key].add(ident)
                out[key].append(entry)
    return out


def _cluster_text(key: str, entry: dict[str, Any]) -> str:
    """What to embed when deciding which items belong in the same batch.

    Label carries most of the signal; the description disambiguates same-named
    concepts from different domains. Relations are identified by their endpoints
    as much as their verb, so those go in too.
    """
    label = str(entry.get("LABEL") or entry.get("CANONICAL_FORM") or "")
    desc = " ".join(str(entry.get("DESCRIPTION") or "").split()[:25])
    if key == "MATCH NOT FOUND RELATIONS":
        return f"{label} ({entry.get('DOMAIN')} -> {entry.get('RANGE')}): {desc}"
    return f"{label}: {desc}"


async def _plan_dedup_batches(
    merged_results: dict[str, Any], existing_concepts: list[str], max_tokens: int,
    token_ratio: float = 1.0,
) -> list[dict[str, Any]]:
    """Split the proposal set into batches that fit `max_tokens` of output.

    The three proposal lists are batched independently: they are deduplicated
    against each other only within their own kind, so a batch never needs to
    mix them.

    Within a kind, items are first ordered by semantic cluster so that
    near-duplicates land in the SAME request. Without this, batching quietly
    reintroduces duplicates: the LLM can only collapse what one call sees, and
    the deterministic post-merge catches exact string matches only -- so
    'USA' and 'United States' in different batches both survive.
    """
    # max_tokens is in the MODEL's tokens, the counts below are local
    # (tiktoken): token_ratio converts (Claude counts this JSON ~1.8x).
    budget = max(1, int(max_tokens * _DEDUP_INPUT_SHARE / max(1.0, token_ratio)))
    # Rule 1 needs the existing-concept list in EVERY batch, so it is fixed
    # overhead that has to come out of the per-batch budget.
    overhead = count_tokens(json.dumps(existing_concepts, ensure_ascii=False))
    per_batch_budget = max(1, budget - overhead)

    batches: list[dict[str, Any]] = []
    for key in _DEDUP_KEYS:
        items = [e for e in (merged_results.get(key) or []) if isinstance(e, dict)]
        if not items:
            continue
        groups = batch_by_token_budget(
            await order_by_semantic_cluster(
                items, render=lambda e, k=key: _cluster_text(k, e)
            ),
            render=lambda e: json.dumps(e, ensure_ascii=False, default=str),
            max_tokens=per_batch_budget,
        )
        for group in groups:
            batches.append({key: group})
    return batches


def _dedup_token_sample(merged_results: dict[str, Any], per_kind: int = 150) -> str:
    """Proposals of every kind, rendered as the batches render them, for
    measuring the model's tokens per local token."""
    sample = [e for k in _DEDUP_KEYS
              for e in [x for x in (merged_results.get(k) or []) if isinstance(x, dict)][:per_kind]]
    return json.dumps(sample, ensure_ascii=False, default=str)


def _split_dedup_batch(batch: dict[str, Any]) -> list[dict[str, Any]]:
    """Halve a dedup batch across all of its proposal lists.

    `_plan_dedup_batches` emits one batch PER KEY, so in practice a batch holds
    a single list and this just halves it. Every key is split at its midpoint
    anyway, rather than moving whole lists between halves: if a multi-key batch
    ever reaches here, sending one half nothing but relations would change what
    the prompt is being asked to do, not just how much of it.

    Returns [batch] unchanged when there is nothing left to split -- the caller
    treats that as unrecoverable rather than looping.
    """
    total = sum(len(batch.get(k) or []) for k in _DEDUP_KEYS)
    if total < 2:
        return [batch]
    left: dict[str, Any] = {}
    right: dict[str, Any] = {}
    for key in _DEDUP_KEYS:
        items = list(batch.get(key) or [])
        mid = len(items) // 2
        left[key], right[key] = items[:mid], items[mid:]
    for extra in batch:
        if extra not in _DEDUP_KEYS:
            left[extra] = right[extra] = batch[extra]
    if not any(left.get(k) for k in _DEDUP_KEYS) or not any(
        right.get(k) for k in _DEDUP_KEYS
    ):
        return [batch]
    return [left, right]


_OMITTED_BATCH = 20      # left-out classes per request of the second look
_OMITTED_NEIGHBOURS = 4  # accepted classes shown for each of them


async def _merge_omitted(router: LLMRouter, proposed: dict[str, Any], merged: dict[str, Any],
                         existing: set[str], sem: asyncio.Semaphore) -> dict[str, str]:
    """{left-out class label: label of the class it is a duplicate of}, for the
    classes the dedup reply did not return. Never raises: without an answer the
    classes are simply restored, as before."""
    import numpy as np

    from backend.app.services.embeddings import Embedder
    from backend.app.services.prompts import match_dedup_omitted
    from backend.app.services.semantic_grouping import _embed_compact

    kind = "MATCH NOT FOUND"
    kept = [e for e in merged.get(kind) or [] if isinstance(e, dict) and e.get("LABEL")]
    seen = {_dedup_merge_key(kind, e) for e in kept} | existing
    left: list[dict[str, Any]] = []
    for e in proposed.get(kind) or []:
        if isinstance(e, dict) and (k := _dedup_merge_key(kind, e)) and k not in seen:
            seen.add(k)
            left.append(e)
    if not left or len(left) + len(kept) < 2:
        return {}
    try:
        left = await order_by_semantic_cluster(left, render=lambda e: _cluster_text(kind, e))
        vec = np.asarray(await _embed_compact(Embedder(), [_cluster_text(kind, e) for e in [*left, *kept]]))
        vec = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
    except Exception as exc:
        print(f"[stage3] second look at {len(left)} left-out class(es) skipped ({type(exc).__name__}: {exc})")
        return {}
    known = vec[len(left):]
    found: dict[str, str] = {}

    async def ask(start: int) -> None:
        batch = left[start:start + _OMITTED_BATCH]
        near: list[dict[str, Any]] = []
        if kept:
            best = np.argsort(-(vec[start:start + len(batch)] @ known.T), axis=1)[:, :_OMITTED_NEIGHBOURS]
            near = [kept[i] for i in dict.fromkeys(int(i) for row in best for i in row)]
        system, user = match_dedup_omitted(batch, near)
        try:
            async with sem:
                out = await router.chat("match_dedup", system=system, user=user)
            merges = (extract_json_from_output(out.text) or {}).get("merges") or []
        except Exception as exc:
            print(f"[stage3] second look: a batch of {len(batch)} failed ({type(exc).__name__}: {exc}); kept as they are")
            return
        ids = {f"P{n}": e for n, e in enumerate(batch, 1)} | {f"K{n}": e for n, e in enumerate(near, 1)}
        for m in merges if isinstance(merges, list) else []:
            if not isinstance(m, dict):
                continue
            a, b = str(m.get("id")), str(m.get("into"))
            if a.startswith("P") and a in ids and b in ids and a != b:
                found[str(ids[a]["LABEL"])] = str(ids[b]["LABEL"])

    await asyncio.gather(*(ask(i) for i in range(0, len(left), _OMITTED_BATCH)))
    out: dict[str, str] = {}
    for a in found:  # follow P -> P -> K; a loop keeps its first member
        b, path = found[a], {a}
        while b in found and b not in path:
            path.add(b)
            b = found[b]
        if b in path:
            b = min(path)
        if b != a:
            out[a] = b
    print(f"[stage3] second look: {len(left)} class(es) left out by the dedup replies, {len(out)} merged into "
          f"another class, {len(left) - len(out)} kept")
    return out


async def _dedup(
    router: LLMRouter,
    merged_results: dict[str, Any],
    concurrency: int | None = None,
    renames: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Stage 3: collapse duplicate MATCH NOT FOUND across chunks. `renames`, when
    given, receives {proposed label: the label it was merged into} for the
    merges the second look names (`_merge_omitted`).

    Batched: the whole merged set in one request crossed gpt-4.1's context
    limit at ~90-100 documents. Raises DedupFailedError if any batch fails,
    rather than silently returning un-deduplicated input.
    """
    if not any(merged_results.get(k) for k in _DEDUP_KEYS):
        return merged_results  # nothing to dedup; skip the LLM call

    matches_found = merged_results.get("MATCHES FOUND", [])
    existing_concepts = _existing_concept_names(matches_found)
    _dedup_spec = router.task_spec("match_dedup")
    # Batches are sized against the ANSWER budget. `batch_budget_tokens` lets a
    # reasoning ("thinking") model get a larger max_tokens for its trace
    # without also changing how much each batch holds. Default: max_tokens.
    max_tokens = int(_dedup_spec.get("batch_budget_tokens", _dedup_spec.get("max_tokens", 4096)))
    ratio = (await router.token_ratio("match_dedup", _dedup_token_sample(merged_results))
             if hasattr(router, "token_ratio") else 1.0)     # stub routers in tests
    batches = await _plan_dedup_batches(merged_results, existing_concepts, max_tokens,
                                        token_ratio=ratio)
    n = len(batches)
    if n > 1:
        print(f"[stage3] dedup: {n} batches (output budget {max_tokens} tok/batch, "
              f"{ratio:.2f} model tokens per local token)")

    cost_before = router.total_cost_usd
    results: list[dict[str, Any]] = [None] * n  # type: ignore[list-item]
    failures: list[str] = []
    _dc = int(concurrency) if concurrency is not None else _dedup_concurrency()
    if n > 1:
        print(f"[stage3] dedup concurrency = {_dc}")
    sem = asyncio.Semaphore(rate_gate.at_once(_dc))

    async def _attempt(batch: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        """One dedup request. Returns (parsed, reason) -- reason names WHY it
        failed, so truncation and malformed output stay distinguishable."""
        system, user = PROMPTS["match_dedup"](batch, existing_concepts)
        try:
            out = await router.chat("match_dedup", system=system, user=user)
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}"
        cleaned = extract_json_from_output(out.text)
        if isinstance(cleaned, dict):
            return cleaned, ""
        if out.finish_reason == "length":
            return None, (
                f"reply truncated at max_tokens ({len(out.text)} chars); "
                "batch output exceeded the model's cap"
            )
        return None, "response was not parseable JSON (finish_reason=%s)" % (
            out.finish_reason or "unknown"
        )

    async def _one(i: int, batch: dict[str, Any]) -> None:
        """Run one batch, recovering from a failure rather than dooming the run.

        A single unparseable batch used to abort everything -- correct in that
        it refused to emit an un-deduplicated ontology, but it discarded 31
        good batches and a 65-minute, ~$25 run over one bad response.

        Two recovery steps, matched to the two causes:
          1. Retry once as-is. A transient malformed reply is just a reroll.
          2. Split the batch in half and run both. If the reply was truncated
             at max_tokens, halving the input halves the echo, which is the
             only thing that actually fixes it.
        Still raises if a half fails on its own -- that is a real problem.
        """
        async with sem:
            parsed, reason = await _attempt(batch)
            if parsed is not None:
                results[i] = parsed
                return

            print(f"[stage3] batch {i + 1}/{n} failed ({reason}); retrying")
            parsed, reason2 = await _attempt(batch)
            if parsed is not None:
                results[i] = parsed
                return

            halves = _split_dedup_batch(batch)
            if len(halves) < 2:
                failures.append(f"batch {i + 1}/{n}: {reason2} (too small to split)")
                return

            print(
                f"[stage3] batch {i + 1}/{n} failed again ({reason2}); "
                f"splitting into {len(halves)} and retrying"
            )
            recovered: list[dict[str, Any]] = []
            for half in halves:
                sub, sub_reason = await _attempt(half)
                if sub is None:
                    failures.append(f"batch {i + 1}/{n} (split half): {sub_reason}")
                    return
                recovered.append(sub)
            # Fold the halves back into one batch-shaped result.
            results[i] = _merge_dedup_batches(
                recovered, {c.lower() for c in existing_concepts}
            )
            print(f"[stage3] batch {i + 1}/{n} recovered after split")

    await asyncio.gather(*[_one(i, b) for i, b in enumerate(batches)])

    if failures:
        raise DedupFailedError(
            f"{len(failures)}/{n} dedup batch(es) failed; refusing to emit an "
            f"un-deduplicated ontology. Failures: " + "; ".join(failures[:5])
        )

    merged = _merge_dedup_batches(
        [r for r in results if r], {c.lower() for c in existing_concepts}
    )

    # ---- RECONCILE: restore entries the model silently dropped ----
    #
    # Stage 3 is a FILTER, not a summariser: rules 1/2/5 say what to remove or
    # merge, and everything else is supposed to come back unchanged. It does
    # not. Measured on two corpora, the same ~64% of proposals vanish:
    #
    #     finance  1632 -> 550      pharma  509 -> 186
    #
    # against a genuine near-duplicate rate of ~6% -- the batch clusterer
    # reports only 21 of 341 class clusters with more than one member, so
    # there is nothing for the other 320 to have been merged INTO. The
    # survivors confirm it: `WindFacility` AND `WindFarm`, `PowerPurchaseContract`
    # AND `PowerPurchaseAgreement` both came back, while 259 unique classes did
    # not. It keeps duplicates and drops singletons -- the inverse of its job.
    #
    # This is not a keying bug: `_dedup_merge_key` returns a non-empty key for
    # all 1,717 proposals in that run, so nothing is lost in the merge above.
    # The model is simply returning short lists.
    #
    # So the input is treated as the source of truth. Anything the model did
    # not return is put back. The cost of being wrong here is a surviving
    # near-duplicate; the cost of trusting the model is a class that no entity
    # can ever be typed as, which is what drove a 25% extraction abstention
    # rate downstream. Duplicates are visible and mergeable later; missing
    # classes are silent.
    # Classes get a second look first: small batches, each left-out class beside
    # the ones most like it, and only a merge the model names removes one.
    into = await _merge_omitted(router, merged_results, merged, {c.lower() for c in existing_concepts}, sem)
    if renames is not None:
        renames.update(into)
    gone = {_dedup_merge_key("MATCH NOT FOUND", {"LABEL": a}): b for a, b in into.items()}
    restored: dict[str, int] = {}
    for key in _DEDUP_KEYS:
        have = {
            _dedup_merge_key(key, e)
            for e in merged.get(key) or []
            if isinstance(e, dict)
        }
        for entry in merged_results.get(key) or []:
            if not isinstance(entry, dict):
                continue
            ident = _dedup_merge_key(key, entry)
            if not ident or ident in have:
                continue
            if key == "MATCH NOT FOUND" and ident in gone:
                continue
            # Rule 1 still applies: never resurrect an already-existing class.
            if key == "MATCH NOT FOUND" and ident in {
                c.lower() for c in existing_concepts
            }:
                continue
            have.add(ident)
            merged[key].append(entry)
            restored[key] = restored.get(key, 0) + 1
    if restored:
        _detail = ", ".join(f"{k}={v}" for k, v in sorted(restored.items()))
        print(
            f"[stage3] reconciled: restored {sum(restored.values())} proposal(s) "
            f"the dedup model dropped without merging them ({_detail}). A large "
            f"number here means Stage 3 is discarding rather than deduplicating."
        )

    if gone:  # what named a merged class names the class it went into
        for key, fields in (("MATCH NOT FOUND", ("PARENT_LABEL",)), ("MATCH NOT FOUND RELATIONS", ("DOMAIN", "RANGE")),
                            ("MATCH NOT FOUND INSTANCES", ("TYPE_LABEL",))):
            merged[key] = [{**e, **{f: gone[k] for f in fields
                                    if (k := _dedup_merge_key("MATCH NOT FOUND", {"LABEL": e.get(f)})) in gone}}
                           if isinstance(e, dict) else e for e in merged.get(key) or []]
        for e in merged["MATCH NOT FOUND"]:  # never its own parent
            if isinstance(e, dict) and e.get("PARENT_LABEL") and e["PARENT_LABEL"] == e.get("LABEL"):
                e["PARENT_LABEL"] = "NONE"

    # ---- ORPHANED INSTANCE TYPES: an instance typed to a class that does
    # not exist ----
    #
    # Stage 3 emits instances carrying a TYPE_LABEL, and nothing guarantees a
    # class of that name survives. Measured on the finance build, 110 distinct
    # TYPE_LABELs had no surviving class. The reconciliation above restores the
    # 52 that WERE proposed and dropped; the rest were never proposed at all --
    # the model named a type while deduplicating without adding the class.
    #
    # Stage 4 does not mint one either: `extend_ontology_with_instances`
    # resolves TYPE_LABEL against the class index and silently falls back to a
    # generic type when it misses, so the instance survives with its type
    # discarded. Downstream that is a class extraction can never assign, which
    # is how "Department of Energy" ends up abstained.
    #
    # Synthesising the class here keeps Stage 3's own output internally
    # consistent. The instance-shaped guard still applies: a TYPE_LABEL that
    # names one specific thing rather than a kind is NOT promoted to a class --
    # that is the `ChollaUnit4` failure, and it is not worth reintroducing to
    # save a type label.
    _class_keys = {
        _dedup_merge_key("MATCH NOT FOUND", e)
        for e in merged.get("MATCH NOT FOUND") or []
        if isinstance(e, dict)
    } | {c.lower() for c in existing_concepts}
    _synth: list[str] = []
    for inst in merged.get("MATCH NOT FOUND INSTANCES") or []:
        if not isinstance(inst, dict):
            continue
        tl = " ".join(str(inst.get("TYPE_LABEL") or "").split()).strip()
        if not tl or tl.upper() == "NONE" or tl.lower() in _class_keys:
            continue
        # An IRI-shaped TYPE_LABEL already names a class directly --
        # `extend_ontology_with_instances` looks it up in `classes_dict`, which
        # is keyed BY IRI, so it resolves without help. `existing_concepts`
        # holds labels, not IRIs, so comparing against it wrongly reports these
        # as orphans: the first run of this code minted classes literally named
        # `http://www.w3.org/ns/org#Organization`.
        if "://" in tl or "#" in tl:
            continue
        unfit, _reason = _looks_like_entity_not_class(tl)
        if unfit:
            continue
        _class_keys.add(tl.lower())
        _synth.append(tl)
        merged["MATCH NOT FOUND"].append({
            "LABEL": tl,
            "DESCRIPTION": f"A kind of thing; inferred from instances typed {tl}.",
            "PARENT_LABEL": "NONE",
        })
    if _synth:
        print(
            f"[stage3] synthesised {len(_synth)} class(es) for instance types "
            f"that had no class (e.g. {', '.join(sorted(_synth)[:4])}). Without "
            f"these the instances keep their type only as a dangling label."
        )

    merged["MATCHES FOUND"] = matches_found  # never sent, never modified
    spent = router.total_cost_usd - cost_before
    before = sum(len(merged_results.get(k) or []) for k in _DEDUP_KEYS)
    after = sum(len(merged[k]) for k in _DEDUP_KEYS)
    print(
        f"[stage3] dedup DONE: {before} -> {after} proposals "
        f"({n} batch(es), ${spent:.4f})"
    )
    return merged


# ---------- Layer G: top-level concept grouping (one LLM call) ----------


_CONCEPT_GROUPING_BATCH_SIZE = 150
_CONCEPT_GROUPING_MIN_SPLIT = 10


async def _propose_concept_grouping(
    router: LLMRouter,
    orphan_classes: list[dict[str, Any]],
    concurrency: int = 8,
    roots: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Ask gpt-4.1 to propose 5-15 high-level concept classes that group
    the orphan-class list, plus an assignment per orphan.

    BATCHING: each ASSIGNMENT entry in the response is ~30-50 tokens of
    JSON. With max_tokens=8192 on the LLM, the response cap is ~150-200
    orphans before responses get truncated mid-JSON. So we chunk the
    orphans into batches of `_CONCEPT_GROUPING_BATCH_SIZE` each, fire up to
    `concurrency` at once (batches are independent; concept proposals are
    merged case-insensitively by label, in batch order, so the result is
    the same as firing them one after another), then return a single
    merged result. One after another, 30-45k orphans at 10M corpus tokens
    meant 200-300 sequential calls (2-5 h).

    Returns the parsed + merged JSON or an empty shape on any failure --
    this pass is purely additive; it must never break the pipeline."""
    empty = {"NEW_SUBCONCEPTS": [], "ASSIGNMENTS": []}
    if not orphan_classes:
        return empty

    # Split into batches.
    batches = [
        orphan_classes[i : i + _CONCEPT_GROUPING_BATCH_SIZE]
        for i in range(0, len(orphan_classes), _CONCEPT_GROUPING_BATCH_SIZE)
    ]
    if len(batches) > 1:
        print(
            f"[stage4-G] concept_grouping: chunking {len(orphan_classes)} "
            f"orphans into {len(batches)} batches of <= {_CONCEPT_GROUPING_BATCH_SIZE}"
        )

    merged_concepts: dict[str, dict[str, Any]] = {}  # lower-case LABEL -> entry
    merged_assignments: list[dict[str, Any]] = []

    sem = asyncio.Semaphore(rate_gate.at_once(max(1, concurrency)))

    async def _one(i: int, batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Replies for one batch. A failed or unparseable reply, usually cut off
        at the token limit, is retried as two halves, so a batch is only lost
        once it is too small to split. Losing one left a third of the orphans
        ungrouped in 4 of 8 replays (2026-11-03)."""
        system, user = PROMPTS["concept_grouping"](batch, roots)
        parsed = None
        async with sem:
            try:
                result = await router.chat("concept_grouping", system=system, user=user)
                parsed = extract_json_from_output(result.text)
            except Exception as exc:
                print(f"[stage4-G] batch {i+1}/{len(batches)} LLM call failed: {exc}")
        if isinstance(parsed, dict):
            return [parsed]
        if len(batch) < _CONCEPT_GROUPING_MIN_SPLIT:
            print(f"[stage4-G] batch {i+1}/{len(batches)}: {len(batch)} orphan(s) lost, no usable reply")
            return []
        print(f"[stage4-G] batch {i+1}/{len(batches)}: no usable reply for {len(batch)} orphans, splitting")
        mid = len(batch) // 2
        halves = await asyncio.gather(_one(i, batch[:mid]), _one(i, batch[mid:]))
        return [*halves[0], *halves[1]]

    results = await asyncio.gather(*[_one(i, b) for i, b in enumerate(batches)])
    for parsed in (reply for replies in results for reply in replies):  # batch order: first label wins
        # Merge concepts (case-insensitive dedup by LABEL).
        for entry in (list(parsed.get("NEW_SUBCONCEPTS") or [])
                      + list(parsed.get("TOP_LEVEL_CONCEPTS") or [])):
            if not isinstance(entry, dict):
                continue
            label = str(entry.get("LABEL") or "").strip()
            if not label:
                continue
            key = label.lower()
            if key not in merged_concepts:
                merged_concepts[key] = entry

        # Append assignments verbatim.
        for entry in parsed.get("ASSIGNMENTS") or []:
            if isinstance(entry, dict):
                merged_assignments.append(entry)

    return {
        "NEW_SUBCONCEPTS": list(merged_concepts.values()),
        "ASSIGNMENTS": merged_assignments,
    }


# ---------- Layer H: post-Stage-4 misclassification audit ----------

# Batch size for the classification_audit prompt. Items are ~80-120 tokens
# of JSON each. With max_tokens=4096 on the LLM, ~50 per batch keeps the
# response well within the cap.
_CLASSIFICATION_AUDIT_BATCH_SIZE = 50

# Corporate-suffix patterns. A LABEL containing any of these (case-insensitive,
# word-boundary respecting) signals the entity is an organization.
_CORPORATE_SUFFIXES: tuple[str, ...] = (
    " inc", " inc.", ", inc", " ltd", " ltd.", ", ltd", " corp", " corp.",
    " corporation", " industries", " petrochemicals", " petroleum",
    " company", " co.", " co ltd", " group", " plc", " gmbh", " s.a.",
    " holdings", " bank ", " bank of ", " university", " federation",
    " association", " council ",
)

# Event-keyword patterns. A LABEL containing any of these is almost
# certainly an event named after a place/entity.
_EVENT_KEYWORDS: tuple[str, ...] = (
    "crisis", "closure", "war", "disruption", "shortage", "conflict",
    "incident", "shutdown", "blockage", "attack", "sanctions", "embargo",
    "dispute", "treaty", "escalation", "mobilization", "summit",
)

# Role-keyword patterns. A LABEL that matches one of these exactly (after
# normalisation) is a role type.
_ROLE_LABELS: frozenset[str] = frozenset({
    "president", "primeminister", "prime minister", "chancellor",
    "ceo", "cfo", "cto", "coo", "chairman", "chairwoman", "chairperson",
    "founder", "director", "minister", "secretary",
})


def _label_of(rec: dict[str, Any]) -> str:
    """First non-empty label string for a class record."""
    for lab in (rec.get("labels") or []):
        if isinstance(lab, str) and lab.strip():
            return lab.strip()
        if isinstance(lab, dict):
            v = lab.get("value")
            if isinstance(v, str) and v.strip():
                return v.strip()
    name = rec.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return ""


def _is_newly_created(rec: dict[str, Any]) -> bool:
    """A class minted from MATCH NOT FOUND in this run is tagged in
    semantic_role.reasons. Existing classes from source ontologies have
    no such marker."""
    sr = rec.get("semantic_role")
    if not isinstance(sr, dict):
        return False
    reasons = sr.get("reasons") or []
    return any(isinstance(r, str) and "MATCH NOT FOUND" in r for r in reasons)


def _has_corporate_suffix(label: str) -> bool:
    lower = " " + label.lower() + " "
    return any(s in lower for s in _CORPORATE_SUFFIXES)


def _has_event_keyword(label: str) -> bool:
    lower = label.lower()
    return any(re.search(rf"\b{re.escape(kw)}\b", lower) for kw in _EVENT_KEYWORDS)


def _looks_like_person_name(label: str) -> bool:
    """Two- or three-word capitalised names with no corporate / event /
    role tokens. Heuristic; the LLM gives the final verdict."""
    if _has_corporate_suffix(label) or _has_event_keyword(label):
        return False
    parts = label.split()
    if len(parts) < 2 or len(parts) > 4:
        return False
    # All parts start with an uppercase letter, no digits.
    if not all(p[:1].isupper() and not any(c.isdigit() for c in p) for p in parts):
        return False
    # Filter out obvious non-person patterns.
    blocked = {"of", "the", "and", "in", "on", "for", "to", "at"}
    if any(p.lower() in blocked for p in parts):
        return False
    return True


def _first_parent_label(rec: dict[str, Any], classes_dict: dict[str, Any]) -> str:
    """Return the first superclass's local-name or label (whichever is
    informative). owl:Thing returns 'owl:Thing'."""
    for sup in (rec.get("superclasses") or []):
        if not isinstance(sup, dict):
            continue
        iri = sup.get("iri")
        if not iri:
            continue
        if iri.endswith("#Thing") or iri.endswith("/Thing"):
            return "owl:Thing"
        parent_rec = classes_dict.get(iri)
        if parent_rec:
            lab = _label_of(parent_rec)
            if lab:
                return lab
        # Fall back to local name.
        return iri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    return "owl:Thing"


def _instance_label_set(instances_dict: dict[str, Any] | None) -> frozenset[str]:
    """Lowercased, space-stripped labels of every minted INSTANCE.

    Used to spot eponymous classes -- a class label that is also an instance
    label almost always means one named thing got minted twice, once as a
    category and once as the individual it actually is.
    """
    out: set[str] = set()
    for rec in (instances_dict or {}).values():
        if not isinstance(rec, dict):
            continue
        labels = rec.get("labels") or []
        cands = list(labels) if isinstance(labels, list) else []
        for extra in (rec.get("canonical_form"), rec.get("name")):
            if isinstance(extra, str):
                cands.append(extra)
        for lbl in cands:
            if isinstance(lbl, str) and lbl.strip():
                out.add(re.sub(r"[^a-z0-9]", "", lbl.lower()))
    out.discard("")
    return frozenset(out)


def _is_suspicious(
    iri: str,
    rec: dict[str, Any],
    classes_dict: dict[str, Any],
    instance_labels: frozenset[str] | None = None,
) -> bool:
    """Quick deterministic filter to decide whether a newly-created class
    is worth a (paid) LLM audit. Returns True if any of:
      - parent is owl:Thing
      - LABEL has corporate suffix but parent isn't Organization-shaped
      - LABEL has event keyword but parent isn't Event-shaped
      - LABEL looks like a person name (regardless of parent -- people
        should be instances, not classes)
      - LABEL matches a role label but parent isn't Role-shaped
      - LABEL has a WEAK individual shape (`_looks_like_individual_weak`)
      - LABEL is a disjunction ("X or Y"), which is not a class at all
    """
    label = _label_of(rec)
    if not label:
        return False
    parent = _first_parent_label(rec, classes_dict).lower()

    if parent == "owl:thing":
        return True

    if _has_corporate_suffix(label) and "organization" not in parent and "organisation" not in parent:
        return True
    if _has_event_keyword(label) and "event" not in parent and "crisis" not in parent and "conflict" not in parent:
        return True
    if _looks_like_person_name(label):
        return True
    if label.lower().replace(" ", "") in _ROLE_LABELS and "role" not in parent:
        return True
    # Weak individual shapes: series designators (`ASU2019-01`) and CamelCase
    # trailing enumerators (`ChollaUnit4`). These deliberately do NOT demote
    # deterministically -- `COVID19` has the same shape as `ASU2019-01` and is
    # a genuine class -- so this is the one place they get adjudicated, by an
    # LLM that can read the label and description together. That is what keeps
    # the guard working on domains these patterns never anticipated.
    weak, _reason = _looks_like_individual_weak(label)
    if weak:
        return True
    # Eponymous: this label was ALSO minted as an individual. Measured on a
    # utility 10-K, 29 of 393 new classes were like this -- `PacifiCorp`,
    # `MidAmericanEnergy`, `SierraPacific`, and the states `Utah`, `Oregon`,
    # `California`. Extraction then typed each one to its own eponymous class,
    # so `AESO` the class had exactly one member: AESO. A shape rule cannot
    # see this (nothing about "PacifiCorp" looks wrong in isolation) -- only
    # the coincidence with the instance list can.
    if instance_labels:
        if re.sub(r"[^a-z0-9]", "", label.lower()) in instance_labels:
            return True
    # A disjunction label is never a class. These come from relation-endpoint
    # auto-minting (`SegmentOperatingExpense or SegmentAsset` carries
    # `auto_created_from_relation`); 1d stops new ones, this catches any that
    # still arrive (e.g. straight from a Stage-2 proposal).
    if split_disjunction_label(_split_camel(label)):
        return True
    return False


def _classification_audit_cache_key(items: list[dict[str, Any]], model: str) -> str:
    """SHA-256 over the canonical JSON of the audit batch. Same items in
    the same order produce the same key (deterministic cache hits)."""
    import hashlib
    canonical = json.dumps(items, sort_keys=True, ensure_ascii=False)
    h = hashlib.sha256()
    h.update(b"audit-v1|")
    h.update(cache_identity(model).encode("utf-8"))
    h.update(b"|")
    h.update(canonical.encode("utf-8"))
    return h.hexdigest()


def _build_audit_items(
    classes_dict: dict[str, Any],
    instances_dict: dict[str, Any] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Find every NEWLY-CREATED class whose current placement is
    suspicious. Returns (iri, item_dict_for_llm) tuples preserving
    classes_dict order so audit batches are deterministic.

    `instances_dict` is optional so existing 1-arg callers keep working; when
    given it enables the eponymous-class check."""
    _inst_labels = _instance_label_set(instances_dict)
    items: list[tuple[str, dict[str, Any]]] = []
    for iri, rec in classes_dict.items():
        if not _is_newly_created(rec):
            continue
        if not _is_suspicious(iri, rec, classes_dict, _inst_labels):
            continue
        label = _label_of(rec)
        parent_label = _first_parent_label(rec, classes_dict)
        descr = ""
        for field in ("descriptions", "compact_description", "comments"):
            v = rec.get(field)
            if isinstance(v, str) and v.strip():
                descr = v.strip()
                break
            if isinstance(v, list):
                for vv in v:
                    if isinstance(vv, str) and vv.strip():
                        descr = vv.strip()
                        break
                if descr:
                    break
        items.append((iri, {
            "LABEL": label,
            "CURRENT_PARENT": parent_label,
            "DESCRIPTION": descr[:300],
        }))
    return items


def _find_or_synthesize_parent_iri(
    new_parent_label: str,
    classes_dict: dict[str, Any],
    default_base_iri: str,
) -> str:
    """Look up `new_parent_label` in classes_dict by label match
    (case-insensitive). If not found, synthesize a new class at
    `default_base_iri + slug(label)` and create a minimal record so the
    re-homed children have a real anchor."""
    target = new_parent_label.strip().lower()
    for iri, rec in classes_dict.items():
        for lab in (rec.get("labels") or []):
            if isinstance(lab, str) and lab.strip().lower() == target:
                return iri
            if isinstance(lab, dict):
                v = lab.get("value")
                if isinstance(v, str) and v.strip().lower() == target:
                    return iri
        name = rec.get("name")
        if isinstance(name, str) and name.strip().lower() == target:
            return iri
    # Synthesize a new bucket class.
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", new_parent_label.strip()).strip("_")
    if not slug:
        slug = "auto_bucket"
    new_iri = default_base_iri.rstrip("/").rstrip("#") + "/" + slug
    classes_dict[new_iri] = {
        "iri": new_iri,
        "name": slug,
        "labels": [new_parent_label.strip()],
        "descriptions": [
            f"Auto-created top-level bucket via Layer H classification audit "
            f"({new_parent_label.strip()})."
        ],
        "superclasses": [{
            "iri": "http://www.w3.org/2002/07/owl#Thing",
            "name": "Thing",
        }],
        "semantic_role": {
            "role": "proposed_concept_class",
            "confidence": "rule_based",
            "reasons": ["Created from MATCH NOT FOUND (Layer H audit)"],
            "scores": {},
        },
        "auto_created_via": ["classification_audit"],
    }
    return new_iri


# Parent labels for which a person-shape LABEL is unambiguously an
# individual person, not a class. Layer H overrides the LLM's verdict
# for these cases (force-convert to instance of Person).
_PERSON_PARENT_LABELS: frozenset[str] = frozenset({
    "person", "personrole", "personorrole", "role", "agent",
    "foaf:person", "foaf:agent", "org:role",
})


def _force_convert_person_shape(
    label: str, current_parent_label: str
) -> bool:
    """True when an entity whose LABEL looks like a person name AND
    is currently parented under a Person/PersonRole/Role-shaped class
    SHOULD be converted to an instance, regardless of LLM verdict.

    Catches Layer H's blind spots -- the gpt-4o-mini audit sometimes
    KEEPs entities like "Elon Musk" parented under foaf:Person, even
    though they are obviously individuals, not subclasses."""
    if not _looks_like_person_name(label):
        return False
    p = (current_parent_label or "").strip().lower()
    return p in _PERSON_PARENT_LABELS


def _apply_audit_decision(
    iri: str,
    rec: dict[str, Any],
    decision: dict[str, Any],
    classes_dict: dict[str, Any],
    instances_dict: dict[str, Any],
    default_base_iri: str,
    current_parent_label: str = "",
) -> str:
    """Apply ONE decision to the class. Returns the action that was
    actually applied: 'kept', 'rehomed', 'converted', or 'noop' (if
    validation failed).

    Pre-check: if the entity has a person-name shape AND is parented
    under Person/PersonRole/Role, force CONVERT_TO_INSTANCE under
    Person. Overrides any LLM verdict (the LLM sometimes KEEPs these
    despite the prompt's explicit instruction). `current_parent_label`
    is the label of `rec`'s current parent (caller passes it in to
    avoid re-resolving)."""
    label = _label_of(rec)
    if _force_convert_person_shape(label, current_parent_label):
        decision = dict(decision)
        decision["ACTION"] = "CONVERT_TO_INSTANCE"
        decision["NEW_PARENT"] = "Person"

    action = (decision.get("ACTION") or "").strip().upper()
    new_parent_label = (decision.get("NEW_PARENT") or "").strip()

    if action == "KEEP" or action == "":
        return "kept"

    if action == "RE_HOME":
        if not new_parent_label:
            return "noop"
        new_parent_iri = _find_or_synthesize_parent_iri(
            new_parent_label, classes_dict, default_base_iri
        )
        rec["superclasses"] = [{
            "iri": new_parent_iri,
            "name": classes_dict[new_parent_iri].get("name") or _label_of(classes_dict[new_parent_iri]),
        }]
        # Tag for audit.
        rec.setdefault("auto_created_via", []).append("classification_audit")
        return "rehomed"

    if action == "CONVERT_TO_INSTANCE":
        if not new_parent_label:
            return "noop"
        type_iri = _find_or_synthesize_parent_iri(
            new_parent_label, classes_dict, default_base_iri
        )
        label = _label_of(rec)
        # Build the instance record. The instance keeps the class's IRI
        # so that any existing relations pointing at this entity still
        # resolve (they'll just point at an instance instead of a class).
        instances_dict[iri] = {
            "iri": iri,
            "name": rec.get("name") or label,
            "labels": rec.get("labels") or [label],
            "descriptions": rec.get("descriptions") or [],
            "comments": rec.get("comments") or [],
            "types": [{
                "iri": type_iri,
                "name": classes_dict[type_iri].get("name") or _label_of(classes_dict[type_iri]),
            }],
            "direct_types": [{
                "iri": type_iri,
                "name": classes_dict[type_iri].get("name") or _label_of(classes_dict[type_iri]),
            }],
            "semantic_role": rec.get("semantic_role"),
            "auto_created_via": ["classification_audit"],
        }
        # Drop the class entry.
        del classes_dict[iri]
        return "converted"

    return "noop"


async def run_classification_audit_async(
    classes_dict: dict[str, Any],
    instances_dict: dict[str, Any],
    router: LLMRouter,
    default_base_iri: str = "https://veerla-ramrao.ai/ontology/merged#",
    concurrency: int = 8,
    use_cache: bool = True,
    model_name: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """Layer H: run the LLM-based misclassification audit over the
    newly-created classes in `classes_dict`. Mutates classes_dict and
    instances_dict in place. Returns a summary dict.

    Caches each batch by SHA-256 of its items at
    ~/.cache/your-end-to-end-graphrag-implementation/doc_summaries/
    (the same cache directory as document summaries) under a key
    prefixed with 'audit-v1'. Re-running against the same set of
    suspicious classes costs nothing for LLM calls.
    """
    items = _build_audit_items(classes_dict, instances_dict)
    if not items:
        print("[stage4-H] classification_audit: no suspicious classes -- skipping")
        return {"suspicious": 0, "decisions": 0, "kept": 0, "rehomed": 0,
                "converted": 0, "noop": 0, "llm_calls": 0,
                "cost_usd": 0.0, "batches": 0}

    print(
        f"[stage4-H] classification_audit: {len(items)} suspicious "
        f"class(es) to review (out of {len(classes_dict)} total)"
    )

    # Slice into batches.
    batches: list[list[tuple[str, dict[str, Any]]]] = [
        items[i : i + _CLASSIFICATION_AUDIT_BATCH_SIZE]
        for i in range(0, len(items), _CLASSIFICATION_AUDIT_BATCH_SIZE)
    ]
    print(f"[stage4-H] processing {len(batches)} batch(es) of <= {_CLASSIFICATION_AUDIT_BATCH_SIZE}")

    cache_dir = _doc_summary_cache_dir() if use_cache else None
    sem = asyncio.Semaphore(rate_gate.at_once(concurrency))
    cost_before = router.total_cost_usd

    # Each batch is processed independently; results are merged afterwards.
    batch_decisions: list[list[dict[str, Any]]] = [[] for _ in batches]
    llm_calls = 0
    llm_call_lock = asyncio.Lock()

    async def _one_batch(batch_idx: int, batch: list[tuple[str, dict[str, Any]]]) -> None:
        nonlocal llm_calls
        # Cache lookup
        batch_items = [item for _, item in batch]
        cache_key = _classification_audit_cache_key(batch_items, model_name)
        if cache_dir is not None:
            cached = _doc_summary_cache_load(_doc_summary_cache_path(cache_dir, cache_key))
            if cached:
                try:
                    parsed = json.loads(cached)
                    if isinstance(parsed, dict) and isinstance(parsed.get("DECISIONS"), list):
                        batch_decisions[batch_idx] = parsed["DECISIONS"]
                        return
                except json.JSONDecodeError:
                    pass  # fall through to fresh LLM call
        # LLM call
        async with sem:
            system, user = PROMPTS["classification_audit"](batch_items)
            try:
                result = await router.chat("classification_audit", system=system, user=user)
            except Exception as exc:
                print(f"[stage4-H] batch {batch_idx+1}/{len(batches)} LLM call failed: {exc} — skipping")
                return
            async with llm_call_lock:
                llm_calls += 1
            parsed = extract_json_from_output(result.text)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("DECISIONS"), list):
                print(f"[stage4-H] batch {batch_idx+1}/{len(batches)} response unparseable — skipping")
                return
            decisions = parsed["DECISIONS"]
            batch_decisions[batch_idx] = decisions
            # Cache write
            if cache_dir is not None:
                _doc_summary_cache_save(
                    _doc_summary_cache_path(cache_dir, cache_key),
                    json.dumps({"DECISIONS": decisions}, ensure_ascii=False),
                )

    await asyncio.gather(*[_one_batch(i, batch) for i, batch in enumerate(batches)])

    # Apply decisions. Match by exact LABEL (case-insensitive).
    counters = {"kept": 0, "rehomed": 0, "converted": 0, "noop": 0}
    total_decisions = 0
    for batch_idx, batch in enumerate(batches):
        decisions_by_label: dict[str, dict[str, Any]] = {}
        for d in batch_decisions[batch_idx]:
            if not isinstance(d, dict):
                continue
            lab = (d.get("LABEL") or "").strip().lower()
            if lab:
                decisions_by_label[lab] = d
        for iri, item in batch:
            lab = (item.get("LABEL") or "").strip().lower()
            if not lab or lab not in decisions_by_label:
                counters["noop"] += 1
                continue
            rec = classes_dict.get(iri)
            if rec is None:  # already converted/deleted by an earlier decision pointing at same iri
                continue
            outcome = _apply_audit_decision(
                iri, rec, decisions_by_label[lab],
                classes_dict, instances_dict, default_base_iri,
                current_parent_label=item.get("CURRENT_PARENT", ""),
            )
            counters[outcome] = counters.get(outcome, 0) + 1
            total_decisions += 1

    cost_delta = router.total_cost_usd - cost_before
    print(
        f"[stage4-H] DONE: {total_decisions} decisions applied "
        f"(kept={counters['kept']}, rehomed={counters['rehomed']}, "
        f"converted={counters['converted']}, noop={counters['noop']}), "
        f"{llm_calls} LLM call(s), cost ${cost_delta:.4f}"
    )

    return {
        "suspicious": len(items),
        "decisions": total_decisions,
        "kept": counters["kept"],
        "rehomed": counters["rehomed"],
        "converted": counters["converted"],
        "noop": counters["noop"],
        "llm_calls": llm_calls,
        "cost_usd": round(cost_delta, 6),
        "batches": len(batches),
    }


# ---------- One-time class-metadata compression ----------


_COMPACT_DESCRIPTION_BATCH_SIZE = 20


def _has_useful_text(rec: dict[str, Any]) -> bool:
    """A class is worth summarizing if it has at least one non-trivial
    description or comment string. Empty or single-character text isn't
    worth a round trip."""
    for field in ("descriptions", "comments"):
        for v in rec.get(field) or []:
            if isinstance(v, str) and len(v.strip()) > 3:
                return True
    return False


# Bump when the compact_description prompt changes meaningfully.
_CLASS_DESCRIPTION_VERSION = "v1"


class _ClassDescriptionCache:
    """One small file per class under `cache_root()/class_descriptions/`."""

    def __init__(self, router: Any) -> None:
        spec = (getattr(router, "_tasks", None) or {}).get("compact_description") or {}
        self.model = f"{spec.get('provider')}:{cache_identity(str(spec.get('model')))}"
        self.root = cache_root() / "class_descriptions"

    def _path(self, projection: dict[str, Any]) -> Path:
        import hashlib

        key = json.dumps([_CLASS_DESCRIPTION_VERSION, self.model, projection], sort_keys=True, default=str)
        return self.root / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()}.txt"

    def get(self, projection: dict[str, Any]) -> str | None:
        return _doc_summary_cache_load(self._path(projection))

    def put(self, projection: dict[str, Any], text: str) -> None:
        atomic_write_text(self._path(projection), text)


async def summarize_class_descriptions_async(
    classes_dict: dict[str, Any],
    router: LLMRouter,
    max_cost_usd: float = 5.0,
    batch_size: int = _COMPACT_DESCRIPTION_BATCH_SIZE,
    concurrency: int = 8,
) -> dict[str, Any]:
    """One-time class-metadata compression. Iterate `classes_dict`,
    batch each group of N classes that have non-trivial descriptions or
    comments, send to gpt-4o-mini for a short rewrite, write the result
    back as `compact_description` on each class record.

    The pipeline never re-fires for a class that already has a non-empty
    `compact_description` field. Results are also cached by class address, text
    and model, so another run from the same merge is free.

    Skips classes whose source text is empty or trivial -- they don't
    need a compact_description.

    Returns a summary dict {classes_total, classes_summarized,
    classes_skipped, llm_calls, cost_usd}.
    """
    candidates = [
        (iri, rec) for iri, rec in classes_dict.items()
        if not (rec.get("compact_description") or "").strip()
        and _has_useful_text(rec)
    ]
    print(
        f"[compact-desc] {len(candidates)} class(es) to summarize "
        f"(out of {len(classes_dict)} total; already-summarized + "
        f"trivial classes skipped)"
    )

    # Project to lightweight batch records: just the fields the prompt
    # needs. Keeps each batch under gpt-4o-mini's input limit comfortably.
    def _projection(iri: str, rec: dict[str, Any]) -> dict[str, Any]:
        return {
            "iri": iri,
            "name": rec.get("name") or "",
            "labels": rec.get("labels") or [],
            "descriptions": rec.get("descriptions") or [],
            "comments": rec.get("comments") or [],
        }

    cache = _ClassDescriptionCache(router)
    to_ask: list[dict[str, Any]] = []
    for iri, rec in candidates:
        p = _projection(iri, rec)
        if hit := cache.get(p):
            rec["compact_description"] = hit
        else:
            to_ask.append(p)
    if candidates and len(to_ask) < len(candidates):
        print(f"[compact-desc] {len(candidates) - len(to_ask)} taken from the cache (free)")
    asked = {p["iri"]: p for p in to_ask}
    batches = [to_ask[i : i + batch_size] for i in range(0, len(to_ask), batch_size)]
    print(f"[compact-desc] processing {len(batches)} batch(es) of <= {batch_size}")

    sem = asyncio.Semaphore(rate_gate.at_once(concurrency))
    cost_before = router.total_cost_usd

    async def _one_batch(batch_idx: int, batch: list[dict[str, Any]]) -> None:
        async with sem:
            # Cost-cap check INSIDE the semaphore so an over-budget batch
            # doesn't fire before we notice.
            if router.total_cost_usd - cost_before > max_cost_usd:
                print(f"[compact-desc] batch {batch_idx+1}: cost cap hit, skipping remaining")
                return
            system, user = PROMPTS["compact_description"](batch)
            try:
                result = await router.chat("compact_description", system=system, user=user)
            except Exception as exc:
                print(f"[compact-desc] batch {batch_idx+1} LLM call failed: {exc}")
                return
            parsed = extract_json_from_output(result.text)
            if not isinstance(parsed, dict):
                print(f"[compact-desc] batch {batch_idx+1} response not parseable JSON; skipping")
                return
            for entry in parsed.get("results") or []:
                if not isinstance(entry, dict):
                    continue
                iri = entry.get("iri")
                cd = entry.get("compact_description")
                if isinstance(iri, str) and iri in classes_dict and isinstance(cd, str) and cd.strip():
                    classes_dict[iri]["compact_description"] = cd.strip()
                    if iri in asked:
                        cache.put(asked[iri], cd.strip())

    await asyncio.gather(*[_one_batch(i, b) for i, b in enumerate(batches)])

    summarized = sum(
        1 for _, rec in candidates
        if isinstance(rec.get("compact_description"), str)
        and rec["compact_description"].strip()
    )
    return {
        "classes_total": len(classes_dict),
        "classes_summarized": summarized,
        "classes_skipped": len(classes_dict) - summarized,
        "llm_calls": len(batches),
        "cost_usd": round(router.total_cost_usd - cost_before, 6),
    }


# ---------- Pre-pipeline document summarization (optional) ----------

# Bump this string ONLY when the document_summarize prompt OR the
# summarization strategy changes meaningfully. The version is mixed into each
# cache key so old cached summaries are silently invalidated.
# v4 (2026-07-04): segment-wise summarization for docs >4k tokens (was single
#   over-compressed summary >100k only) -> fuller, proportional summaries.
_DOC_SUMMARY_PROMPT_VERSION = "v4"


def _doc_summary_cache_dir() -> Path:
    """Return the on-disk cache root, creating it if missing."""
    root = cache_root() / "doc_summaries"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _doc_summary_cache_key(text: str, model: str) -> str:
    """SHA-256 over (doc text + model name + prompt version). Changing
    any of these invalidates the cache for that doc."""
    import hashlib

    h = hashlib.sha256()
    h.update(_DOC_SUMMARY_PROMPT_VERSION.encode("utf-8"))
    h.update(b"|")
    h.update(cache_identity(model).encode("utf-8"))
    h.update(b"|")
    h.update(text.encode("utf-8"))
    return h.hexdigest()


def _doc_summary_cache_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / f"{key}.txt"


def _doc_summary_cache_load(path: Path) -> str | None:
    """Return the cached summary if the file exists and is non-empty,
    else None."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError:
        return None
    text = text.strip()
    return text if text else None


def _doc_summary_cache_save(path: Path, text: str) -> None:
    """Atomic write: write to a per-process temp file then rename. POSIX
    rename is atomic within a single filesystem, so concurrent workers
    racing on the same cache key produce a single final file -- no
    partial writes."""
    import os

    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        print(f"[summarize-docs] WARN: cache write failed: {exc}")
        # Clean up the temp file if rename didn't happen.
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def _split_text_into_sub_chunks(
    text: str, max_tokens: int, encoder
) -> list[str]:
    """Split `text` into sub-chunks each within `max_tokens` (no overlap).
    Used only for hierarchical summarization of oversize documents."""
    tokens = encoder.encode(text)
    if len(tokens) <= max_tokens:
        return [text]
    sub_chunks: list[str] = []
    for start in range(0, len(tokens), max_tokens):
        piece = tokens[start : start + max_tokens]
        sub_chunks.append(encoder.decode(piece))
    return sub_chunks


async def _summarize_oversize_doc_async(
    *,
    doc: LoadedDocument,
    router: LLMRouter,
    sub_chunk_tokens: int,
    encoder,
    sem: asyncio.Semaphore,
) -> str | None:
    """Hierarchical summarization for a single oversize document.

    Splits the doc text into sub-chunks of `sub_chunk_tokens` tokens,
    fires gpt-4o-mini against each sub-chunk via the existing
    document_summarize prompt (in parallel, gated by the shared
    semaphore), then concatenates the per-sub-chunk summaries with
    blank-line separators.

    Returns the combined summary text, or None if EVERY sub-chunk
    failed (caller should keep the doc as empty / unchanged).
    """
    sub_texts = _split_text_into_sub_chunks(doc.text, sub_chunk_tokens, encoder)
    n = len(sub_texts)
    print(
        f"[summarize-docs] {doc.name}: splitting into {n} sub-chunk(s) "
        f"of <={sub_chunk_tokens:,} tokens for hierarchical summarization"
    )

    results: list[str | None] = [None] * n

    async def _one_sub(i: int, sub_text: str) -> None:
        async with sem:
            system, user = PROMPTS["document_summarize"](sub_text)
            try:
                result = await router.chat("document_summarize", system=system, user=user)
            except Exception as exc:
                print(
                    f"[summarize-docs] {doc.name}: sub-chunk {i+1}/{n} "
                    f"LLM failed: {exc} -- omitting from combined summary"
                )
                return
            piece = (result.text or "").strip()
            if not piece:
                print(
                    f"[summarize-docs] {doc.name}: sub-chunk {i+1}/{n} "
                    f"empty response -- omitting from combined summary"
                )
                return
            results[i] = piece

    await asyncio.gather(*[_one_sub(i, t) for i, t in enumerate(sub_texts)])

    parts = [r for r in results if r]
    if not parts:
        return None
    combined = "\n\n".join(parts)
    succeeded = len(parts)
    if succeeded < n:
        print(
            f"[summarize-docs] {doc.name}: {succeeded}/{n} sub-chunks "
            f"succeeded; using partial combined summary"
        )
    return combined


async def summarize_long_documents_async(
    documents: list[LoadedDocument],
    router: LLMRouter,
    threshold_tokens: int = 2000,
    encoding_name: str = "o200k_base",
    concurrency: int = 4,
    model_name: str = "gpt-4o-mini",
    use_cache: bool = True,
    max_doc_input_tokens: int = 4_000,
    oversize_doc_sub_chunk_tokens: int = 4_000,
) -> list[LoadedDocument]:
    """Optional pre-pipeline pass that rewrites long source documents
    into denser entity-preserving summaries before chunking.

    For each document:
      - Count tokens via tiktoken.
      - If token count <= threshold: passed through unchanged.
      - If threshold < token count <= max_doc_input_tokens: ONE LLM call
        to gpt-4o-mini with the document_summarize prompt.
      - If token count > max_doc_input_tokens: HIERARCHICAL
        summarization -- the doc is split into sub-chunks of
        `oversize_doc_sub_chunk_tokens` tokens each, every sub-chunk is
        summarized independently via gpt-4o-mini, and the per-sub-chunk
        summaries are concatenated (blank-line separated) into the
        final combined summary. The combined summary is stored as the
        doc's new text and cached under the original doc's hash key.

    `use_cache` (default True) reads/writes the summary at
    ~/.cache/your-end-to-end-graphrag-implementation/doc_summaries/. Cache
    key hashes (doc text + model + prompt version), so editing a doc or
    changing the model invalidates that entry automatically. The cache
    works the same for hierarchical summaries -- the COMBINED summary
    is stored under the original doc's hash.

    Returns a NEW list of LoadedDocument (the input list is not mutated).

    Failure modes are purely additive:
      - Single-call doc, LLM raises / returns empty -> original text kept.
      - Hierarchical doc, SOME sub-chunks fail -> partial combined summary used.
      - Hierarchical doc, ALL sub-chunks fail -> empty text (chunker emits zero chunks).

    The pipeline must NEVER fail because of this step.

    Triggered by `chunking.summarization_threshold_tokens` in
    config.yaml. Set the config value to 0 to disable.
    """
    import tiktoken  # local import: only when this pass actually runs

    if not documents or threshold_tokens <= 0:
        return list(documents)

    enc = tiktoken.get_encoding(encoding_name)
    cache_dir = _doc_summary_cache_dir() if use_cache else None

    # Identify which documents need summarization (over threshold) and
    # which need the hierarchical path (also over max_doc_input_tokens).
    out: list[LoadedDocument] = list(documents)
    plan: list[tuple[int, int, bool]] = []  # (idx, tokens, needs_hierarchical)
    for i, doc in enumerate(documents):
        tok = len(enc.encode(doc.text))
        if tok > threshold_tokens:
            needs_hierarchical = tok > max_doc_input_tokens
            plan.append((i, tok, needs_hierarchical))

    if not plan:
        print(
            f"[summarize-docs] all {len(documents)} doc(s) under threshold; "
            f"skipping summarization"
        )
        return out

    # First pass: cache lookups (fast, no LLM, no concurrency needed).
    cache_hits = 0
    needs_llm: list[tuple[int, int, bool]] = []

    if cache_dir is not None:
        for idx, original_tokens, needs_hier in plan:
            doc = documents[idx]
            key = _doc_summary_cache_key(doc.text, model_name)
            cached = _doc_summary_cache_load(_doc_summary_cache_path(cache_dir, key))
            if cached:
                out[idx] = LoadedDocument(path=doc.path, text=cached)
                cache_hits += 1
            else:
                needs_llm.append((idx, original_tokens, needs_hier))
    else:
        needs_llm = list(plan)

    oversize_needs_llm = sum(1 for _, _, h in needs_llm if h)
    # Show the ACTUAL configured model (from models.yaml document_summarize),
    # not a hardcoded label -- otherwise a gpt-4.1 run misreports as gpt-4o-mini.
    try:
        _summ_model = router.task_spec("document_summarize").get("model", model_name)
    except Exception:
        _summ_model = model_name
    print(
        f"[summarize-docs] {len(plan)}/{len(documents)} doc(s) over "
        f"threshold ({threshold_tokens} tokens): "
        f"{cache_hits} cache hit(s), {len(needs_llm)} cache miss(es) "
        f"({oversize_needs_llm} require segment-wise summarization) "
        f"via {_summ_model} at concurrency={concurrency}"
    )

    if not needs_llm:
        print("[summarize-docs] DONE: all over-threshold docs served from cache, $0.0000")
        return out

    sem = asyncio.Semaphore(rate_gate.at_once(concurrency))
    cost_before = router.total_cost_usd

    async def _one(idx: int, original_tokens: int, needs_hier: bool) -> None:
        doc = documents[idx]
        if needs_hier:
            # Hierarchical path: sub-chunk + summarize each + concatenate.
            # NOTE: gating happens inside _summarize_oversize_doc_async on
            # each sub-chunk, NOT at the outer level -- otherwise this
            # single doc would monopolize the semaphore.
            combined = await _summarize_oversize_doc_async(
                doc=doc,
                router=router,
                sub_chunk_tokens=oversize_doc_sub_chunk_tokens,
                encoder=enc,
                sem=sem,
            )
            if combined is None:
                print(
                    f"[summarize-docs] {doc.name}: all sub-chunks failed -- "
                    f"keeping doc as empty text"
                )
                out[idx] = LoadedDocument(path=doc.path, text="")
                return
            new_tokens = len(enc.encode(combined))
            print(
                f"[summarize-docs] {doc.name}: hierarchical "
                f"{original_tokens:,} -> {new_tokens:,} tokens "
                f"({100 * new_tokens / original_tokens:.1f}%)"
            )
            out[idx] = LoadedDocument(path=doc.path, text=combined)
            if cache_dir is not None:
                key = _doc_summary_cache_key(doc.text, model_name)
                _doc_summary_cache_save(_doc_summary_cache_path(cache_dir, key), combined)
            return

        # Standard single-call path.
        async with sem:
            system, user = PROMPTS["document_summarize"](doc.text)
            try:
                result = await router.chat("document_summarize", system=system, user=user)
            except Exception as exc:
                print(
                    f"[summarize-docs] doc {idx+1}/{len(documents)} "
                    f"({doc.name}): LLM failed: {exc} -- keeping original"
                )
                return
            text = (result.text or "").strip()
            if not text:
                print(
                    f"[summarize-docs] doc {idx+1}/{len(documents)} "
                    f"({doc.name}): empty response -- keeping original"
                )
                return
            new_tokens = len(enc.encode(text))
            print(
                f"[summarize-docs] doc {idx+1}/{len(documents)} "
                f"({doc.name}): {original_tokens} -> {new_tokens} tokens "
                f"({100 * new_tokens / original_tokens:.0f}%)"
            )
            out[idx] = LoadedDocument(path=doc.path, text=text)
            if cache_dir is not None:
                key = _doc_summary_cache_key(doc.text, model_name)
                _doc_summary_cache_save(_doc_summary_cache_path(cache_dir, key), text)

    await asyncio.gather(*[_one(i, tok, h) for i, tok, h in needs_llm])

    cost_delta = router.total_cost_usd - cost_before
    print(
        f"[summarize-docs] DONE: {cache_hits} cached, {len(needs_llm)} summarized, "
        f"{len(documents) - len(plan)} doc(s) unchanged, "
        f"cost ${cost_delta:.4f}"
    )
    return out


# ---------- Streaming load+summarize+chunk (memory-bounded) ----------


async def stream_summarize_and_chunk_async(
    *,
    documents_dir: Path,
    router: LLMRouter,
    chunk_size: int = 2000,
    chunk_overlap: int = 150,
    encoding_name: str = "o200k_base",
    threshold_tokens: int = 2000,
    max_doc_input_tokens: int = 4_000,
    oversize_doc_sub_chunk_tokens: int = 4_000,
    use_cache: bool = True,
    concurrency: int = 4,
    batch_size: int = 16,
    paths: list[Path] | None = None,
) -> list[TextChunk]:
    """Walk `documents_dir` in fixed-size batches, summarize each batch
    via `summarize_long_documents_async`, chunk the (possibly
    summarized) text, and return the accumulated chunks.

    Memory bound: at any moment, only `batch_size` raw doc texts are
    held in memory. Once a batch is chunked, its LoadedDocuments are
    released. The returned chunk list is the only persistent state --
    typically ~10 MB even for a 22M-token corpus because summarization
    compresses 95% of the volume away.

    Replaces the load-everything-at-once pattern that OOM'd the
    pipeline on the 348-doc / 22M-token corpus:

        docs = list(document_io.load_documents(...))   # ALL IN MEMORY
        docs = await summarize_long_documents_async(...)
        chunks = list(chunk_documents(docs, ...))

    Set `batch_size=0` to fall back to that legacy "load all at once"
    behaviour (useful for tests or environments with plenty of RAM).

    `paths`, when given, replaces the folder walk -- corpus selection passes
    its chosen subset so only those documents reach the paid LLM stages.
    """
    paths = list(paths) if paths is not None else list(ontology_io.iter_documents(documents_dir))
    if not paths:
        raise RuntimeError(f"No PDF/TXT documents found in {documents_dir}")

    if batch_size <= 0:
        # Legacy path: load everything, summarize, chunk in one shot.
        docs = [document_io.load_document(p) for p in paths]
        # Filter out empty docs (read failures, scanned PDFs).
        docs = [d for d in docs if d.text.strip()]
        if threshold_tokens > 0:
            docs = await summarize_long_documents_async(
                documents=docs,
                router=router,
                threshold_tokens=threshold_tokens,
                encoding_name=encoding_name,
                concurrency=concurrency,
                use_cache=use_cache,
                max_doc_input_tokens=max_doc_input_tokens,
                oversize_doc_sub_chunk_tokens=oversize_doc_sub_chunk_tokens,
            )
        chunks = list(chunk_documents(
            docs,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoding_name=encoding_name,
        ))
        return chunks

    print(
        f"[stream-loader] streaming {len(paths)} doc(s) in batches of "
        f"{batch_size} (peak in-memory docs <= batch_size)"
    )

    all_chunks: list[TextChunk] = []
    total_batches = (len(paths) + batch_size - 1) // batch_size

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        batch_paths = paths[start : start + batch_size]

        # Load this batch.
        batch_docs: list[LoadedDocument] = []
        for p in batch_paths:
            try:
                doc = document_io.load_document(p)
            except Exception as exc:
                print(f"[stream-loader] skipping {p.name}: {exc}")
                continue
            if doc.text.strip():
                batch_docs.append(doc)

        if not batch_docs:
            continue

        # Summarize this batch (cache reads + writes go through the
        # existing helper; oversize docs go through hierarchical path).
        if threshold_tokens > 0:
            batch_docs = await summarize_long_documents_async(
                documents=batch_docs,
                router=router,
                threshold_tokens=threshold_tokens,
                encoding_name=encoding_name,
                concurrency=concurrency,
                use_cache=use_cache,
                max_doc_input_tokens=max_doc_input_tokens,
                oversize_doc_sub_chunk_tokens=oversize_doc_sub_chunk_tokens,
            )

        # Chunk this batch and append to the master list. Generator is
        # consumed eagerly here so the LoadedDocument refs can be freed
        # right after the loop.
        for chunk in chunk_documents(
            batch_docs,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoding_name=encoding_name,
        ):
            all_chunks.append(chunk)

        # Drop refs to this batch's docs so the GC can release the text.
        del batch_docs
        print(
            f"[stream-loader] batch {batch_idx + 1}/{total_batches} done; "
            f"chunks so far: {len(all_chunks)}"
        )

    return all_chunks


async def stream_evaluated_summarize_and_chunk_async(
    *,
    documents_dir: Path,
    router: LLMRouter,
    threshold_tokens: int = 2000,
    eval_rounds: int = 3,
    questions_per_chunk: int = 12,
    max_chunk_tokens: int = 12_000,
    overlap_tokens: int = 500,
    summary_chunk_max_tokens: int = 1_200,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    encoding_name: str = "o200k_base",
    use_cache: bool = True,
    concurrency: int = 4,
    batch_size: int = 16,
    max_cost_usd: float | None = None,
    paths: list[Path] | None = None,
    split_max_tokens: int | None = None,
) -> list[TextChunk]:
    """Evaluated (near-lossless) counterpart of stream_summarize_and_chunk_async
    used when `summarization.method == 'evaluated'`. Walks `documents_dir` in
    fixed-size batches, runs `evaluated_summarize_documents_async` per batch, and
    flattens each doc's evaluated chunk summaries into TextChunks (one chunk per
    stored summary piece -- NO re-chunk). Writes to the shared `eval_summaries/`
    cache with the SAME key params register-documents uses, so a later
    register-documents run reuses these summaries for free.

    `batch_size <= 0` loads everything at once (tests / high-RAM).

    `paths`, when given, replaces the folder walk -- corpus selection passes
    its chosen subset so only those documents reach the paid LLM stages."""
    from backend.app.services.evaluated_summarizer import (
        evaluated_result_to_chunks,
        evaluated_summarize_documents_async,
    )

    paths = list(paths) if paths is not None else list(ontology_io.iter_documents(documents_dir))
    if not paths:
        raise RuntimeError(f"No PDF/TXT documents found in {documents_dir}")

    async def _summarize_batch(batch_docs: list[LoadedDocument]) -> list[TextChunk]:
        results = await evaluated_summarize_documents_async(
            batch_docs,
            router,
            threshold_tokens=threshold_tokens,
            eval_rounds=eval_rounds,
            questions_per_chunk=questions_per_chunk,
            max_chunk_tokens=max_chunk_tokens,
            overlap_tokens=overlap_tokens,
            summary_chunk_max_tokens=summary_chunk_max_tokens,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoding_name=encoding_name,
            concurrency=concurrency,
            use_cache=use_cache,
            max_cost_usd=max_cost_usd if max_cost_usd is not None else 1000.0,
            split_max_tokens=split_max_tokens,
        )
        out: list[TextChunk] = []
        for r in results:
            out.extend(evaluated_result_to_chunks(r))
        return out

    if batch_size <= 0:
        docs = [document_io.load_document(p) for p in paths]
        docs = [d for d in docs if d.text.strip()]
        return await _summarize_batch(docs)

    print(
        f"[stream-loader] evaluated summarization: streaming {len(paths)} doc(s) "
        f"in batches of {batch_size} (eval_rounds={eval_rounds})"
    )
    all_chunks: list[TextChunk] = []
    total_batches = (len(paths) + batch_size - 1) // batch_size
    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        batch_docs: list[LoadedDocument] = []
        for p in paths[start : start + batch_size]:
            try:
                doc = document_io.load_document(p)
            except Exception as exc:
                print(f"[stream-loader] skipping {p.name}: {exc}")
                continue
            if doc.text.strip():
                batch_docs.append(doc)
        if not batch_docs:
            continue
        all_chunks.extend(await _summarize_batch(batch_docs))
        del batch_docs
        print(
            f"[stream-loader] batch {batch_idx + 1}/{total_batches} done; "
            f"chunks so far: {len(all_chunks)}"
        )
    return all_chunks


# ---------- Stage 4: deterministic prune / extend ----------


def _apply_prune(
    loaded_ontology: dict[str, Any],
    detected_iris: list[str],
    protected_iri_prefixes: tuple[str, ...] = (),
) -> tuple[dict[str, Any], set[str]]:
    """Pure Python: build the keep-set as
        detected ∪ full IS-A hierarchy of detected ∪ relationship partners
        ∪ every class IRI whose IRI starts with a protected prefix
    then drop everything else.

    Keep-set construction in order:
      1. Start with the detected (LLM-matched) class IRIs.
      2. Expand to the FULL ancestor + descendant transitive closure via
         subClassOf (collect_full_class_hierarchy). Not N-hop -- the entire
         IS-A neighborhood is preserved so every kept class's place in the
         taxonomy is unambiguous.
      3. Add the other-endpoint classes of every object/data property whose
         domain or range touches the keep-set so far
         (expand_with_relationship_partners). This keeps relationships
         intact end-to-end instead of leaving them with `range=[]` when the
         range class was outside the original hierarchy.
      4. Union in every class IRI whose IRI starts with one of
         `protected_iri_prefixes`. This forces whole-ontology preservation
         for user-curated ontologies (e.g. VIAO) that the user wants to
         maintain regardless of document-driven detection. Property
         survival for protected classes is automatic: any property
         whose domain or range touches a protected class clears the
         `new_domain or new_range` filter in prune_*_properties_dict.

    The `max_hops` argument that used to drive an undirected N-hop BFS here
    has been removed -- it still drives Stage 2's slice-of-the-ontology
    sent to the LLM, but Stage 4 prune now uses the unbounded IS-A closure
    described above.
    """
    classes = loaded_ontology.get("classes_dict", {})
    if not detected_iris and not protected_iri_prefixes:
        return loaded_ontology, set()
    obj_props = loaded_ontology.get("object_properties_dict", {})
    data_props = loaded_ontology.get("data_properties_dict", {})

    keep_iris = collect_full_class_hierarchy(classes, list(detected_iris))
    keep_iris = expand_with_relationship_partners(keep_iris, obj_props, data_props)

    if protected_iri_prefixes:
        protected_class_iris = {
            iri for iri in classes
            if any(iri.startswith(p) for p in protected_iri_prefixes)
        }
        keep_iris = set(keep_iris) | protected_class_iris

    pruned: dict[str, Any] = {
        "classes_dict": prune_classes_dict(classes, keep_iris),
        "object_properties_dict": prune_object_properties_dict(obj_props, keep_iris),
        "data_properties_dict": prune_data_properties_dict(data_props, keep_iris),
        "instances_dict": prune_instances_dict(loaded_ontology.get("instances_dict", {}), keep_iris),
    }
    return pruned, keep_iris


def _apply_expand(
    loaded_ontology: dict[str, Any],
    match_results: dict[str, Any],
    base_iri: str,
    default_parent_iri: str | None,
) -> tuple[dict[str, Any], list[str], list[str], list[dict], list[str]]:
    """Add proposed classes from MATCH NOT FOUND, then named individuals
    from MATCH NOT FOUND INSTANCES, then object-property relations from
    MATCH NOT FOUND RELATIONS.

    Order matters: classes go in first so TYPE_LABEL on instances and
    DOMAIN/RANGE on relations can resolve against classes proposed in
    the same LLM run. Instances go in before relations so relation
    endpoints can resolve to a just-minted instance.

    Returns:
      (extended_ontology, created_class_iris, created_property_iris,
       skipped_relations, created_instance_iris)
    """
    # ONE copy up front, then every step works on it in place. Each step
    # used to deep-copy the whole (growing) ontology, so two full copies
    # were alive at the peak: ~2.5 GB extrapolated at 100k classes + 300k
    # instances (30k/90k measured 812 MB, 2026-10-19). The caller's
    # ontology is still left untouched.
    from copy import deepcopy

    extended, created_classes = add_new_classes_from_match_not_found(
        loaded_ontology=deepcopy(loaded_ontology),
        match_results=match_results,
        new_class_base_iri=base_iri,
        default_parent_iri=default_parent_iri,
        inplace=True,
    )

    # Mint instances next so relations can resolve endpoints that are
    # named individuals (e.g. "iran_war_2025") rather than classes.
    extended, created_instances = add_new_instances_from_match_results(
        loaded_ontology=extended,
        match_results=match_results,
        new_instance_base_iri=base_iri,
        default_type_iri=default_parent_iri,
        inplace=True,
    )

    extended, created_props, skipped, auto_minted = add_new_relations_from_match_results(
        loaded_ontology=extended,
        match_results=match_results,
        new_property_base_iri=base_iri,
        default_parent_iri=default_parent_iri,
        new_class_base_iri=base_iri,
        inplace=True,
    )
    # Auto-minted classes from unresolved relation endpoints count as
    # created_classes from the caller's perspective.
    created_classes = list(created_classes) + list(auto_minted)

    # Layer E: deterministic stem-based relation enrichment. Catches
    # `helium has_market helium_market`-style relations that the LLM didn't
    # propose across chunks. Modifies obj_props_dict in place.
    _, stem_props = infer_stem_relations(
        classes_dict=extended.get("classes_dict", {}),
        obj_props_dict=extended.setdefault("object_properties_dict", {}),
        new_property_base_iri=base_iri,
    )
    created_props = list(created_props) + list(stem_props)

    # Layer F: geographic-entity inference. Re-homes classes that the LLM
    # left at owl:Thing in the default namespace but are clearly geographic
    # entities (named landforms detected by keyword OR class is reached via
    # a located_in/part_of-style predicate to an existing geography class).
    # Mutates all four dicts in place.
    geo_audit = infer_geographic_placement(
        classes_dict=extended.get("classes_dict", {}),
        obj_props_dict=extended.setdefault("object_properties_dict", {}),
        data_props_dict=extended.setdefault("data_properties_dict", {}),
        instances_dict=extended.setdefault("instances_dict", {}),
    )
    if geo_audit:
        print(f"[stage4] geographic-inference re-homed {len(geo_audit)} class(es)")
    return extended, created_classes, list(created_props), skipped, list(created_instances)


# ---------- LLM stage orchestration shared by prune / expand / both ----------


async def _run_llm_stages(
    *,
    loaded_ontology: dict[str, Any],
    documents_dir: Path,
    router: LLMRouter,
    max_hops: int,
    max_cost_usd: float | None,
    dry_run: bool,
    app_cfg: dict[str, Any],
    audit_path: Path,
    suggested_new_classes: list[dict[str, Any]] | None = None,
    extra_stage2_results: list[dict[str, Any]] | None = None,
    single_pass_summaries: bool = False,
    # Corpus selection: the chosen subset. None => every document in the
    # folder, i.e. today's behaviour.
    selected_paths: list[Path] | None = None,
    # CLI overrides (prune-expand/build --summarization-concurrency /
    # --expansion-concurrency). None => fall back to config.
    summarization_concurrency: int | None = None,
    expansion_concurrency: int | None = None,
    classification_concurrency: int | None = None,
    proposal_concurrency: int | None = None,
    dedup_concurrency: int | None = None,
    timer: StageTimer | None = None,
) -> dict[str, Any]:
    """Stages 1-3. Returns the merged + deduplicated match-results dict.

    If the projected cost exceeds max_cost_usd, raises RuntimeError before
    any expensive calls.
    """
    timer = timer if timer is not None else StageTimer()
    branches = _top_level_branches(loaded_ontology)
    print(f"[llm] top-level branches surfaced: {len(branches)}")

    chunking_cfg = app_cfg.get("chunking", {}) or {}
    chunk_size = int(chunking_cfg.get("chunk_size", 800))
    chunk_overlap = int(chunking_cfg.get("chunk_overlap", 120))
    encoding = chunking_cfg.get("encoding", "o200k_base")

    # Memory-bounded load-summarize-chunk: paths are walked in batches
    # of `streaming_batch_size`, so peak memory stays low even for
    # large corpora (the previous "list(load_documents(...))" pattern
    # OOM'd at 22M-token / 348-doc scale on a 2.7 GiB box).
    expansion_cfg_for_concur = app_cfg.get("expansion", {}) or {}
    threshold_tokens = int(chunking_cfg.get("summarization_threshold_tokens", 0))
    use_cache = bool(chunking_cfg.get("use_summary_cache", True))
    max_doc_input_tokens = int(chunking_cfg.get("max_doc_input_tokens", 4_000))
    oversize_sub_chunk = int(chunking_cfg.get("oversize_doc_sub_chunk_tokens", 4_000))
    streaming_batch_size = int(chunking_cfg.get("streaming_batch_size", 16))
    _concurrency = int(
        expansion_concurrency
        if expansion_concurrency is not None
        else expansion_cfg_for_concur.get("max_concurrent_llm_calls", 4)
    )
    # Summarization gets its OWN concurrency, independent of Stage 1/2.
    #
    # They run on different models with very different rate limits, so one
    # number cannot suit both: class_proposal is gpt-4.1 at max_tokens=32768
    # (a ~2M TPM tier), while the summarizer is gpt-4.1-mini (~10M TPM) making
    # far smaller calls. Tying them together forced the summarizer down to
    # Stage 2's safe value, and a 139-window corpus then took ~4 hours at under
    # 1% of the account's throughput allowance.
    #
    # Defaults to max_concurrent_llm_calls when unset, so existing configs
    # behave exactly as before.
    _summ_concurrency = int(
        summarization_concurrency
        if summarization_concurrency is not None
        else (app_cfg.get("concurrency", {}) or {}).get(
            "summarization",
            (app_cfg.get("summarization", {}) or {}).get("concurrency", _concurrency),
        )
    )
    print(f"[llm] concurrency: summarization={_summ_concurrency}")

    # Method: evaluated (near-lossless, new default) vs single_pass (legacy).
    # `single_pass_summaries=True` (CLI --single-pass-summaries) forces legacy.
    sum_cfg = app_cfg.get("summarization", {}) or {}
    method = "single_pass" if single_pass_summaries else sum_cfg.get("method", "evaluated")

    # Class-proposal chunk size (expansion.proposal_chunk_tokens), separate
    # from the summary pieces register-documents stores for retrieval
    # (summarization.summary_chunk_max_tokens) and from chunking.chunk_size.
    # Each Stage-2 call carries a large fixed load (instructions + ontology
    # slice) and its reply size barely depends on the chunk, so fewer, larger
    # chunks cost proportionally less. Unset = the old sizes.
    _proposal_tokens = (app_cfg.get("expansion", {}) or {}).get("proposal_chunk_tokens")
    _proposal_tokens = int(_proposal_tokens) if _proposal_tokens else None
    if _proposal_tokens:
        chunk_size = _proposal_tokens
        print(f"[llm] class-proposal chunks up to {_proposal_tokens} tokens "
              "(expansion.proposal_chunk_tokens)")

    if method == "evaluated":
        with timer.stage("summarize"):
            chunks = await stream_evaluated_summarize_and_chunk_async(
                documents_dir=documents_dir,
                router=router,
                threshold_tokens=threshold_tokens,
                eval_rounds=int(sum_cfg.get("eval_rounds", 3)),
                questions_per_chunk=int(sum_cfg.get("questions_per_chunk", 12)),
                max_chunk_tokens=int(sum_cfg.get("max_chunk_tokens", 12_000)),
                overlap_tokens=int(sum_cfg.get("overlap_tokens", 500)),
                summary_chunk_max_tokens=int(sum_cfg.get("summary_chunk_max_tokens", 1_200)),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                encoding_name=encoding,
                use_cache=use_cache,
                concurrency=_summ_concurrency,
                batch_size=streaming_batch_size,
                max_cost_usd=max_cost_usd,
                paths=selected_paths,
                split_max_tokens=_proposal_tokens,
            )
    else:
        with timer.stage("summarize"):
            chunks = await stream_summarize_and_chunk_async(
                documents_dir=documents_dir,
                router=router,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                encoding_name=encoding,
                threshold_tokens=threshold_tokens,
                max_doc_input_tokens=max_doc_input_tokens,
                oversize_doc_sub_chunk_tokens=oversize_sub_chunk,
                use_cache=use_cache,
                concurrency=_summ_concurrency,
                batch_size=streaming_batch_size,
                paths=selected_paths,
            )
    print(f"[llm] produced {len(chunks)} chunk(s)")
    if not chunks:
        raise RuntimeError("No chunks produced from documents (empty after chunking)")

    if dry_run:
        # Summarization above already ran (and may have cost a little); we stop
        # here, before the class-proposal / expansion LLM stages.
        print("[llm] --dry-run: summarization done; stopping before the expansion "
              "LLM stages (no writes). Note: dry-run cost is LOW but not zero.")
        return {"MATCHES FOUND": [], "MATCH NOT FOUND": [], "MATCH NOT FOUND RELATIONS": []}

    expansion_cfg = app_cfg.get("expansion", {}) or {}
    stage1_conc, stage2_conc = resolve_expansion_concurrency(
        app_cfg,
        classification=classification_concurrency,
        proposal=proposal_concurrency,
        expansion=expansion_concurrency,
    )
    concurrency = stage2_conc  # other stage-4 passes inherit the careful value
    sem = asyncio.Semaphore(rate_gate.at_once(stage1_conc))          # Stage 1
    sem2 = asyncio.Semaphore(rate_gate.at_once(stage2_conc))         # Stage 2
    print(f"[llm] concurrency: stage1(classify)={stage1_conc} "
          f"stage2(propose)={stage2_conc}")

    # Entity-shaped-class filter inputs: dynamic place set sourced from the
    # loaded ontology + optional user extensions from config.yaml.
    entity_filter_cfg = expansion_cfg.get("entity_class_filter", {}) or {}
    known_places = _build_known_places_from_ontology(
        loaded_ontology,
        extra_labels=entity_filter_cfg.get("extra_known_place_labels") or [],
    )
    extra_suffix_re = _compile_extra_suffix_regex(
        entity_filter_cfg.get("extra_corporate_suffixes") or []
    )
    extra_tail_re = _compile_extra_word_regex(
        entity_filter_cfg.get("extra_doc_tail_words") or []
    )
    filter_allowlist = _compile_label_allowlist(
        entity_filter_cfg.get("class_filter_allowlist") or []
    )
    extra_individual_descr_re = _compile_extra_pattern_regex(
        entity_filter_cfg.get("extra_instance_description_patterns") or []
    )
    print(
        f"[stage2-filter] known_places={len(known_places)} (from ontology + config), "
        f"extra_suffixes={'on' if extra_suffix_re else 'off'}, "
        f"extra_tail_words={'on' if extra_tail_re else 'off'}, "
        f"allowlist={len(filter_allowlist)}"
    )

    def _apply_entity_shaped_filter(
        res: dict[str, Any] | None, idx: int, source_name: str
    ) -> dict[str, Any] | None:
        """Run the strong-tier filter + write its audit record.

        Shared by the Stage-2 LLM path and the table-mining path so the two
        cannot drift -- table-mining proposals used to bypass the filter
        entirely, which is how a 10-K table listing one generating unit per
        row became one CLASS per row."""
        if not res:
            return res
        res, demotions = _filter_entity_shaped_classes(
            res,
            known_places=known_places,
            extra_corporate_suffix_re=extra_suffix_re,
            extra_tail_word_re=extra_tail_re,
            allowlist=filter_allowlist,
            extra_individual_description_re=extra_individual_descr_re,
        )
        if demotions:
            _append_audit(
                audit_path,
                idx,
                "entity_shaped_class_demotions",
                source_name,
                {"demotions": demotions},
            )
        return res

    async def _classify_one(chunk: TextChunk) -> list[str]:
        async with sem:
            return await _classify_chunk(router, branches, chunk)

    _s1_spec = router.task_spec("chunk_classification")
    print(
        f"[stage1] classifying {len(chunks)} chunk(s) "
        f"({_s1_spec.get('provider', '?')}:{_s1_spec.get('model', '?')}, "
        f"concurrency={stage1_conc})"
    )
    with timer.stage("stage1-classify"):
        stage1_results = await asyncio.gather(*[_classify_one(c) for c in chunks])

    # Stage-2 progress heartbeat: class_proposal fires one LLM call per chunk
    # with no per-chunk output, so under rate limiting the run can look frozen
    # for a long time. Count completions and log every `stage2_log_every`.
    stage2_done = 0
    stage2_total = 0
    stage2_log_every = 1
    stage2_over_budget = False

    # Pairwise mode streams each reply's classes into the staging store as it
    # arrives and keeps nothing per reply in memory (llm_audit.jsonl is the
    # record); None -> the in-memory merge below (every other preset, or no
    # build database).
    sink = await _Stage2Sink.open(router, loaded_ontology, audit_path)

    async def _propose_one(idx: int, chunk: TextChunk, iris: list[str]) -> dict[str, Any] | bool | None:
        nonlocal stage2_done, stage2_over_budget
        async with sem2:
            # Cost short-circuit: once the cap is crossed, stop paying for
            # further Stage-2 calls (queued chunks return None). Bounds the
            # overshoot to ~concurrency in-flight calls instead of all of them.
            if stage2_over_budget:
                return None
            res = await _propose_for_chunk(
                router,
                loaded_ontology,
                iris,
                chunk,
                max_hops,
                suggested_new_classes=suggested_new_classes,
            )
            if res:
                res = _apply_entity_shaped_filter(res, idx, chunk.source_name)
                _append_audit(audit_path, idx, "class_proposal", chunk.source_name, res)
                if sink is not None and res:
                    await sink.add(idx, res)
                    res = True
            stage2_done += 1
            if stage2_done == stage2_total or stage2_done % stage2_log_every == 0:
                print(f"[stage2]   {stage2_done}/{stage2_total} chunks proposed")
            if max_cost_usd is not None and router.total_cost_usd > max_cost_usd:
                stage2_over_budget = True
            return res

    # Skip Stage 2 for chunks where Stage 1 returned no relevant branches --
    # the LLM would have no ontology context to anchor against, so the call
    # produces mostly junk MATCH NOT FOUND proposals (paid at gpt-4.1 rates).
    skipped_empty = sum(1 for iris in stage1_results if not iris)
    if skipped_empty:
        print(
            f"[stage2] skipping {skipped_empty}/{len(chunks)} chunks "
            f"where Stage 1 returned no relevant IRIs"
        )

    _s2_spec = router.task_spec("class_proposal")
    stage2_total = len(chunks) - skipped_empty
    stage2_log_every = max(1, stage2_total // 50)
    # Cost gate BEFORE the expensive Stage-2 fan-out: if summarization +
    # Stage 1 already blew the budget, abort here instead of paying for
    # hundreds of Stage-2 calls first (the old check ran only AFTER Stage 2,
    # so a blown budget still paid for every Stage-2 call before aborting).
    if max_cost_usd is not None and router.total_cost_usd > max_cost_usd:
        raise RuntimeError(
            f"Cost cap reached before Stage 2: ${router.total_cost_usd:.4f} > "
            f"${max_cost_usd:.4f} (summarization + Stage 1). Stage 2 "
            f"({stage2_total} calls) was NOT started, so no further spend. "
            "Re-run with a higher --max-cost-usd to lift the cap."
        )
    print(
        f"[stage2] proposing matches+new for {stage2_total} chunk(s) "
        f"({_s2_spec['provider']}:{_s2_spec['model']})"
    )
    with timer.stage("stage2-propose"):
        stage2_results: list[dict[str, Any] | bool | None] = await asyncio.gather(
            *[
                _propose_one(i, c, iris)
                for i, (c, iris) in enumerate(zip(chunks, stage1_results, strict=False))
                if iris  # only fire Stage 2 if Stage 1 found relevant branches
            ]
        )
    valid = [r for r in stage2_results if r]
    print(
        f"[stage2] {len(valid)}/{len(chunks) - skipped_empty} chunks produced "
        f"a usable JSON response (Stage 1 surfaced no branches for "
        f"{skipped_empty} other chunks; those were skipped)"
    )

    # Phase 2a follow-up: optional extra Stage-2-shaped JSON dicts from the
    # table-concept-grouping pass.  These are merged into the chunk results
    # via the same recursive merge so Stage 3 dedup collapses table-derived
    # proposals against prose-derived ones uniformly.
    if extra_stage2_results:
        # These go through the SAME entity-shaped filter as the LLM path.
        # They used to bypass it, and table mining proposes one class per
        # non-structural row label -- so a filing's table of generating units
        # or of issued standards minted one class per row, unfiltered.
        _filtered_extra = [
            f for f in (
                _apply_entity_shaped_filter(r, -1, "table-mining")
                for r in extra_stage2_results if r
            ) if f
        ]
        if sink is not None:
            for f in _filtered_extra:
                _append_audit(audit_path, -1, STAGE2_EXTRA_TASK, "table-mining", f)
                await sink.add(-1, f)
        else:
            valid.extend(_filtered_extra)
        print(
            f"[stage2] merged {len(_filtered_extra)} extra Stage-2 "
            "result(s) from table mining (entity-shaped filter applied)"
        )

    if max_cost_usd is not None and router.total_cost_usd > max_cost_usd:
        raise RuntimeError(
            f"Projected cost exceeded cap: ${router.total_cost_usd:.4f} > ${max_cost_usd:.4f}. "
            "Re-run with --max-cost-usd N to lift the cap."
        )

    deduped = None
    pairwise = _pairwise_enabled(router)
    if sink is not None:
        print(f"[stage3] streamed {sink.replies} Stage-2 repl(ies) into the staging store: "
              f"{sink.class_rows} class proposal(s)")
        with timer.stage("stage3-pairwise"):
            deduped = await _pairwise_stage3(router, None, loaded_ontology, audit_path, store=sink.store)
    else:
        merged = merge_llm_jsons_recursive(valid) if valid else {"MATCHES FOUND": [], "MATCH NOT FOUND": [], "MATCH NOT FOUND RELATIONS": []}
        print(
            f"[stage3] merging+dedup: {len(merged.get('MATCHES FOUND', []))} matches, "
            f"{len(merged.get('MATCH NOT FOUND', []))} new class proposals, "
            f"{len(merged.get('MATCH NOT FOUND RELATIONS', []))} new relation proposals"
        )
        # Adverse-event hierarchy (opt-in per preset): before dedup so it sees the
        # canonical names and folds same-named classes, and again after it.
        _apply_adverse_event_taxonomy(merged, router, loaded_ontology, "before dedup")
        if pairwise:
            with timer.stage("stage3-pairwise"):
                deduped = await _pairwise_stage3(router, merged, loaded_ontology, audit_path)
    if deduped is None:                      # echo dedup: every other preset, or the fallback
        with timer.stage("stage3-dedup"):
            renames: dict[str, str] = {}
            deduped = await _dedup(router, merged, dedup_concurrency, renames)
            if renames:  # a prebuilt build counts a class's companies over these (prebuilt/support.py)
                from backend.app.core.files import atomic_write_json
                from backend.app.services.ontology_build_store import fold_key

                atomic_write_json(audit_path.parent / "proposal_renames.json",
                                  {fold_key(a): b for a, b in sorted(renames.items()) if fold_key(a) != fold_key(b)})
    _apply_adverse_event_taxonomy(deduped, router, loaded_ontology, "after dedup")
    # Canonical-label coercion: replace free-text "Person" / "Organization"
    # / "Role" / "Post" PARENT_LABELs and TYPE_LABELs with the actual FOAF/
    # ORG class IRIs from the merge, and route predicate LABELs like
    # "holds" / "memberOf" / "hasPost" to org#holds etc. Prevents the
    # orphan-class duplication (merged#person, merged#organization, ...)
    # and predicate explosion (merged#holds vs org#holds).
    deduped = _coerce_canonical_labels(deduped, loaded_ontology)
    _append_audit(audit_path, -1, "match_dedup", None, deduped)
    # Stage 3b (opt-in per preset): merge synonym classes dedup left behind.
    # Pairwise dedup already judged every near pair, so it is skipped there.
    if not pairwise:
        from backend.app.services.class_synonym_merge import semantic_class_merge

        deduped, merges = await semantic_class_merge(router, deduped)
        if merges:
            _append_audit(audit_path, -1, "class_synonym_merge", None, {"merges": merges})
    # Stage 3c (opt-in per preset): a generic parent for qualified concepts
    # (SemiconductorRevenue, RelatedPartyRevenue -> Revenue). After the merge,
    # so synonyms are already one class when heads are counted.
    from backend.app.services.concept_heads import generalize_concept_heads

    deduped, heads = await generalize_concept_heads(router, deduped)
    if heads:
        _append_audit(audit_path, -1, "concept_head_merge", None, {"heads": heads})
    return deduped


STAGE2_EXTRA_TASK = "class_proposal_extra"     # table-mining Stage-2 results (audit record, streaming mode)
_STAGE2_TASKS = ("class_proposal", STAGE2_EXTRA_TASK)


def _pairwise_enabled(router: Any) -> bool:
    try:
        return str((router.task_spec("match_dedup") or {}).get("method", "echo")).lower() == "pairwise"
    except (AttributeError, KeyError):
        return False


class _Stage2Sink:
    """Pairwise mode: each Stage-2 reply's classes go to the staging store as
    the reply arrives, and the reply is not kept. In-memory, the replies plus
    their merge held ~26 MB per 415k corpus tokens (web-search, v5 prompts):
    ~0.75 GB at 10M tokens, >3 GB at 50M on a 2.7 GB machine. Relations,
    instances and matches are read back from llm_audit.jsonl at rebuild."""

    def __init__(self, store: Any, router: Any, loaded_ontology: dict[str, Any]) -> None:
        self.store = store
        self.replies = 0
        self.class_rows = 0
        self._ae = _ae_existing_labels(loaded_ontology) if _ae_enabled(router) else None
        # One write at a time. Replies to the same corpus share labels, so
        # concurrent upserts queued on each other's row locks: at 96 replies
        # in flight they held the whole connection pool (10 + 2) past its 60 s
        # timeout and Stage 2 crashed (2026-10-19). A write is ~0.1 s against
        # minutes per reply, so serialising costs nothing.
        self._lock = asyncio.Lock()

    @classmethod
    async def open(cls, router: Any, loaded_ontology: dict[str, Any], audit_path: Path) -> _Stage2Sink | None:
        if not _pairwise_enabled(router):
            return None
        from backend.app.services.ontology_build_store import BuildStore

        store = BuildStore(audit_path.parent.name)
        try:
            await store.clear()
        except Exception as exc:
            print(f"[stage2] pairwise dedup needs the build database (DATABASE_URL, migration 0011): "
                  f"{type(exc).__name__}: {exc} -- keeping replies in memory for the echo dedup")
            return None
        return cls(store, router, loaded_ontology)

    async def add(self, chunk_idx: int, payload: dict[str, Any]) -> None:
        """Upsert one reply's classes. The adverse-event renaming runs per
        reply here and again per reply at rebuild (_iter_stage2_payloads), so
        classes and the references to them agree."""
        if self._ae is not None:
            from backend.app.services import adverse_event_taxonomy as ae

            ae.normalize(payload, self._ae)
        rows = [{"label": x.get("LABEL"), "parent": x.get("PARENT_LABEL"), "description": x.get("DESCRIPTION")}
                for x in payload.get("MATCH NOT FOUND") or [] if isinstance(x, dict) and x.get("LABEL")]
        async with self._lock:
            self.class_rows += await self.store.upsert("class", rows, chunk_ref=chunk_idx if chunk_idx >= 0 else None)
        self.replies += 1


def _iter_stage2_payloads(audit_path: Path, ae_labels: set[str] | None):
    """The run's Stage-2 replies from llm_audit.jsonl, one at a time, as the
    sink saw them (adverse-event renaming re-applied: it is deterministic)."""
    from backend.app.services import adverse_event_taxonomy as ae

    with audit_path.open(encoding="utf-8") as fh:
        for line in fh:
            if '"class_proposal' not in line[:200]:
                continue
            rec = json.loads(line)
            if rec.get("task") not in _STAGE2_TASKS or not isinstance(rec.get("payload"), dict):
                continue
            payload = rec["payload"]
            if ae_labels is not None:
                ae.normalize(payload, ae_labels)
            yield payload


async def _pairwise_stage3(router: Any, merged: dict[str, Any] | None, loaded_ontology: dict[str, Any],
                           audit_path: Path, store: Any = None) -> dict[str, Any] | None:
    """Stage 3 for `match_dedup.method: pairwise` (deepinfra preset): staging
    store -> validity judge -> nearest-neighbour candidates + pair judge ->
    audit. Returns the deduplicated proposal set, or None to fall back to the
    echo dedup (no build database). See plan scalable-class-dedup-junk-
    measurement and services/pairwise_dedup.py.

    `store` given: Stage 2 already streamed the classes into it (_Stage2Sink)
    and `merged` is None -- relations, instances and matches are then read
    back from the audit file. Errors propagate: there is nothing in memory
    to fall back to."""
    from backend.app.services.class_junk_filter import run_validity_judge
    from backend.app.services.dedup_audit import audit, export_csv
    from backend.app.services.embeddings import Embedder
    from backend.app.services.ontology_build_store import BuildStore, choose_parent, fold_key
    from backend.app.services.pairwise_dedup import DedupConfig, router_judge, run_pairwise_dedup

    spec = router.task_spec("match_dedup") or {}
    try:
        cp_spec = router.task_spec("class_proposal") or {}
    except (AttributeError, KeyError):
        cp_spec = {}
    phases: dict[str, float] = {}
    t_phase = time.monotonic()

    def mark(name: str) -> None:
        nonlocal t_phase
        now = time.monotonic()
        phases[name] = round(now - t_phase, 2)
        t_phase = now

    existing = loaded_ontology.get("classes_dict") or {}
    existing_iris = set(existing)
    streamed = store is not None
    if not streamed:
        store = BuildStore(audit_path.parent.name)
        try:
            await store.clear()
        except Exception as exc:
            print(f"[stage3] pairwise dedup needs the build database (DATABASE_URL, migration 0011): "
                  f"{type(exc).__name__}: {exc} -- falling back to the echo dedup")
            return None
        mark("clear")
        classes = [x for x in (merged or {}).get("MATCH NOT FOUND") or [] if isinstance(x, dict) and x.get("LABEL")]

        # The cross-chunk merge turns values that differ between chunks into lists
        # (PARENT_LABEL ['…#EconomicConcept', '…#Metric']). One parent per class:
        # an existing-class IRI if any, else the most common value, first-seen wins ties.
        def one_parent(v: Any) -> Any:
            if not isinstance(v, list):
                return v
            vals = [str(p) for p in v if p and str(p).upper() != "NONE"]
            if not vals:
                return None
            ranked = sorted(dict.fromkeys(vals), key=lambda p: (p not in existing, -vals.count(p), vals.index(p)))
            return ranked[0]

        def one_text(v: Any) -> Any:
            return next((str(t) for t in v if t), None) if isinstance(v, list) else v

        for i in range(0, len(classes), 1000):
            await store.upsert("class", [{"label": one_text(x["LABEL"]), "parent": one_parent(x.get("PARENT_LABEL")),
                                          "description": one_text(x.get("DESCRIPTION"))}
                                         for x in classes[i:i + 1000]])
    n_proposals = (await store.counts()).get("class:kept:occurrences", 0)
    ex_rows = [{"label": _first_label(rec) or iri, "iri": iri,
                "description": rec.get("compact_description") or " ".join(
                    str(c) for c in (rec.get("comments") or []) + (rec.get("descriptions") or []))[:300]}
               for iri, rec in existing.items() if iri not in _GENERIC_TOP_TYPES]
    for i in range(0, len(ex_rows), 1000):
        await store.upsert("existing_class", ex_rows[i:i + 1000])
    mark("upsert")
    embedder = Embedder()  # requests at once: the embedding model's rate gate (the run's plan)
    store.index_build_mem_mb = int(spec.get("index_build_mem_mb", 256))
    store.index_build_workers = int(spec.get("index_build_workers", 0))
    await store.embed_missing(embedder)
    mark("embed")
    for kind in ("class", "existing_class"):
        await store.ensure_index(kind)
    mark("build_index")
    print(f"[stage3] pairwise: {n_proposals} class proposal(s) -> {await store.count('class', 'kept')} "
          f"distinct; {len(ex_rows)} existing class(es) indexed; embedding ${embedder.total_cost_usd:.4f}")
    # concurrency.class_judges (config.yaml, written by deepinfra_sizing from
    # the GPU and this machine's memory) wins over the preset's default.
    try:
        from backend.app.core.config import get_settings

        sized = (get_settings().app_config.get("concurrency") or {}).get("class_judges")
    except Exception:
        sized = None
    judge_conc = int(sized or spec.get("judge_concurrency", 8))
    if cp_spec.get("junk_filter"):
        await run_validity_judge(store, router, batch=int(spec.get("validity_batch", 100)),
                                 concurrency=judge_conc)
    mark("validity_judge")
    t_hi = spec.get("t_hi")                  # null/absent = no auto-merge band
    cfg = DedupConfig(t_hi=float(t_hi) if t_hi is not None else None, t_lo=float(spec.get("t_lo", 0.85)),
                      k=int(spec.get("k", 10)), judge_batch=int(spec.get("judge_batch", 60)),
                      judge_concurrency=judge_conc,
                      max_group=int(spec.get("max_group", 25)))
    judge = router_judge(router)
    stats = await run_pairwise_dedup(store, judge, cfg)
    mark("pairwise_dedup")

    # ---- rebuild the proposal set from the store ----
    # fold_key(label) -> what a reference to it becomes: a surviving label, an
    # existing class IRI, or (junk / demoted) the entry's own parent.
    def parent_of(r: dict[str, Any]) -> str:
        return choose_parent(r, existing_iris) or "NONE"

    rename: dict[str, str] = {}
    new_matches: list[dict[str, Any]] = []
    demoted: list[dict[str, Any]] = []
    async for rows in store.iter_rows("class", "merged", 500):
        canon = await store.rows([r["merged_into"] for r in rows if r.get("merged_into")])
        for r in rows:
            c = canon.get(r.get("merged_into"))
            if not c:
                continue
            if c["kind"] == "existing_class" and c.get("iri"):
                rename[fold_key(r["label"])] = c["iri"]
                new_matches.append({"IRI": c["iri"], "TEXT_SNIPPET": r["label"]})
            else:
                rename[fold_key(r["label"])] = c["label"]
    for status in ("junk", "instance"):
        async for rows in store.iter_rows("class", status, 500):
            for r in rows:
                rename[fold_key(r["label"])] = parent_of(r)
                if status == "instance":
                    demoted.append({"LABEL": r["label"], "TYPE_LABEL": parent_of(r),
                                    "DESCRIPTION": r.get("description") or ""})

    def fix(ref: Any) -> Any:
        if not isinstance(ref, str):
            return ref
        seen = set()
        while fold_key(ref) in rename and ref not in seen:   # follow chains (a -> junk -> its parent)
            seen.add(ref)
            ref = rename[fold_key(ref)]
        return ref

    # A kept class answers to every spelling that folded into it: a relation
    # to "Refineries" must point at the stored "Refinery" (was left dangling).
    kept = [r async for rows in store.iter_rows("class", "kept", 500) for r in rows]
    for r in kept:
        rename.setdefault(fold_key(r["label"]), r["label"])
    out_classes = [{"LABEL": r["label"], "DESCRIPTION": r.get("description") or "",
                    "PARENT_LABEL": fix(parent_of(r))} for r in kept]
    del kept
    from backend.app.core.files import atomic_write_json

    # Which proposed spelling ended where: a prebuilt-ontology build counts the
    # companies behind a class over every proposal merged into it (prebuilt/support.py).
    atomic_write_json(audit_path.parent / "proposal_renames.json",
                       {k: fix(v) for k, v in sorted(rename.items())})

    # Relations, instances and matches, folded as they stream in: memory is
    # the deduplicated output, not the input.
    rels: list[dict[str, Any]] = []
    insts: list[dict[str, Any]] = []
    matches: list[dict[str, Any]] = []
    seen_rel: set[Any] = set()
    seen_inst: set[Any] = set()
    seen_iri: set[Any] = set()

    def take(payload: dict[str, Any]) -> None:
        for x in payload.get("MATCH NOT FOUND RELATIONS") or []:
            if isinstance(x, dict):
                y = {**x, "DOMAIN": fix(x.get("DOMAIN")), "RANGE": fix(x.get("RANGE"))}
                k = (fold_key(y.get("LABEL")), str(y.get("DOMAIN")), str(y.get("RANGE")))
                if k not in seen_rel:
                    seen_rel.add(k)
                    rels.append(y)
        for x in payload.get("MATCH NOT FOUND INSTANCES") or []:
            if isinstance(x, dict):
                y = {**x, "TYPE_LABEL": fix(x.get("TYPE_LABEL"))}
                k = (fold_key(y.get("LABEL")), str(y.get("TYPE_LABEL")))
                if k not in seen_inst:
                    seen_inst.add(k)
                    insts.append(y)
        for x in payload.get("MATCHES FOUND") or []:
            if isinstance(x, dict) and x.get("IRI") not in seen_iri:
                seen_iri.add(x.get("IRI"))
                matches.append(x)

    if streamed:
        for payload in _iter_stage2_payloads(audit_path, _ae_existing_labels(loaded_ontology)
                                             if _ae_enabled(router) else None):
            take(payload)
    else:
        take(merged or {})
    take({"MATCH NOT FOUND INSTANCES": demoted, "MATCHES FOUND": new_matches})
    result = {
        "MATCH NOT FOUND": out_classes,
        "MATCH NOT FOUND RELATIONS": rels,
        "MATCH NOT FOUND INSTANCES": insts,
        "MATCHES FOUND": matches,
    }
    mark("rebuild")
    print(f"[stage3] pairwise DONE: {n_proposals} -> {len(out_classes)} classes "
          f"({stats.merged_labels} merged, {stats.to_existing} onto existing classes, {len(demoted)} demoted "
          f"to instances); judge calls ~{-(-stats.judged // max(1, cfg.judge_batch))}")

    if spec.get("audit", True):
        rep = await audit(store, judge, router if cp_spec.get("junk_filter") else None,
                          label_sample=int(spec.get("audit_labels", 400)))
        folder = audit_path.parent
        import dataclasses

        mark("audit")
        (folder / "dedup_audit.json").write_text(json.dumps(
            {**{k: v for k, v in dataclasses.asdict(rep).items() if k != "samples"}, "dedup": stats.__dict__,
             "timings": {"phases_s": phases, "store_calls": store.profile()}},
            indent=1, default=str))
        export_csv(rep, folder / "dedup_audit.csv")
        print(f"[stage3] audit: est. {rep.est_leftover_duplicate_pairs} leftover duplicate pair(s) "
              f"({rep.est_leftover_duplicate_rate:.2%} per class), over-merge {rep.over_merge.get('over_merge_rate')}, "
              f"junk precision {rep.junk_precision.get('precision')} -> {folder / 'dedup_audit.json'}")
    if not spec.get("keep_staging", False):
        await store.clear()
    print(f"[stage3] timings (s): {phases}; dedup phases: {stats.seconds}")
    print("[stage3] store calls (summed s / calls): " + ", ".join(
        f"{k} {v['seconds']}/{v['calls']}" for k, v in list(store.profile().items())[:10]))
    return result


def _append_audit(path: Path, chunk_idx: int, task: str, source: str | None, payload: dict[str, Any]) -> None:
    rec = {"chunk_idx": chunk_idx, "task": task, "source": source, "payload": payload}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


# ---------- Per-subcommand entry points ----------


async def prune_only_async(
    *,
    input_folder: Path,
    documents_dir: Path,
    output_root: Path,
    max_hops: int | None,
    max_cost_usd: float | None,
    dry_run: bool,
    suggested_new_classes: Path | None = None,
    compact_descriptions: bool = True,
) -> Path:
    return await _run(
        "prune",
        input_folder,
        documents_dir,
        output_root,
        max_hops,
        max_cost_usd,
        dry_run,
        suggestions_path=suggested_new_classes,
        compact_descriptions=compact_descriptions,
    )


async def expand_only_async(
    *,
    input_folder: Path,
    documents_dir: Path,
    output_root: Path,
    max_hops: int | None,
    max_cost_usd: float | None,
    dry_run: bool,
    suggested_new_classes: Path | None = None,
    compact_descriptions: bool = True,
) -> Path:
    return await _run(
        "expand",
        input_folder,
        documents_dir,
        output_root,
        max_hops,
        max_cost_usd,
        dry_run,
        suggestions_path=suggested_new_classes,
        compact_descriptions=compact_descriptions,
    )


# Which subcommands run the Stage-4 prune / expand halves.
PRUNE_OPERATIONS = ("prune", "prune-expand", "build")
EXPAND_OPERATIONS = ("expand", "prune-expand", "build", "expand-only", "build-expand-only")


async def _pe_entry(
    operation: str,
    *,
    input_folder: Path,
    documents_dir: Path,
    output_root: Path,
    max_hops: int | None,
    max_cost_usd: float | None,
    dry_run: bool,
    suggested_new_classes: Path | None = None,
    **opts: Any,
) -> Path:
    """Shared entry for prune-expand / expand-only (same pipeline; only the
    Stage-4 prune differs, keyed on `operation`)."""
    return await _run(
        operation,
        input_folder,
        documents_dir,
        output_root,
        max_hops,
        max_cost_usd,
        dry_run,
        suggestions_path=suggested_new_classes,
        **opts,
    )


async def prune_and_expand_async(**kwargs: Any) -> Path:
    return await _pe_entry("prune-expand", **kwargs)


async def expand_only_full_async(**kwargs: Any) -> Path:
    """`expand-only`: prune-expand without the prune -- every source class is
    kept; new classes, dedup and source-class equivalence still run."""
    return await _pe_entry("expand-only", **kwargs)


async def build_async(
    *,
    input_ontologies: list[Path],
    expand_only: bool = False,
    **kwargs: Any,
) -> Path:
    # build = merge + prune-expand (or expand-only) chained. Merge first
    # (sync), then drive the async LLM pipeline against the new folder.
    from backend.app.services.pipeline import run_merge

    merged_dir = run_merge(input_ontologies=input_ontologies, output_root=kwargs["output_root"])
    return await _pe_entry(
        "build-expand-only" if expand_only else "build",
        input_folder=merged_dir,
        **kwargs,
    )


async def _run(
    operation: str,
    input_folder: Path,
    documents_dir: Path,
    output_root: Path,
    max_hops: int | None,
    max_cost_usd: float | None,
    dry_run: bool,
    suggestions_path: Path | None = None,
    *,
    extract_tables: bool = False,
    mine_table_concepts: bool = False,
    table_vision: bool = True,
    single_pass_summaries: bool = False,
    select_subset: bool = False,
    selection_yes: bool = False,
    use_selection: Path | None = None,
    selection_sha256: str | None = None,
    selection_k_max: int | None = None,
    selection_outlier_sigma: float | None = None,
    selection_concurrency: int | None = None,
    summarization_concurrency: int | None = None,
    table_mining_concurrency: int | None = None,
    expansion_concurrency: int | None = None,
    classification_concurrency: int | None = None,
    proposal_concurrency: int | None = None,
    dedup_concurrency: int | None = None,
    compact_descriptions: bool = True,
    structured_data: Path | None = None,
    structured_limit: int | None = None,
    table_profile_concurrency: int | None = None,
    refresh_table_metadata: bool = False,
    source_class_relations: bool = True,
    source_class_relations_report: bool = False,
) -> Path:
    settings = get_settings()
    app_cfg = settings.app_config
    expansion_cfg = app_cfg.get("expansion", {}) or {}
    effective_hops = max_hops if max_hops is not None else int(expansion_cfg.get("prune_max_hops", 1))
    effective_cost_cap = (
        max_cost_usd if max_cost_usd is not None else float(expansion_cfg.get("max_cost_usd", 25.0))
    )

    if structured_data is not None and not dry_run:
        # Fail before any paid stage when the folder is wrong.
        from backend.app.services.structured.prune_expand_hook import check_folder

        check_folder(Path(structured_data), structured_limit)

    output_root.mkdir(parents=True, exist_ok=True)
    version_dir = versioning.new_version_dir(output_root, operation)
    audit_path = versioning.ensure_audit_log(version_dir)

    print(f"[{operation}] loading prior version: {input_folder}")
    loaded = folder_io.load_version_folder(input_folder)
    counts_before = folder_io.count_entities(loaded)

    suggested = load_suggested_classes(suggestions_path)
    if suggested:
        print(f"[{operation}] loaded {len(suggested)} user-suggested class(es) from {suggestions_path}")

    router = LLMRouter(settings)
    # One timer spans the whole run so the final table can attribute wall time
    # across table extraction, the four LLM stages and the deterministic pass.
    timer = StageTimer()

    # Pre-flight: surface unreadable documents BEFORE the first paid stage.
    # Text extraction can yield confident gibberish (subsetted /Type0 fonts with
    # no /ToUnicode CMap), and every downstream stage will happily pay to process
    # it. The check is local CPU only -- no LLM, page-sampled -- so it costs
    # seconds and can save an entire run.
    if documents_dir.exists():
        document_io.preflight_documents(documents_dir)

    # Corpus selection. Runs BEFORE table extraction so a run never pays vision costs for
    # documents the ontology will never see. Summarization here writes to the
    # shared eval_summaries/ cache, so the selected docs are free to summarize
    # again below and a later full register-documents reuses them too.
    #
    # Default off => `selected_paths` stays None and every downstream stage
    # walks the folder exactly as before.
    selected_paths: list[Path] | None = None
    if (select_subset or use_selection) and not source_class_relations_report:
        from backend.app.services import corpus_selection as _cs

        sel_cfg = _cs.SelectionConfig.from_app_config(
            app_cfg,
            k_max=selection_k_max,
            outlier_sigma=selection_outlier_sigma,
            label_concurrency=selection_concurrency,
        )
        # An approved preview is used as it is, never selected again: a new file or
        # another answer about document types could change the documents.
        approved = use_selection or (
            _cs.latest_preview(output_root, documents_dir, sel_cfg) if selection_yes else None)
        if approved is not None:
            report, selected_paths = _cs.read_approved(approved, documents_dir, sha256=selection_sha256)
            shutil.copyfile(approved, version_dir / "selection.json")
            print(f"[{operation}] using the approved subset in {approved}")
            _append_audit(audit_path, -1, "corpus_selection", None, {
                "approved": str(approved), "n_documents": report["n_documents"], "n_selected": len(selected_paths)})
    if select_subset and selected_paths is None and not source_class_relations_report:
        all_paths = list(ontology_io.iter_documents(documents_dir))
        if not all_paths:
            raise RuntimeError(f"No PDF/TXT documents found in {documents_dir}")
        print(
            f"[{operation}] corpus selection: profiling {len(all_paths)} document(s) "
            f"(summarize -> compress -> label -> embed)"
        )

        sum_cfg_sel = app_cfg.get("summarization", {}) or {}
        chunk_cfg_sel = app_cfg.get("chunking", {}) or {}
        _sel_summ_conc = int(
            summarization_concurrency
            if summarization_concurrency is not None
            else (app_cfg.get("concurrency", {}) or {}).get(
                "summarization", sum_cfg_sel.get("concurrency", 4)
            )
        )

        async def _summarize_for_selection(docs: list[LoadedDocument]) -> list[Any]:
            from backend.app.services.evaluated_summarizer import (
                evaluated_summarize_documents_async,
            )

            return await evaluated_summarize_documents_async(
                docs,
                router,
                threshold_tokens=int(chunk_cfg_sel.get("summarization_threshold_tokens", 2000)),
                eval_rounds=int(sum_cfg_sel.get("eval_rounds", 3)),
                questions_per_chunk=int(sum_cfg_sel.get("questions_per_chunk", 12)),
                max_chunk_tokens=int(sum_cfg_sel.get("max_chunk_tokens", 12_000)),
                overlap_tokens=int(sum_cfg_sel.get("overlap_tokens", 500)),
                summary_chunk_max_tokens=int(sum_cfg_sel.get("summary_chunk_max_tokens", 1_200)),
                chunk_size=int(chunk_cfg_sel.get("chunk_size", 800)),
                chunk_overlap=int(chunk_cfg_sel.get("chunk_overlap", 120)),
                encoding_name=chunk_cfg_sel.get("encoding", "o200k_base"),
                concurrency=_sel_summ_conc,
                use_cache=bool(chunk_cfg_sel.get("use_summary_cache", True)),
                max_cost_usd=effective_cost_cap if effective_cost_cap else 1000.0,
            )

        with timer.stage("select-corpus"):
            from backend.app.services.embeddings import Embedder

            profiles, skipped = await _cs.profile_corpus(
                all_paths,
                router,
                Embedder(),
                cfg=sel_cfg,
                summarize=_summarize_for_selection,
                batch_size=int(chunk_cfg_sel.get("streaming_batch_size", 16)),
            )
            sel_result = _cs.select_representatives(
                profiles, cfg=sel_cfg, skipped=skipped
            )

        report = _cs.selection_report(sel_result, documents_dir, sel_cfg)
        (version_dir / "selection.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(_cs.format_selection_summary(report))
        print(f"[{operation}] selection written to {version_dir / 'selection.json'}")
        _append_audit(audit_path, -1, "corpus_selection", None, {
            "n_documents": report["n_documents"],
            "n_selected": report["n_selected"],
            "k": report["k"],
            "doc_types": list(report["doc_types"].keys()),
        })

        if not sel_result.selected:
            raise RuntimeError("Corpus selection produced an empty subset")

        if not selection_yes:
            # Preview stop. Everything above is cents; everything below is the
            # $20+ run. The user sees the subset before committing to it.
            print(
                f"\n[{operation}] PREVIEW ONLY -- no ontology was built.\n"
                f"  Review {version_dir / 'selection.json'}, then re-run the same "
                f"command with --yes to build from exactly these "
                f"{len(sel_result.selected)} document(s)."
            )
            versioning.write_cost_report(version_dir, router.cost_report())
            _print_cost_summary(router)
            timer.print_report()
            (version_dir / "timings.json").write_text(
                json.dumps(timer.as_dict(), indent=2), encoding="utf-8"
            )
            return version_dir

        selected_paths = list(sel_result.selected)
        print(
            f"[{operation}] building ontology from {len(selected_paths)} selected "
            f"document(s) of {len(all_paths)}"
        )

    # From here on a run pays for the ontology itself: the subset preview above
    # stops before any of it.
    #
    # Compact class descriptions (default ON; --no-summarize-descriptions skips).
    # Stage 2 ships `compact_description` instead of the verbose text when it
    # exists: 78% fewer description tokens on the pharma merge, for cents. The
    # input folder is never written to: the descriptions go to this run's output
    # and to a cache, so another run from the same merge does not pay again.
    if compact_descriptions and not dry_run:
        compact = await summarize_class_descriptions_async(
            classes_dict=loaded.get("classes_dict", {}),
            router=router,
            max_cost_usd=min(5.0, effective_cost_cap),
        )
        if compact["classes_summarized"]:
            print(f"[{operation}] compacted {compact['classes_summarized']} class "
                  f"description(s) (${compact['cost_usd']:.4f})")

    # Source-class relations: duplicate classes ACROSS source ontologies
    # (different IRIs) -> owl:equivalentClass + primary / rdfs:subClassOf /
    # left alone. Before Stage 1 so Stage-2 menus, the label index, prune and
    # expand all see the links. Report mode previews and stops here.
    if (source_class_relations or source_class_relations_report) and not dry_run:
        from backend.app.services.source_class_relations import run_source_class_relations

        with timer.stage("source-class-relations"):
            scr_report = await run_source_class_relations(
                loaded, router, app_cfg=app_cfg,
                apply_changes=not source_class_relations_report,
            )
        (version_dir / "source_class_relations.json").write_text(
            json.dumps(scr_report, indent=2), encoding="utf-8"
        )
        _append_audit(audit_path, -1, "source_class_relations", None, scr_report["counts"])
        from backend.app.services import supervised

        supervised.report(source_class_relations=scr_report["counts"])  # the run page shows what the cap dropped
        if source_class_relations_report:
            print(
                f"\n[{operation}] REPORT ONLY -- no ontology was built.\n"
                f"  Review {version_dir / 'source_class_relations.json'}; re-run without "
                f"--source-class-relations-report to apply it (judge decisions are cached)."
            )
            versioning.write_cost_report(version_dir, router.cost_report())
            _print_cost_summary(router)
            timer.print_report()
            return version_dir

    # Phase 2a v2 (Option B): table extraction runs in PER-PDF SUBPROCESS
    # workers. Each worker exits before the next starts, so the kernel
    # reclaims all per-PDF memory unconditionally and the parent process
    # never accumulates extraction-loop heap. Empirically: peak worker
    # RSS ~39 MB on the largest PDF in the financial corpus, vs. ~640 MB
    # in-process before the OOM kill.
    if extract_tables and not dry_run:
        from backend.app.services import table_extract  # local import: pdfplumber heavy

        tables_dir = version_dir / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[{operation}] table extraction: scanning {documents_dir} for "
            f"PDFs (vision={'ON' if table_vision else 'OFF'}, "
            f"isolation=subprocess)"
        )
        with timer.stage("table-extract"):
            manifests = await table_extract.extract_tables_for_folder_subprocess(
                documents_dir,
                run_cache_dir=tables_dir,
                use_vision=table_vision,
                concurrency=table_extract.table_extraction_concurrency(),
                paths=selected_paths,
            )
        total = sum(int(m.get("n_tables", 0) or 0) for m in manifests.values())
        cost = sum(float(m.get("cost_usd", 0.0) or 0.0) for m in manifests.values())
        n_cached = sum(1 for m in manifests.values() if m.get("source") == "cache")
        n_failed = sum(
            1 for m in manifests.values()
            if m.get("source") in ("spawn-failed", "worker-failed")
        )
        print(
            f"[{operation}] table extraction done: {total} tables across "
            f"{len(manifests)} PDF(s) ({n_cached} cache-hits, {n_failed} failed), "
            f"cost ${cost:.4f}"
        )
        _append_audit(
            audit_path, -1, "table_extract", None,
            {
                "n_pdfs": len(manifests),
                "n_tables": total,
                "n_cached_pdfs": n_cached,
                "n_failed_pdfs": n_failed,
                "cost_usd": round(cost, 5),
                "vision_enabled": table_vision,
                "isolation": "subprocess",
            },
        )
        # The manifests dict only carries lightweight per-PDF stats (the
        # full JSON-LD payloads stay on disk in tables_dir + user cache).
        # Drop the dict + force a GC pass before the LLM stages begin.
        del manifests
        import gc as _gc
        _gc.collect()
        print(f"[{operation}] table extraction memory released; proceeding to LLM stages")

    # Phase 2a follow-up: anchor-bucket grouping for every extracted table.
    # Runs ONLY when tables were just extracted (i.e. tables_dir exists).
    # Two-layer matching: reuse existing ontology classes first, then collapse
    # cross-table duplicates, then emit MATCH NOT FOUND proposals anchored under
    # the 6 buckets in domain_concepts.owl.
    table_mining_stage2: dict[str, Any] | None = None
    # Mining is OPT-IN separately from extraction. `--tables` on its own
    # extracts StructuredTable payloads (useful on any corpus, and what
    # Phase 2 retrieval consumes); minting ONTOLOGY CLASSES from them
    # only makes sense for financial corpora, because the 6 anchor
    # buckets in domain_concepts.owl are financial by definition. Phase 2
    # cannot correct the taxonomy afterwards, so the class-minting half
    # needs its own deliberate opt-in.
    if extract_tables and mine_table_concepts and not dry_run:
        from backend.app.services import table_ontology_mining

        def _audit_table_mining(task: str, payload: dict[str, Any]) -> None:
            _append_audit(audit_path, -1, task, None, payload)

        # Table mining runs only here (prune-expand --tables), and prune-expand
        # has no --concurrency flag, so this is config-only.
        _app_cfg = get_settings().app_config
        _table_conc = int(
            table_mining_concurrency
            if table_mining_concurrency is not None
            else (_app_cfg.get("concurrency", {}) or {}).get(
                "table_mining",
                (_app_cfg.get("expansion", {}) or {}).get("max_concurrent_llm_calls", 4),
            )
        )
        print(f"[table-mining] concurrency = {_table_conc}")
        with timer.stage("table-mining"):
            table_mining_stage2 = await table_ontology_mining.mine_table_concepts_async(
                tables_dir=tables_dir,
                loaded_ontology=loaded,
                router=router,
                cache_dir=tables_dir,
                audit_callback=_audit_table_mining,
                concurrency=_table_conc,
            )

    # Spend + timings must survive a failure. Everything below the LLM stages
    # -- write_cost_report, _print_cost_summary, timer.print_report -- used to
    # sit AFTER them with no guard, so an abort in stage 3 discarded the cost
    # accounting for the entire run. A 65-minute, ~$25 run failed on one dedup
    # batch and reported $0, leaving the spend to be reconstructed by hand from
    # log fragments. The stage that fails is exactly the one whose cost you
    # need.
    try:
        deduped = await _run_llm_stages(
            loaded_ontology=loaded,
        documents_dir=documents_dir,
        router=router,
        max_hops=effective_hops,
        max_cost_usd=effective_cost_cap,
        dry_run=dry_run,
        app_cfg=app_cfg,
        audit_path=audit_path,
        suggested_new_classes=suggested or None,
        extra_stage2_results=[table_mining_stage2] if table_mining_stage2 else None,
        single_pass_summaries=single_pass_summaries,
        selected_paths=selected_paths,
        summarization_concurrency=summarization_concurrency,
        expansion_concurrency=expansion_concurrency,
        classification_concurrency=classification_concurrency,
            proposal_concurrency=proposal_concurrency,
            dedup_concurrency=dedup_concurrency,
            timer=timer,
        )
    except BaseException:
        # Report what was spent and where the time went, then re-raise
        # unchanged -- this is instrumentation, not error handling.
        print(f"\n[{operation}] FAILED -- partial accounting for this run:")
        try:
            versioning.write_cost_report(version_dir, router.cost_report())
            _print_cost_summary(router)
            timer.print_report()
            (version_dir / "timings.json").write_text(
                json.dumps(timer.as_dict(), indent=2), encoding="utf-8"
            )
        except Exception as report_exc:  # noqa: BLE001
            print(f"[{operation}] (could not write failure report: {report_exc})")
        raise

    # Inject user-suggested classes that the LLM didn't already propose. These
    # are ADDITIONAL classes the user wants in the ontology regardless of
    # whether the document corpus surfaced them.
    if suggested and operation in EXPAND_OPERATIONS:
        before = len(deduped.get("MATCH NOT FOUND", []))
        deduped = merge_suggestions_into_results(deduped, suggested)
        added = len(deduped["MATCH NOT FOUND"]) - before
        print(f"[{operation}] injected {added} user-suggested class(es) into MATCH NOT FOUND")

    # Stage 4: deterministic prune / extend depending on subcommand.
    # Timed with an explicit start/record rather than a `with` block -- it spans
    # ~100 lines across several optional layers (E/G/H), and wrapping it would
    # re-indent all of them for no gain.
    _stage4_started = time.monotonic()
    detected = extract_detected_iris(deduped)
    print(f"[stage4] detected {len(detected)} IRIs from MATCHES FOUND")
    # A matched member of an equivalence group always keeps the group's
    # PRIMARY (what extraction and retrieval use); a secondary survives prune
    # only when it was itself matched or protected.
    from backend.app.services.source_class_relations import primary_of as _primary_of

    _classes_now = loaded.get("classes_dict", {})
    _primaries = {_primary_of(_classes_now, i) for i in detected} - set(detected)
    if _primaries:
        detected = list(detected) + sorted(_primaries)
        print(f"[stage4] +{len(_primaries)} primary class(es) of matched equivalence-group members")

    out_ontology = loaded
    created: list[str] = []

    if operation in PRUNE_OPERATIONS:
        ontology_cfg = app_cfg.get("ontology", {}) or {}
        protected_prefixes = tuple(ontology_cfg.get("protected_iri_prefixes") or [])
        out_ontology, keep = _apply_prune(out_ontology, detected, protected_prefixes)
        n_protected = sum(
            1 for iri in out_ontology.get("classes_dict", {})
            if any(iri.startswith(p) for p in protected_prefixes)
        ) if protected_prefixes else 0
        protected_note = (
            f" ({n_protected} forced by {len(protected_prefixes)} protected prefix(es))"
            if protected_prefixes else ""
        )
        print(
            f"[stage4] pruned to {len(keep)} kept classes "
            f"(full IS-A hierarchy of detected + relationship partners){protected_note}"
        )

    if operation in EXPAND_OPERATIONS:
        ontology_cfg = app_cfg.get("ontology", {}) or {}
        base_iri = ontology_cfg.get("default_base_iri") or "https://veerla-ramrao.ai/ontology/merged#"
        parent_iri = ontology_cfg.get("default_parent_iri")
        out_ontology, created, created_props, skipped_rels, created_instances = _apply_expand(
            out_ontology, deduped, base_iri, parent_iri
        )
        print(
            f"[stage4] created {len(created)} new classes from MATCH NOT FOUND, "
            f"{len(created_instances)} new instances from MATCH NOT FOUND INSTANCES, "
            f"{len(created_props)} new relations from MATCH NOT FOUND RELATIONS, "
            f"{len(skipped_rels)} relation(s) skipped (unresolved endpoints)"
        )
        if skipped_rels:
            for s in skipped_rels:
                print(f"[stage4]   skipped relation: {s.get('reason')} -> {s.get('relation')}")

        # Endpoint-class review: classes minted from relation endpoints carry a
        # parent copied from the other end and a placeholder definition. One
        # batched call keeps/drops each, picks a root parent and defines it.
        # Runs when models.yaml defines `endpoint_class_review`.
        from backend.app.services.endpoint_class_review import review_endpoint_classes

        ecr = await review_endpoint_classes(
            out_ontology, router, only=list(created), created_props=list(created_props))
        if ecr and ecr.get("items"):
            _append_audit(audit_path, -1, "endpoint_class_review", None, ecr)
            gone = set(created) - set(out_ontology.get("classes_dict", {}))
            if gone:
                created = [c for c in created if c not in gone]
                created_props = [p for p in created_props
                                 if p in out_ontology.get("object_properties_dict", {})]

        # Layer G: top-level concept grouping (one LLM call). Collects the
        # remaining orphan classes (still parented at owl:Thing after the
        # geography pass) and asks the LLM to propose a small set of high-
        # level concept classes to group them. Purely additive; failures
        # are logged and ignored.
        orphan_classes = _collect_orphan_classes(
            out_ontology.get("classes_dict", {}),
            base_iri,
        )
        if orphan_classes:
            print(f"[stage4-G] concept_grouping: {len(orphan_classes)} orphan class(es) to group")
            cg_roots = concept_root_menu(out_ontology.get("classes_dict", {}))
            print(f"[stage4-G] concept roots: {[r['LABEL'] for r in cg_roots] or 'built-in default'}")
            cg_result = await _propose_concept_grouping(
                router, orphan_classes,
                concurrency=int(app_cfg.get("expansion", {}).get("max_concurrent_llm_calls", 8)),
                roots=cg_roots or None,
            )
            _append_audit(audit_path, -1, "concept_grouping", None, cg_result)
            concept_iris, cg_audit = apply_concept_grouping(
                classes_dict=out_ontology.setdefault("classes_dict", {}),
                default_base_iri=base_iri,
                llm_result=cg_result,
                default_parent_iri=parent_iri,
            )
            if cg_audit or concept_iris:
                _by_root: dict[str, int] = {}
                for rec in cg_audit:
                    _by_root[rec["concept_label"]] = _by_root.get(rec["concept_label"], 0) + 1
                print(
                    f"[stage4-G] concept-grouping re-homed {len(cg_audit)} class(es) "
                    f"under {len(concept_iris)} new concept class(es); "
                    f"DomainConcept={_by_root.get('DomainConcept', 0)}; "
                    f"top: {sorted(_by_root.items(), key=lambda kv: -kv[1])[:8]}"
                )
                created.extend(concept_iris)

        # Layer H: post-Stage-4 misclassification audit. Scans newly-
        # created classes for label patterns that don't match their
        # current parent (corporate suffix not under Organization, event
        # keyword not under Event, person-shape under Person/Role,
        # owl:Thing parent) and asks gpt-4o-mini to KEEP / RE_HOME /
        # CONVERT_TO_INSTANCE each. Purely additive.
        if app_cfg.get("expansion", {}).get("classification_audit_enabled", True):
            audit_summary = await run_classification_audit_async(
                classes_dict=out_ontology.setdefault("classes_dict", {}),
                instances_dict=out_ontology.setdefault("instances_dict", {}),
                router=router,
                default_base_iri=base_iri,
                concurrency=int(app_cfg.get("expansion", {}).get("max_concurrent_llm_calls", 8)),
                use_cache=True,
            )
            _append_audit(audit_path, -1, "classification_audit", None, audit_summary)

    timer.record("stage4-apply", time.monotonic() - _stage4_started)
    print(f"[stage4-apply] wall={format_duration(time.monotonic() - _stage4_started)}")

    # Structured data (opt-in): profile the tables AFTER the ontology is final
    # so their columns/metrics/filters can match or add classes. The metadata
    # files are cached for extract-entities --structured-data.
    structured_summary: dict[str, Any] | None = None
    if structured_data is not None and not dry_run:
        from backend.app.services.structured.prune_expand_hook import (
            resolve_concurrency,
            run_structured_profile,
        )

        _sd_started = time.monotonic()
        _onto_cfg = app_cfg.get("ontology", {}) or {}
        structured_summary = await run_structured_profile(
            folder=Path(structured_data),
            ontology=out_ontology,
            router=router,
            version_dir=version_dir,
            audit=lambda task, payload: _append_audit(audit_path, -1, task, "structured_data", payload),
            base_iri=_onto_cfg.get("default_base_iri") or "https://veerla-ramrao.ai/ontology/merged#",
            parent_iri=_onto_cfg.get("default_parent_iri"),
            limit=structured_limit,
            concurrency=resolve_concurrency(table_profile_concurrency, app_cfg),
            refresh=refresh_table_metadata,
        )
        created.extend(structured_summary["created_classes"])
        timer.record("structured-data", time.monotonic() - _sd_started)

    counts_after = folder_io.count_entities(out_ontology)
    print(f"[{operation}] entity counts: before={counts_before}, after={counts_after}")

    folder_io.save_ontology(version_dir, out_ontology)
    versioning.write_manifest(
        version_dir,
        operation=operation,
        parent_version=input_folder,
        # The documents this run read, as every step lists them: never a folder,
        # a hidden or unsupported file, or a link leading outside the approved folders.
        input_documents=list(ontology_io.iter_documents(documents_dir)) if documents_dir.exists() else [],
        model_ids={
            task: f"{spec['provider']}/{spec['model']}"
            for task, spec in router._tasks.items()
        },
        extra={
            "llm_total_cost_usd": round(router.total_cost_usd, 6),
            "max_hops_used": effective_hops,
        },
    )
    versioning.write_stats(
        version_dir,
        {
            "before": counts_before,
            "after": counts_after,
            "created_classes": created,
            "llm_total_cost_usd": round(router.total_cost_usd, 6),
            **({"structured_data": structured_summary} if structured_summary else {}),
        },
    )
    # Per-task spend breakdown. manifest/stats already carry the TOTAL, but a
    # total alone can't answer "where did the money go?" after the fact -- and at
    # tens of dollars a run, that is the question worth answering.
    versioning.write_cost_report(version_dir, router.cost_report())
    _print_cost_summary(router)
    # Wall time next to spend, because they rank differently: dedup is 22% of
    # the bill but a sequential barrier, while table extraction is nearly free
    # and was the long pole. Only the two together say which knob to turn.
    timer.print_report()
    # Also persisted, so a finished run can be compared against a later one
    # without having kept its console output.
    (version_dir / "timings.json").write_text(
        json.dumps(timer.as_dict(), indent=2), encoding="utf-8"
    )
    return version_dir


def _print_cost_summary(router: LLMRouter) -> None:
    """Print the run's spend, biggest task first, so it is visible without
    digging through the run folder."""
    rep = router.cost_report()
    by_task = rep["by_task"]
    print(f"\n[cost] LLM total: ${rep['total_cost_usd']:.2f} "
          f"across {rep['total_calls']:,} calls "
          f"(prompt-cache hit {rep['prompt_cache']['cache_hit_rate'] * 100:.0f}%)")
    for task, model in rep["unknown_cost_tasks"].items():
        print(f"[cost]   unknown cost, not in the total: {task} ({model})")
    for task, row in [(t, r) for t, r in by_task.items() if r["cost_usd"] is not None][:8]:
        share = (row["cost_usd"] / rep["total_cost_usd"] * 100) if rep["total_cost_usd"] else 0.0
        print(f"[cost]   ${row['cost_usd']:>7.2f}  {share:>4.0f}%  {row['calls']:>4} call(s)  "
              f"{task} ({row['model']})")
