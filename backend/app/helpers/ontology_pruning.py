import json
import re
from typing import Any, Dict, List, Optional

from copy import deepcopy
from collections import defaultdict, deque
from itertools import combinations
from pathlib import Path

from datetime import datetime



def classify_class_semantic_role(class_info: Dict[str, Any]) -> Dict[str, Any]:
    """
    Classify an OWL class into a likely semantic role.

    Returns a dict like:
    {
        "role": "relationship_like_class",
        "confidence": "high",
        "reasons": [...],
        "scores": {...}
    }
    """

    labels = [str(x) for x in class_info.get("labels", [])]
    comments = [str(x) for x in class_info.get("comments", [])]
    descriptions = [str(x) for x in class_info.get("descriptions", [])]

    superclass_names = []
    for sc in class_info.get("superclasses", []):
        if isinstance(sc, dict):
            superclass_names.append(
                " ".join(
                    str(sc.get(k, ""))
                    for k in ["name", "iri", "python_name", "type"]
                    if sc.get(k)
                )
            )
        else:
            superclass_names.append(str(sc))

    restriction_texts = []
    for r in class_info.get("restrictions_and_class_constructs", []):
        if isinstance(r, dict):
            pieces = [str(r.get("kind", "")), str(r.get("repr", ""))]
            prop = r.get("property")
            val = r.get("value")
            if isinstance(prop, dict):
                pieces.append(str(prop.get("name", "")))
                pieces.append(str(prop.get("iri", "")))
                pieces.append(str(prop.get("type", "")))
            if isinstance(val, dict):
                pieces.append(str(val.get("name", "")))
                pieces.append(str(val.get("iri", "")))
                pieces.append(str(val.get("type", "")))
            restriction_texts.append(" ".join(pieces))
        else:
            restriction_texts.append(str(r))

    text_parts = labels + comments + descriptions + superclass_names + restriction_texts
    text = " \n ".join(text_parts).lower()

    name = str(class_info.get("name", "")).lower()
    iri = str(class_info.get("iri", "")).lower()
    python_type = str(class_info.get("python_type", "")).lower()

    def count_matches(patterns: List[str], source_text: str) -> int:
        total = 0
        for p in patterns:
            if re.search(r"\b" + re.escape(p) + r"\b", source_text):
                total += 1
        return total

    relationship_terms = [
        "relationship", "association", "composition", "participation",
        "link", "role", "connection", "mapping", "correlation",
        "dependency", "interaction", "membership", "assignment"
    ]

    specification_terms = [
        "specification", "plan", "planned", "protocol", "definition",
        "template", "design", "instruction", "rule", "criterion",
        "criteria", "guideline", "schedule", "requirement"
    ]

    value_terms = [
        "value", "measurement", "quantity", "unit", "code", "status",
        "score", "result", "observation value", "dimension", "scale",
        "level", "amount", "date", "time", "interval", "duration"
    ]

    event_terms = [
        "event", "process", "procedure", "activity", "act", "encounter",
        "administration", "intervention", "assessment", "visit",
        "screening", "test", "collection", "observation"
    ]

    object_terms = [
        "person", "patient", "study", "protocol", "site", "organization",
        "investigator", "drug", "device", "substance", "specimen",
        "document", "arm", "cohort", "group", "subject", "condition",
        "disease", "treatment", "exposure", "agent", "product"
    ]

    relationship_score = 0
    specification_score = 0
    value_score = 0
    event_score = 0
    object_score = 0
    reasons: List[str] = []

    rel_hits = count_matches(relationship_terms, text)
    spec_hits = count_matches(specification_terms, text)
    val_hits = count_matches(value_terms, text)
    event_hits = count_matches(event_terms, text)
    obj_hits = count_matches(object_terms, text)

    relationship_score += rel_hits * 2
    specification_score += spec_hits * 2
    value_score += val_hits * 2
    event_score += event_hits * 2
    object_score += obj_hits

    if "a relationship between" in text:
        relationship_score += 5
        reasons.append("definition contains 'a relationship between'")

    if "comprised of" in text or "composed of" in text:
        relationship_score += 2
        reasons.append("definition suggests compositional relationship")

    if "specification" in text:
        specification_score += 3
        reasons.append("text contains 'specification'")

    if "planned" in text:
        specification_score += 2
        reasons.append("text contains 'planned'")

    if "objectpropertyclass" in text:
        relationship_score += 1
        reasons.append("restrictions reference object properties")

    if "thingclass" in python_type:
        reasons.append("structurally this is an OWL class (ThingClass)")

    # Strong name/label cues
    strong_label_text = " ".join(labels + [name, iri]).lower()

    if "relationship" in strong_label_text:
        relationship_score += 5
        reasons.append("name/label contains 'relationship'")

    if "specification" in strong_label_text:
        specification_score += 4
        reasons.append("name/label contains 'specification'")

    if "value" in strong_label_text or "measurement" in strong_label_text:
        value_score += 4
        reasons.append("name/label contains value/measurement language")

    if "event" in strong_label_text or "activity" in strong_label_text or "procedure" in strong_label_text:
        event_score += 3
        reasons.append("name/label contains event/process language")

    # Pick top role
    scores = {
        "relationship_like_class": relationship_score,
        "specification_class": specification_score,
        "value_or_measurement_class": value_score,
        "event_or_process_class": event_score,
        "domain_object_class": object_score,
    }

    top_role = max(scores, key=scores.get)
    top_score = scores[top_role]
    second_score = sorted(scores.values(), reverse=True)[1]

    if top_score >= second_score + 4:
        confidence = "high"
    elif top_score >= second_score + 2:
        confidence = "medium"
    else:
        confidence = "low"

    # Fallback if everything is weak
    if top_score == 0:
        top_role = "unclassified_class"
        confidence = "low"
        reasons.append("no strong semantic cues found")

    return {
        "role": top_role,
        "confidence": confidence,
        "reasons": sorted(set(reasons)),
        "scores": scores,
    }


def classify_classes_dict(classes_dict: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Add semantic role classification to every class in classes_dict.

    Returns a new dict with:
      class_info["semantic_role"]
    added to each entry.
    """
    result: Dict[str, Dict[str, Any]] = {}

    for key, class_info in classes_dict.items():
        enriched = dict(class_info)
        enriched["semantic_role"] = classify_class_semantic_role(class_info)
        result[key] = enriched

    return result


def split_classes_by_semantic_role(
    classes_dict: Dict[str, Dict[str, Any]]
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """
    Split classes into buckets by semantic role.

    Returns:
    {
        "domain_object_class": {...},
        "relationship_like_class": {...},
        "specification_class": {...},
        "value_or_measurement_class": {...},
        "event_or_process_class": {...},
        "unclassified_class": {...},
    }
    """
    classified = classify_classes_dict(classes_dict)

    buckets: Dict[str, Dict[str, Dict[str, Any]]] = {
        "domain_object_class": {},
        "relationship_like_class": {},
        "specification_class": {},
        "value_or_measurement_class": {},
        "event_or_process_class": {},
        "unclassified_class": {},
    }

    for key, class_info in classified.items():
        role = class_info.get("semantic_role", {}).get("role", "unclassified_class")
        if role not in buckets:
            role = "unclassified_class"
        buckets[role][key] = class_info

    return buckets

def get_labels_only_from_classes(classes_dict):
  labels_dict = {}
  for class_iri in classes_dict:
    class_dict = classes_dict[class_iri]

    labels_dict[class_iri] = {}
    labels_dict[class_iri]['labels'] = class_dict['labels']
    labels_dict[class_iri]['descriptions'] = "\n".join(class_dict['descriptions'])
    labels_dict[class_iri]['comments'] = class_dict['comments']
    labels_dict[class_iri]['annotations'] = class_dict['annotations']



  return labels_dict

def split_dict_by_size(d, chunk_size):
    items = list(d.items())

    for i in range(0, len(items), chunk_size):
        yield dict(items[i:i + chunk_size])


def append_raw_output_to_log(raw_output: str, log_file: str = "llm_audit_log.txt") -> None:
    """
    Append the full raw LLM output to a text log for auditing.
    """
    timestamp = datetime.utcnow().isoformat()

    with open(log_file, "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 80 + "\n")
        f.write(f"TIMESTAMP: {timestamp} UTC\n")
        f.write(raw_output)
        f.write("\n" + "=" * 80 + "\n")


def extract_json_from_output(raw_output: str) -> Optional[Dict[str, Any]]:
    """
    Extract JSON from LLM output that may contain explanatory text
    before or after the JSON.
    """
    fenced_match = re.search(r"```json\s*(\{.*?\})\s*```", raw_output, re.DOTALL)
    if fenced_match:
        json_str = fenced_match.group(1)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass

    start = raw_output.find("{")
    if start == -1:
        return None

    brace_count = 0
    end = None

    for i in range(start, len(raw_output)):
        char = raw_output[i]
        if char == "{":
            brace_count += 1
        elif char == "}":
            brace_count -= 1
            if brace_count == 0:
                end = i + 1
                break

    if end is None:
        return None

    json_str = raw_output[start:end]

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return None


def process_llm_outputs(
    raw_outputs: List[str],
    log_file: str = "llm_audit_log.txt"
) -> List[Dict[str, Any]]:
    """
    For each raw LLM output:
    1. log the full raw output
    2. extract the JSON
    3. return a list of parsed JSON dictionaries
    """
    parsed_dicts = []

    for i, raw_output in enumerate(raw_outputs):
        append_raw_output_to_log(raw_output, log_file=log_file)

        parsed_json = extract_json_from_output(raw_output)
        if parsed_json is not None:
            parsed_dicts.append(parsed_json)
        else:
            print(f"Warning: Could not extract valid JSON from output #{i}")
            print("RAW OUTPUT START")
            print(raw_output if isinstance(raw_output, str) else raw_output.get("response", ""))
            print("RAW OUTPUT END")
    return parsed_dicts


def make_hashable(obj: Any) -> Any:
    """
    Convert nested dict/list objects into a hashable form.
    """
    if isinstance(obj, dict):
        return tuple(sorted((k, make_hashable(v)) for k, v in obj.items()))
    elif isinstance(obj, list):
        return tuple(make_hashable(x) for x in obj)
    return obj


def unique_list(values: List[Any]) -> List[Any]:
    """
    Deduplicate a list while preserving order.
    Works for nested dict/list values too.
    """
    seen = set()
    result = []

    for value in values:
        marker = make_hashable(value)
        if marker not in seen:
            seen.add(marker)
            result.append(value)

    return result


def merge_scalar_values(v1: Any, v2: Any) -> Any:
    """
    Merge two scalar/non-dict/non-list values.
    If equal, keep one value.
    If different, return a deduplicated list.
    """
    if v1 == v2:
        return v1

    if isinstance(v1, list):
        combined = v1 + ([v2] if not isinstance(v2, list) else v2)
        return unique_list(combined)

    if isinstance(v2, list):
        combined = ([v1] if not isinstance(v1, list) else v1) + v2
        return unique_list(combined)

    return unique_list([v1, v2])


def recursive_merge(v1: Any, v2: Any, key_field: Optional[str] = None) -> Any:
    """
    Recursively merge two values.

    Rules:
    - dict + dict -> merge by keys recursively
    - list + list of dicts with key_field -> merge items by that key_field
    - list + list otherwise -> concatenate and deduplicate
    - scalars -> keep one if same, else convert to unique list
    """
    if isinstance(v1, dict) and isinstance(v2, dict):
        result = dict(v1)
        for key, value2 in v2.items():
            if key in result:
                result[key] = recursive_merge(result[key], value2)
            else:
                result[key] = value2
        return result

    if isinstance(v1, list) and isinstance(v2, list):
        # If a key_field is provided and all relevant items are dicts with that key,
        # merge list items by that key.
        if key_field and all(isinstance(x, dict) and key_field in x for x in v1 + v2):
            merged_by_key = {}

            for item in v1 + v2:
                item_key = item[key_field]
                if item_key in merged_by_key:
                    merged_by_key[item_key] = recursive_merge(merged_by_key[item_key], item)
                else:
                    merged_by_key[item_key] = dict(item)

            return list(merged_by_key.values())

        return unique_list(v1 + v2)

    return merge_scalar_values(v1, v2)


def merge_llm_jsons_recursive(dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Merge LLM JSON outputs recursively.

    Special handling:
    - 'MATCHES FOUND' items are merged by 'IRI'
    - 'MATCH NOT FOUND' items are merged by 'LABEL'
    """
    merged: Dict[str, Any] = {}

    for d in dicts:
        for top_key, value in d.items():
            if top_key not in merged:
                merged[top_key] = value
                continue

            if top_key == "MATCHES FOUND":
                merged[top_key] = recursive_merge(merged[top_key], value, key_field="IRI")
            elif top_key == "MATCH NOT FOUND":
                merged[top_key] = recursive_merge(merged[top_key], value, key_field="LABEL")
            else:
                merged[top_key] = recursive_merge(merged[top_key], value)

    return merged


def save_json(data: Any, output_file: str) -> None:
    """
    Save a Python object to a JSON file.
    """
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ============================================================
# BASIC HELPERS
# ============================================================

def slugify(text: str) -> str:
    """
    Convert a label into a safe IRI suffix.
    Example:
        'New Data Class Label' -> 'new_data_class_label'
    """
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unnamed_class"


def normalize_namespace(base_iri: str) -> str:
    """
    Ensure the namespace ends with / or #.
    """
    if base_iri.endswith("/") or base_iri.endswith("#"):
        return base_iri
    return base_iri + "/"


def make_class_iri(base_iri: str, label: str) -> str:
    """
    Create a class IRI from base IRI + label.
    """
    base_iri = normalize_namespace(base_iri)
    return f"{base_iri}{slugify(label)}"


def safe_get_iri(obj):
    """
    Extract iri from structures like:
      {"kind": "entity", "iri": "..."}
    or return None if not present.
    """
    if isinstance(obj, dict):
        return obj.get("iri")
    return None


def safe_name_from_iri(iri: str) -> str:
    """
    Extract a short local name from an IRI.
    """
    if not iri:
        return ""
    if "#" in iri:
        return iri.rsplit("#", 1)[-1]
    return iri.rstrip("/").rsplit("/", 1)[-1]


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_loaded_ontology_dict(loaded_ontology: dict):
    """
    Ensure ontology dict has expected top-level keys.
    """
    required_keys = [
        "classes_dict",
        "object_properties_dict",
        "data_properties_dict",
        "instances_dict",
    ]

    if not isinstance(loaded_ontology, dict):
        raise ValueError("loaded_ontology must be a dictionary")

    missing = [k for k in required_keys if k not in loaded_ontology]
    if missing:
        raise ValueError(
            f"loaded_ontology is missing required keys: {missing}. "
            f"Expected keys: {required_keys}"
        )


def extract_detected_iris(match_results: dict) -> list[str]:
    """
    Extract IRIs from:
    {
      "MATCHES FOUND": [
        {"IRI": "...", "TEXT_SNIPPET": "..."}
      ],
      "MATCH NOT FOUND": [...]
    }
    """
    iris = []
    for item in match_results.get("MATCHES FOUND", []):
        iri = item.get("IRI")
        if iri:
            iris.append(iri)
    return iris


# ============================================================
# GRAPH BUILDING OVER CLASSES
# ============================================================

def build_class_graph(classes_dict: dict) -> dict[str, set[str]]:
    """
    Build an undirected class graph using:
    - superclass links
    - restriction targets in restrictions_and_class_constructs

    This allows hop-based neighborhood expansion.

    Returns:
        adjacency[class_iri] = {neighbor_iri1, neighbor_iri2, ...}
    """
    adjacency = defaultdict(set)

    for class_iri, class_data in classes_dict.items():
        adjacency[class_iri]  # ensure node exists

        # 1) superclass edges
        for sc in class_data.get("superclasses", []):
            sc_iri = safe_get_iri(sc)
            if sc_iri and sc_iri in classes_dict:
                adjacency[class_iri].add(sc_iri)
                adjacency[sc_iri].add(class_iri)

        # 2) restriction / class construct edges
        for rc in class_data.get("restrictions_and_class_constructs", []):
            if not isinstance(rc, dict):
                continue

            value_iri = safe_get_iri(rc.get("value"))
            if value_iri and value_iri in classes_dict:
                adjacency[class_iri].add(value_iri)
                adjacency[value_iri].add(class_iri)

    return adjacency


def collect_related_class_iris(
    classes_dict: dict,
    detected_class_iris: list[str],
    max_hops: int = 1
) -> set[str]:
    """
    Collect all classes reachable within max_hops from the detected class IRIs.

    hop=0 -> only matched classes
    hop=1 -> direct neighbors
    hop=2 -> neighbors of neighbors
    etc.
    """
    if max_hops < 0:
        raise ValueError("max_hops must be >= 0")

    graph = build_class_graph(classes_dict)
    keep = set()
    queue = deque()

    for iri in detected_class_iris:
        if iri in classes_dict:
            keep.add(iri)
            queue.append((iri, 0))

    while queue:
        current_iri, current_hops = queue.popleft()

        if current_hops >= max_hops:
            continue

        for neighbor_iri in graph.get(current_iri, set()):
            if neighbor_iri not in keep:
                keep.add(neighbor_iri)
                queue.append((neighbor_iri, current_hops + 1))

    return keep


def _build_isa_indexes(classes_dict: dict) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Build (parent_of, children_of) indexes over the IS-A (subClassOf) edges.

    parent_of[iri]   = set of IRIs that are direct parents of `iri`.
    children_of[iri] = set of IRIs that are direct subclasses of `iri`.

    Only includes edges where both endpoints exist in `classes_dict`
    (skips dangling references to external IRIs).
    """
    parent_of: dict[str, set[str]] = {iri: set() for iri in classes_dict}
    children_of: dict[str, set[str]] = {iri: set() for iri in classes_dict}
    for iri, data in classes_dict.items():
        for sc in data.get("superclasses", []):
            sc_iri = safe_get_iri(sc)
            if sc_iri and sc_iri in classes_dict:
                parent_of[iri].add(sc_iri)
                children_of[sc_iri].add(iri)
    return parent_of, children_of


def collect_full_class_hierarchy(
    classes_dict: dict,
    seed_iris: list[str],
) -> set[str]:
    """For each seed IRI, return seeds plus ALL ancestors plus ALL
    descendants via the IS-A (subClassOf) hierarchy.

    The ancestor and descendant walks are SEPARATE traversals starting
    from the seeds, NOT a single BFS over the undirected IS-A graph:

      - Ancestor walk: from each seed, follow `parent_of` only.
      - Descendant walk: from each seed, follow `children_of` only.

    This means siblings of ancestors are NOT pulled in. If A subClassOf
    Mammal, and B subClassOf Mammal, seeding on A retains
    {A, Mammal, Animal, ..., A's descendants} but NOT B and B's
    descendants. Otherwise an ontology with a single common root (HP's
    BFO hierarchy is one example) would expand any single seed to the
    entire ontology.

    Unlike `collect_related_class_iris`, this walks ONLY subClassOf (not
    the undirected restriction graph), and the walk is UNBOUNDED in
    depth -- the full ancestor + descendant transitive closure of the
    seeds.
    """
    parent_of, children_of = _build_isa_indexes(classes_dict)
    seeds = [iri for iri in seed_iris if iri in classes_dict]
    keep: set[str] = set(seeds)

    # Ancestor walk: parents of seeds, parents-of-parents, etc. No
    # descent step here -- we stay on the upward chain.
    upward_queue: deque[str] = deque(seeds)
    upward_visited: set[str] = set(seeds)
    while upward_queue:
        cur = upward_queue.popleft()
        for parent in parent_of.get(cur, ()):
            if parent not in upward_visited:
                upward_visited.add(parent)
                keep.add(parent)
                upward_queue.append(parent)

    # Descendant walk: children of seeds, grandchildren, etc. No ascent
    # step here -- we stay on the downward chain.
    downward_queue: deque[str] = deque(seeds)
    downward_visited: set[str] = set(seeds)
    while downward_queue:
        cur = downward_queue.popleft()
        for child in children_of.get(cur, ()):
            if child not in downward_visited:
                downward_visited.add(child)
                keep.add(child)
                downward_queue.append(child)

    return keep


def expand_with_relationship_partners(
    keep: set[str],
    object_properties_dict: dict,
    data_properties_dict: dict,
) -> set[str]:
    """Augment `keep` with every class that appears as the OTHER endpoint
    of an object/data property whose domain or range already touches
    `keep`.

    Rationale: if class A is being kept and there's a property `worksFor`
    with domain=[A], range=[B], then keeping the property alone (with
    range pruned to []) loses the relationship's meaning. Adding B to
    `keep` preserves it intact.

    Note: this is a single-step extension -- we do NOT recursively walk
    the IS-A hierarchy of newly-added partner classes. Combine with
    `collect_full_class_hierarchy` first if you want hierarchy + relationships.
    """
    extra: set[str] = set()
    for props in (object_properties_dict, data_properties_dict):
        for prop_data in props.values():
            domain_iris = [safe_get_iri(d) for d in prop_data.get("domain", [])]
            range_iris = [safe_get_iri(r) for r in prop_data.get("range", [])]
            touches_keep = any(
                d in keep for d in domain_iris if d
            ) or any(r in keep for r in range_iris if r)
            if not touches_keep:
                continue
            for d in domain_iris:
                if d:
                    extra.add(d)
            for r in range_iris:
                if r:
                    extra.add(r)
    return keep | extra


# ============================================================
# PRUNING CLASSES
# ============================================================

def prune_class_entry(class_data: dict, keep_class_iris: set[str]) -> dict:
    """
    Prune one class entry so that internal references only point
    to retained classes where relevant.
    """
    pruned = deepcopy(class_data)

    # Keep only superclasses that are retained
    pruned["superclasses"] = [
        sc for sc in class_data.get("superclasses", [])
        if safe_get_iri(sc) in keep_class_iris
    ]

    # Keep only restrictions pointing to retained classes,
    # or non-class-valued constructs
    new_restrictions = []
    for rc in class_data.get("restrictions_and_class_constructs", []):
        if not isinstance(rc, dict):
            continue

        value_iri = safe_get_iri(rc.get("value"))
        if value_iri is None:
            new_restrictions.append(deepcopy(rc))
        elif value_iri in keep_class_iris:
            new_restrictions.append(deepcopy(rc))

    pruned["restrictions_and_class_constructs"] = new_restrictions

    return pruned


def prune_classes_dict(classes_dict: dict, keep_class_iris: set[str]) -> dict:
    """
    Keep only retained classes.
    """
    pruned = {}

    for iri, class_data in classes_dict.items():
        if iri in keep_class_iris:
            pruned[iri] = prune_class_entry(class_data, keep_class_iris)

    return pruned


# ============================================================
# PRUNING OBJECT PROPERTIES
# ============================================================

def prune_object_properties_dict(
    object_properties_dict: dict,
    keep_class_iris: set[str]
) -> dict:
    """
    Keep object properties only if their domain/range still touches retained classes.
    Also prune domain/range references.
    """
    pruned = {}

    for prop_iri, prop_data in object_properties_dict.items():
        new_prop = deepcopy(prop_data)

        # Domain
        domain_list = prop_data.get("domain", [])
        new_domain = [d for d in domain_list if safe_get_iri(d) in keep_class_iris]

        # Range
        range_list = prop_data.get("range", [])
        new_range = [r for r in range_list if safe_get_iri(r) in keep_class_iris]

        new_prop["domain"] = new_domain
        new_prop["range"] = new_range

        # Keep property if it still touches retained classes
        if new_domain or new_range:
            pruned[prop_iri] = new_prop

    return pruned


# ============================================================
# PRUNING DATA PROPERTIES
# ============================================================

def prune_data_properties_dict(
    data_properties_dict: dict,
    keep_class_iris: set[str]
) -> dict:
    """
    Keep data properties only if their domain still touches retained classes.
    """
    pruned = {}

    for prop_iri, prop_data in data_properties_dict.items():
        new_prop = deepcopy(prop_data)

        domain_list = prop_data.get("domain", [])
        new_domain = [d for d in domain_list if safe_get_iri(d) in keep_class_iris]

        new_prop["domain"] = new_domain

        if new_domain:
            pruned[prop_iri] = new_prop

    return pruned


# ============================================================
# PRUNING INSTANCES
# ============================================================

def prune_instances_dict(
    instances_dict: dict,
    keep_class_iris: set[str]
) -> dict:
    """
    Keep instances only if they are typed to retained classes.
    Assumes instance entries may contain something like:
      - "types"
      - or "direct_types"

    This function checks both to be safe.
    """
    pruned = {}

    for inst_iri, inst_data in instances_dict.items():
        new_inst = deepcopy(inst_data)

        types_list = inst_data.get("types", [])
        direct_types_list = inst_data.get("direct_types", [])

        new_types = [t for t in types_list if safe_get_iri(t) in keep_class_iris]
        new_direct_types = [t for t in direct_types_list if safe_get_iri(t) in keep_class_iris]

        if "types" in new_inst:
            new_inst["types"] = new_types
        if "direct_types" in new_inst:
            new_inst["direct_types"] = new_direct_types

        if new_types or new_direct_types:
            pruned[inst_iri] = new_inst

    return pruned


# ============================================================
# CREATE NEW PROPOSED CLASSES
# ============================================================

def create_new_class_entry(
    label: str,
    description: str,
    new_class_base_iri: str,
    default_parent_iri: str | None = None
) -> tuple[str, dict]:
    """
    Create a new class entry in the same general format as classes_dict.
    """
    new_iri = make_class_iri(new_class_base_iri, label)

    entry = {
        "name": safe_name_from_iri(new_iri),
        "iri": new_iri,
        "namespace": normalize_namespace(new_class_base_iri),
        "labels": [label],
        "comments": [],
        "descriptions": [description] if description else [],
        "annotations": {
            "generated": [True],
            "review_status": ["proposed"]
        },
        "superclasses": [],
        "restrictions_and_class_constructs": [],
        "equivalent_to": [],
        "equivalent_constructs": [],
        "disjoints": [],
        "python_type": "ThingClass",
        "direct_instances": [],
        "raw_axiom_triples": [],
        "semantic_role": {
            "role": "proposed_data_class",
            "confidence": "rule_based",
            "reasons": ["Created from MATCH NOT FOUND"],
            "scores": {}
        }
    }

    if default_parent_iri:
        entry["superclasses"].append({
            "kind": "entity",
            "name": safe_name_from_iri(default_parent_iri),
            "iri": default_parent_iri,
            "python_name": None,
            "type": "ThingClass"
        })

    return new_iri, entry

def normalize_to_string(value):
    """
    Convert a scalar/list/None into a clean string.
    If list, join unique non-empty string values with ' | '.
    """
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, list):
        cleaned = []
        for v in value:
            if v is None:
                continue
            s = str(v).strip()
            if s and s not in cleaned:
                cleaned.append(s)
        return " | ".join(cleaned)

    return str(value).strip()

_OWL_THING_IRI = "http://www.w3.org/2002/07/owl#Thing"


def _is_safe_geo_parent_for(class_label: str, parent_iri: str) -> bool:
    """Return True if `parent_iri` is a safe parent for a class with the
    given LABEL.

    Returns False (UNSAFE -- reject the parent assignment) when ALL of:
      - parent_iri's namespace contains the substring "ontology/geography"
        (loose host match for the configured geography ontology), AND
      - the class label has NO landform-keyword token (strait / island /
        ...), AND
      - the parent IRI's local name is itself NOT a landform keyword
        (so generic geographic parents like Country / GeographicEntity /
        Region don't get a free pass when the class label gives no
        positive geographic signal).

    Rationale: when Stage 2 / Layer D pushes a non-geographic concept
    (EV bus, Subsidy, Trade flow, ...) under a generic geography class,
    we ignore the parent and let the caller fall back to default ns +
    owl:Thing. Layer G will then re-parent under a sensible top-level
    concept. Strict-literal landform classes like Strait or Island
    still PASS for landform-keyword class labels (Bering Strait under
    Strait, etc.).
    """
    if not parent_iri:
        return True
    if "ontology/geography" not in parent_iri.lower():
        return True
    # Class label tokens.
    class_tokens = {
        t for t in re.split(r"[_\s]+", (class_label or "").lower()) if t
    }
    if class_tokens & _LANDFORM_KEYWORDS:
        return True
    # Parent local name token.
    parent_local = _local_name(parent_iri).lower()
    if parent_local in _LANDFORM_KEYWORDS:
        return True
    return False


# Standard upper ontologies whose namespaces we MUST NOT mint into.
# Without this guard, new classes parented under foaf:Organization,
# org:Role, skos:Concept etc. get IRIs in the upper-ontology namespace
# (e.g. http://xmlns.com/foaf/0.1/archerdanielsmidland) -- polluting a
# shared vocabulary AND silently force-protecting hundreds of squatted
# classes from prune (because the protected_iri_prefixes include FOAF).
# These prefixes catch the parent's namespace BEFORE the per-parent
# namespace-inheritance rule fires; classes with these parents fall
# back to `default_base_iri` (the project's own namespace).
_STANDARD_UPPER_ONTOLOGY_PREFIXES: tuple[str, ...] = (
    "http://xmlns.com/foaf/",
    "http://www.w3.org/ns/org",
    "http://www.w3.org/2004/02/skos/",
    "http://www.w3.org/2006/time",
    "http://www.w3.org/2002/07/owl",
    "http://www.w3.org/2000/01/rdf-schema",
    "http://www.w3.org/1999/02/22-rdf-syntax-ns",
    "http://www.w3.org/2001/XMLSchema",
    "http://purl.org/dc/",
)


def _derive_namespace_from_parent_iri(parent_iri: str | None, default_base_iri: str) -> str:
    """If `parent_iri` lives in a real domain ontology (anything other than
    owl:Thing or unset), derive the namespace prefix from it so a new
    sibling class lands in the same ontology. Otherwise fall back to
    `default_base_iri`.

    Hash-IRIs:  https://x/ontology/geography#Country -> https://x/ontology/geography#
    Path-IRIs:  https://x/ontology/cars/BMW         -> https://x/ontology/cars/

    Exception: standard upper ontologies (FOAF, ORG, SKOS, time, OWL,
    RDFS, RDF, XSD, DC) are NEVER minted into. A class parented at
    `foaf:Organization` mints in `default_base_iri`, not in FOAF.
    """
    if not parent_iri or parent_iri == _OWL_THING_IRI:
        return default_base_iri
    if any(parent_iri.startswith(p) for p in _STANDARD_UPPER_ONTOLOGY_PREFIXES):
        return default_base_iri
    if "#" in parent_iri:
        return parent_iri.rsplit("#", 1)[0] + "#"
    return parent_iri.rsplit("/", 1)[0] + "/"


_STOPWORD_TOKENS = frozenset({"the", "a", "an", "of", "and", "or"})


def _tokenize_label(label: str) -> frozenset[str]:
    """Lowercase + collapse periods + strip remaining punctuation + drop
    stopwords + return token set. Used for fuzzy class-label dedup so
    'Washington DC' and 'Washington D.C.' produce the same key
    {washington, dc}. Periods are stripped FIRST (not replaced with space)
    so 'D.C.' collapses to 'DC' before tokenization, not to 'D C' (two
    single-letter tokens that wouldn't match 'DC')."""
    if not label:
        return frozenset()
    s = label.lower().replace(".", "")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    tokens = {t for t in s.split() if t and t not in _STOPWORD_TOKENS}
    return frozenset(tokens)


def _fuzzy_lookup_class(
    label: str,
    parent_iri: str | None,
    classes_dict: dict,
    label_index: dict[str, str],
    token_index: dict[frozenset[str], str],
    token_postings: tuple[dict, dict] | None = None,
) -> str | None:
    """Try to find an existing class IRI that matches `label`. Returns the
    matched IRI or None.

    Order:
      1. Exact case-insensitive label/name match (via label_index).
      2. Token-set exact match (via token_index) -- catches 'Washington DC'
         vs 'Washington D.C.'.
      3. Substring containment + same parent -- catches 'Washington' vs
         'Washington DC' only when both share the same resolved parent
         (so 'Washington Bridge' doesn't conflate with 'Washington').
    """
    key = label.strip().lower()
    if not key:
        return None

    # 1. Exact case-insensitive.
    hit = label_index.get(key)
    if hit:
        return hit

    # 2. Token-set exact.
    tokens = _tokenize_label(label)
    if tokens:
        hit = token_index.get(tokens)
        if hit:
            return hit

        # 3. Substring + same-parent containment.
        if token_postings is not None and len(tokens) <= _SUBSET_ENUM_MAX_TOKENS:
            return _containment_lookup(tokens, parent_iri, classes_dict, token_index, *token_postings)
        for existing_tokens, existing_iri in token_index.items():
            if not existing_tokens:
                continue
            # One is a strict subset of the other (e.g. {Washington} subset
            # of {Washington, DC}).
            if tokens < existing_tokens or existing_tokens < tokens:
                existing = classes_dict.get(existing_iri) or {}
                existing_parent = _first_super_iri(existing)
                if existing_parent == parent_iri:
                    return existing_iri
    return None


# Step 3 above, indexed: the strict subsets of a label's token set are
# enumerated (2^n - 2 lookups; labels are a few words), its strict supersets
# are drawn from the posting list of its rarest token, and the matches are
# taken in token_index insertion order -- so it returns exactly what the
# full scan returns. The scan cost ~2 ms per call at 14k classes and made
# Stage 4 quadratic; it remains for longer labels.
_SUBSET_ENUM_MAX_TOKENS = 10


def _containment_lookup(
    tokens: frozenset[str],
    parent_iri: str | None,
    classes_dict: dict,
    token_index: dict[frozenset[str], str],
    position: dict[frozenset[str], int],
    postings: dict[str, list[frozenset[str]]],
) -> str | None:
    found: set[frozenset[str]] = set()
    toks = sorted(tokens)
    for r in range(1, len(toks)):
        for sub in combinations(toks, r):
            k = frozenset(sub)
            if k in token_index:
                found.add(k)
    rarest = min((postings.get(t, ()) for t in toks), key=len)
    found.update(k for k in rarest if tokens < k)
    for k in sorted(found, key=position.__getitem__):
        existing_iri = token_index[k]
        if _first_super_iri(classes_dict.get(existing_iri) or {}) == parent_iri:
            return existing_iri
    return None


def _first_super_iri(class_record: dict) -> str | None:
    supers = class_record.get("superclasses") or []
    for s in supers:
        if isinstance(s, dict):
            iri = s.get("iri")
            if isinstance(iri, str) and iri:
                return iri
        elif isinstance(s, str) and s:
            return s
    return None


def _token_keys_of(iri: str, data: dict):
    """One class's token sets, in the order the token index sees them."""
    for label_source in (data.get("labels") or []):
        text = None
        if isinstance(label_source, str):
            text = label_source
        elif isinstance(label_source, dict):
            v = label_source.get("value")
            if isinstance(v, str):
                text = v
        if text:
            toks = _tokenize_label(text)
            if toks:
                yield toks
    name = data.get("name") or safe_name_from_iri(iri)
    if isinstance(name, str):
        toks = _tokenize_label(name)
        if toks:
            yield toks


def _index_tokens_of(index: dict[frozenset[str], str], iri: str, data: dict) -> None:
    """Add one class's token sets to a token index (first entry wins)."""
    for toks in _token_keys_of(iri, data):
        index.setdefault(toks, iri)


def _build_token_index(classes_dict: dict) -> dict[frozenset[str], str]:
    """Build a token-set -> IRI index over current classes (FIRST entry
    wins on collisions). Companion to `_build_label_to_iri_index` for
    multi-word variant dedup."""
    index: dict[frozenset[str], str] = {}
    for iri, data in _primaries_first(classes_dict):
        _index_tokens_of(index, iri, data)
    return index


class _ClassIndexes:
    """The label and token-set indexes over a classes_dict, kept current as
    the caller adds classes instead of being rebuilt for every item.

    Rebuilding them per proposal made Stage 4 quadratic: 7,069 full rebuilds
    for 1,500 classes + 4,500 instances + 1,000 relations (197 s, ~99% of the
    step); extrapolated, ~2 days at 100k classes (2026-10-19 export test).
    The result is identical to a rebuild: new classes are appended to the
    dict, and both indexes keep the FIRST entry per key, so indexing the new
    class last is exactly what a rebuild would do. Call `added(iri)` right
    after inserting a class; if the dict changes any other way (its size
    differs from what this object saw) the indexes are rebuilt."""

    def __init__(self, classes_dict: dict) -> None:
        self._classes = classes_dict
        self._label: dict[str, str] | None = None
        self._token: dict[frozenset[str], str] | None = None
        self._postings: tuple[dict, dict] | None = None   # (position, token -> keys)
        self._count = len(classes_dict)

    def _reset(self) -> None:
        self._label = self._token = self._postings = None
        self._count = len(self._classes)

    def _check(self) -> None:
        if len(self._classes) != self._count:          # changed behind our back
            self._reset()

    @property
    def label(self) -> dict[str, str]:
        self._check()
        if self._label is None:
            self._label = _build_label_to_iri_index(self._classes)
        return self._label

    @property
    def token(self) -> dict[frozenset[str], str]:
        self._check()
        if self._token is None:
            self._token = _build_token_index(self._classes)
        return self._token

    @property
    def postings(self) -> tuple[dict, dict]:
        """(insertion position of each token-index key, token -> keys holding
        it) for _fuzzy_lookup_class's indexed containment step."""
        token = self.token
        if self._postings is None:
            position: dict[frozenset[str], int] = {}
            postings: dict[str, list[frozenset[str]]] = defaultdict(list)
            for k in token:
                self._register(k, position, postings)
            self._postings = (position, postings)
        return self._postings

    @staticmethod
    def _register(key: frozenset[str], position: dict, postings: dict) -> None:
        position[key] = len(position)
        for t in key:
            postings[t].append(key)

    def added(self, iri: str) -> None:
        """Index the class just inserted under `iri` (no-op if it existed)."""
        n = len(self._classes)
        if n == self._count:
            return
        if n != self._count + 1 or iri not in self._classes:
            self._reset()                                # not a single append: rebuild lazily
            return
        data = self._classes[iri]
        if self._label is not None:
            _index_labels_of(self._label, iri, data)
        if self._token is not None:
            for k in _token_keys_of(iri, data):
                if k not in self._token:
                    self._token[k] = iri
                    if self._postings is not None:
                        self._register(k, *self._postings)
        self._count = n


def add_new_classes_from_match_not_found(
    loaded_ontology: dict,
    match_results: dict,
    new_class_base_iri: str,
    default_parent_iri: str | None = None,
    inplace: bool = False,
) -> tuple[dict, list[str]]:
    """Add new proposed classes from MATCH NOT FOUND into classes_dict.

    For each entry:
      - Resolve PARENT_LABEL to an existing class IRI when possible (via
        the same label index as relation resolution).
      - Derive the new class's IRI namespace from the resolved parent
        (so 'Washington' parented at geography:Country lands at
        geography:Washington, not at default:washington).
      - Fuzzy-dedup the proposal's label against existing + just-added
        classes (exact, tokenized, substring+same-parent). Match -> reuse
        existing IRI; fold the proposal's description into the survivor
        rather than minting a duplicate.

    Two-pass design: pass 1 mints every entry whose PARENT_LABEL resolves
    to something in DATA_CLASSES (or is NONE / owl:Thing). Pass 2 re-runs
    for entries whose PARENT_LABEL is the LABEL of an entry minted in
    pass 1 (handles the chain-rule case where the LLM proposes a parent
    class in the same response). Convergence in at most `len(entries)`
    passes; in practice 2-3 passes suffice.
    """
    result = loaded_ontology if inplace else deepcopy(loaded_ontology)
    classes_dict = result.setdefault("classes_dict", {})
    created_iris: list[str] = []

    entries = list(match_results.get("MATCH NOT FOUND", []))
    # A "new class" whose LABEL is an identifier is a reference to an existing
    # class, never a new one; minting it creates an "http_..." junk class.
    entries = [e for e in entries
               if not (isinstance(e, dict) and (looks_like_iri(e.get("LABEL"))
                                                or _never_a_class(e.get("LABEL"))))]
    pending = entries[:]  # entries whose parent isn't yet resolved
    max_passes = max(len(entries) + 1, 2)
    idx = _ClassIndexes(classes_dict)

    for _ in range(max_passes):
        if not pending:
            break
        still_pending: list[dict] = []
        progressed = False

        for item in pending:
            if not isinstance(item, dict):
                continue
            label = normalize_to_string(item.get("LABEL"))
            description = normalize_to_string(item.get("DESCRIPTION"))
            parent_label = normalize_to_string(item.get("PARENT_LABEL") or item.get("PARENT") or "")

            if not label:
                continue

            # The indexes reflect classes minted earlier in THIS pass (e.g.
            # when "Washington" is minted first, "Washington DC" must see it
            # for fuzzy dedup) -- `idx` adds each one as it is minted.
            label_index = idx.label
            token_index = idx.token

            # Resolve parent. "NONE", empty, or unresolved -> default_parent_iri.
            parent_iri = default_parent_iri
            if parent_label and parent_label.upper() != "NONE":
                if parent_label in classes_dict:
                    parent_iri = parent_label
                else:
                    hit = label_index.get(parent_label.strip().lower())
                    if hit:
                        parent_iri = hit
                    else:
                        # Parent not yet resolvable -- defer to next pass.
                        still_pending.append(item)
                        continue

            # Geographic-parent safety guard: if the LLM picked a geography
            # class as parent for a class whose label has no landform signal,
            # demote to default ns + default parent. Layer G concept_grouping
            # will re-parent under a sensible top-level concept later.
            if not _is_safe_geo_parent_for(label, parent_iri):
                parent_iri = default_parent_iri

            # Fuzzy dedup against existing classes.
            existing_iri = _fuzzy_lookup_class(
                label, parent_iri, classes_dict, label_index, token_index, idx.postings
            )
            if existing_iri:
                existing_rec = classes_dict[existing_iri]
                if description:
                    descs = existing_rec.setdefault("descriptions", [])
                    if description not in descs:
                        descs.append(description)
                progressed = True
                continue

            base = _derive_namespace_from_parent_iri(parent_iri, new_class_base_iri)
            new_iri, entry = create_new_class_entry(
                label=label,
                description=description,
                new_class_base_iri=base,
                default_parent_iri=parent_iri,
            )
            if new_iri not in classes_dict:
                classes_dict[new_iri] = entry
                idx.added(new_iri)
                created_iris.append(new_iri)
                progressed = True

        pending = still_pending
        if not progressed:
            # Force-flush the unresolvable rest with default_parent_iri so
            # we never lose data; just lose the chain-rule placement.
            for item in pending:
                if not isinstance(item, dict):
                    continue
                label = normalize_to_string(item.get("LABEL"))
                description = normalize_to_string(item.get("DESCRIPTION"))
                if not label:
                    continue
                label_index = idx.label
                token_index = idx.token
                existing_iri = _fuzzy_lookup_class(
                    label, default_parent_iri, classes_dict, label_index, token_index, idx.postings
                )
                if existing_iri:
                    existing_rec = classes_dict[existing_iri]
                    if description:
                        descs = existing_rec.setdefault("descriptions", [])
                        if description not in descs:
                            descs.append(description)
                    continue
                base = _derive_namespace_from_parent_iri(default_parent_iri, new_class_base_iri)
                new_iri, entry = create_new_class_entry(
                    label=label,
                    description=description,
                    new_class_base_iri=base,
                    default_parent_iri=default_parent_iri,
                )
                if new_iri not in classes_dict:
                    classes_dict[new_iri] = entry
                    idx.added(new_iri)
                    created_iris.append(new_iri)
            break

    return result, created_iris


def make_instance_iri(base_iri: str, canonical_label: str) -> str:
    """Create a named-individual IRI from base IRI + canonical label.
    Slug is computed from the canonical form, so equivalent surface forms
    (e.g. 'Jan 2004' / 'Jan04' / 'January 2004') that all share
    CANONICAL_FORM='January 2004' produce the SAME IRI."""
    base_iri = normalize_namespace(base_iri)
    return f"{base_iri}{slugify(canonical_label)}"


def create_new_instance_entry(
    label: str,
    canonical_label: str,
    type_iri: str,
    description: str,
    new_instance_base_iri: str,
) -> tuple[str, dict]:
    """Create a named-individual entry in the same shape as instances_dict
    values produced by extract_instance(). The instance is typed at
    type_iri (one entry in both `types` and `direct_types`)."""
    new_iri = make_instance_iri(new_instance_base_iri, canonical_label)
    labels = []
    for s in (canonical_label, label):
        s = (s or "").strip()
        if s and s not in labels:
            labels.append(s)

    type_ref = {
        "kind": "entity",
        "name": safe_name_from_iri(type_iri),
        "iri": type_iri,
        "python_name": None,
        "type": "ThingClass",
    }
    entry = {
        "name": safe_name_from_iri(new_iri),
        "iri": new_iri,
        "namespace": normalize_namespace(new_instance_base_iri),
        "labels": labels,
        "comments": [],
        "descriptions": [description] if description else [],
        "annotations": {
            "generated": [True],
            "review_status": ["proposed"],
            "canonical_form": [canonical_label],
        },
        "types": [type_ref],
        "direct_types": [type_ref],
        "prop_assertions": {},
        "inverse_assertions": [],
        "python_name": None,
        "raw_axiom_triples": [],
    }
    return new_iri, entry


def add_new_instances_from_match_results(
    loaded_ontology: dict,
    match_results: dict,
    new_instance_base_iri: str,
    default_type_iri: str | None = None,
    inplace: bool = False,
) -> tuple[dict, list[str]]:
    """Add LLM-proposed named individuals from MATCH NOT FOUND INSTANCES
    into instances_dict. Each entry is expected to look like:

        {"LABEL": "Jan 2004",
         "CANONICAL_FORM": "January 2004",
         "TYPE_LABEL": "Year",
         "DESCRIPTION": "<context>"}

    Behavior:
      - Resolve TYPE_LABEL to a class IRI via the label index (exact +
        fuzzy lookup, same as parent resolution for classes).
      - Derive the instance's IRI namespace from the resolved type's
        namespace (so 'January 2004' typed as time:Year lands at
        http://www.w3.org/2006/time#january_2004, not in default).
      - Dedup by IRI: if the same canonical form already produced an
        instance earlier in the same call (or already existed in
        instances_dict), merge LABELs + descriptions into the existing
        entry instead of double-creating.

    IMPORTANT: call this AFTER add_new_classes_from_match_not_found so
    classes proposed by the same LLM run are already in classes_dict and
    can be referenced as TYPE_LABEL.

    Returns:
      (extended_ontology, created_instance_iris)
    """
    result = loaded_ontology if inplace else deepcopy(loaded_ontology)
    classes_dict = result.get("classes_dict", {})
    instances_dict = result.setdefault("instances_dict", {})
    created_iris: list[str] = []

    fallback_type = default_type_iri or _OWL_THING_IRI
    idx = _ClassIndexes(classes_dict)

    for item in match_results.get("MATCH NOT FOUND INSTANCES", []):
        if not isinstance(item, dict):
            continue
        label = normalize_to_string(item.get("LABEL"))
        canonical = normalize_to_string(
            item.get("CANONICAL_FORM") or item.get("CANONICAL_LABEL") or label
        )
        type_label = normalize_to_string(item.get("TYPE_LABEL") or item.get("TYPE") or "")
        description = normalize_to_string(item.get("DESCRIPTION"))

        if not canonical:
            continue

        # Resolve type label to an existing class IRI.
        type_iri = fallback_type
        if type_label and type_label.upper() != "NONE":
            if type_label in classes_dict:
                type_iri = type_label
            else:
                label_index = idx.label
                hit = label_index.get(type_label.strip().lower())
                if not hit:
                    token_index = idx.token
                    hit = _fuzzy_lookup_class(
                        type_label, None, classes_dict, label_index, token_index, idx.postings
                    )
                if hit:
                    type_iri = hit

        # Namespace derived from the resolved type's namespace -- so a Year
        # in the time ontology produces an instance in the time namespace.
        instance_base = _derive_namespace_from_parent_iri(type_iri, new_instance_base_iri)
        new_iri = make_instance_iri(instance_base, canonical)

        if new_iri in instances_dict:
            existing = instances_dict[new_iri]
            # Merge labels
            existing_labels = existing.setdefault("labels", [])
            for s in (label, canonical):
                s = (s or "").strip()
                if s and s not in existing_labels:
                    existing_labels.append(s)
            # Merge description
            if description:
                descs = existing.setdefault("descriptions", [])
                if description not in descs:
                    descs.append(description)
            continue

        _, entry = create_new_instance_entry(
            label=label,
            canonical_label=canonical,
            type_iri=type_iri,
            description=description,
            new_instance_base_iri=instance_base,
        )
        instances_dict[new_iri] = entry
        created_iris.append(new_iri)

    return result, created_iris


def make_property_iri(base_iri: str, label: str) -> str:
    """
    Create an object-property IRI from base IRI + label.
    Mirrors `make_class_iri` so proposed properties live in the same
    user-controlled namespace as proposed classes.
    """
    base_iri = normalize_namespace(base_iri)
    return f"{base_iri}{slugify(label)}"


def create_new_object_property_entry(
    label: str,
    description: str,
    domain_iri: str | None,
    range_iri: str | None,
    new_property_base_iri: str,
) -> tuple[str, dict]:
    """
    Create a new object-property entry in the same shape as
    object_properties_dict values. Counterpart to
    `create_new_class_entry`.
    """
    new_iri = make_property_iri(new_property_base_iri, label)

    entry = {
        "name": safe_name_from_iri(new_iri),
        "iri": new_iri,
        "namespace": normalize_namespace(new_property_base_iri),
        "labels": [label],
        "comments": [],
        "descriptions": [description] if description else [],
        "annotations": {
            "generated": [True],
            "review_status": ["proposed"],
        },
        "property_kind": "object_property",
        "superproperties": [],
        "property_constructs": [],
        "domain": [{
            "kind": "entity",
            "name": safe_name_from_iri(domain_iri),
            "iri": domain_iri,
            "python_name": None,
            "type": "ThingClass",
        }] if domain_iri else [],
        "range": [{
            "kind": "entity",
            "name": safe_name_from_iri(range_iri),
            "iri": range_iri,
            "python_name": None,
            "type": "ThingClass",
        }] if range_iri else [],
        "inverse_property": None,
        "characteristics": [],
        "python_name": None,
        "disjoints": [],
        "raw_axiom_triples": [],
    }
    return new_iri, entry


def _build_label_to_iri_index(classes_dict: dict) -> dict[str, str]:
    """Return a case-insensitive {label_or_name: iri} index over the
    current classes_dict. The FIRST entry wins on collisions (rare; if it
    happens the user can pin a specific IRI via the prompt instead).

    Used to resolve LLM-proposed DOMAIN/RANGE labels to actual class IRIs
    when adding new relations.
    """
    index: dict[str, str] = {}
    for iri, data in _primaries_first(classes_dict):
        _index_labels_of(index, iri, data)
    return index


def _primaries_first(classes_dict: dict):
    """Classes in dict order, but SECONDARY members of an owl:equivalentClass
    group (`primary_class_iri` set to another class, see
    services/source_class_relations.py) after everything else -- so on a
    label collision ("Person": foaf + OCRe) the first-wins indexes resolve to
    the group's primary instead of whichever copy the merge loaded first."""
    later = []
    for iri, data in classes_dict.items():
        p = data.get("primary_class_iri") if isinstance(data, dict) else None
        if p and p != iri:
            later.append((iri, data))
        else:
            yield iri, data
    yield from later


def _index_labels_of(index: dict[str, str], iri: str, data: dict) -> None:
    """Add one class's labels and local name to a label index (first entry wins)."""
    for lab in data.get("labels", []) or []:
        if isinstance(lab, str) and lab.strip():
            index.setdefault(lab.strip().lower(), iri)
        elif isinstance(lab, dict):
            v = lab.get("value")
            if isinstance(v, str) and v.strip():
                index.setdefault(v.strip().lower(), iri)
    # Index the local name (e.g. "Person" from "ex:Person").
    name = data.get("name") or safe_name_from_iri(iri)
    if isinstance(name, str) and name.strip():
        index.setdefault(name.strip().lower(), iri)


_MAX_AUTOMINT_LABEL_LEN = 80


def _local_name(iri: str) -> str:
    """Return the fragment after # or the last path segment."""
    if "#" in iri:
        return iri.rsplit("#", 1)[1]
    return iri.rsplit("/", 1)[-1]


def _namespace_of(iri: str) -> str:
    if "#" in iri:
        return iri.rsplit("#", 1)[0] + "#"
    return iri.rsplit("/", 1)[0] + "/"


def infer_stem_relations(
    classes_dict: dict,
    obj_props_dict: dict,
    new_property_base_iri: str,
) -> tuple[dict, list[str]]:
    """Deterministic relation enrichment based on shared local-name stems.

    For each pair of classes (A, B) in `classes_dict` where:
      - `slugify(local_name(B))` starts with `slugify(local_name(A)) + "_"`
        (A is a strict underscore-delimited prefix of B), AND
      - A and B live in the same IRI namespace (so we don't conflate
        helium-the-element with helium_market-the-default-namespace
        proposal that just happens to share a label stem),
    propose a `has_<suffix>` relation A -> B (e.g.
    `helium has_market helium_market`, `helium has_supply helium_supply`).

    Skips when a property with the same name + domain + range already
    exists (no double-adds). Annotates new properties with
    `auto_created_via: ["stem_inference"]` for traceability.

    Returns the updated `obj_props_dict` (modified in place; same object
    returned for convenience) and a list of newly-created property IRIs.
    """
    created: list[str] = []
    # Index classes by namespace -> list of (slug, iri) for O(N log N) lookup
    # of stem-prefix candidates (instead of N^2 over the full dict).
    by_namespace: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for iri in classes_dict:
        ns = _namespace_of(iri)
        slug = slugify(_local_name(iri))
        if slug and slug != "unnamed_class":
            by_namespace[ns].append((slug, iri))

    for ns, items in by_namespace.items():
        # Sort by slug length ascending — shorter slugs are likely prefixes.
        items.sort(key=lambda x: (len(x[0]), x[0]))
        # long slugs grouped under each of their underscore prefixes, in
        # `items` order: `long.startswith(short + "_")` holds exactly when
        # `short` is one of long's underscore prefixes. Same pairs, same
        # order as comparing every pair (which made this O(N^2) per
        # namespace: ~65% of Stage 4 at 14k classes).
        under: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for long_slug, long_iri in items:
            for k, ch in enumerate(long_slug):
                if ch == "_" and k > 0:
                    under[long_slug[:k]].append((long_slug, long_iri))
        for short_slug, short_iri in items:
            prefix = short_slug + "_"
            for long_slug, long_iri in under.get(short_slug, ()):
                if long_slug == short_slug:
                    continue
                suffix = long_slug[len(prefix):]
                if not suffix:
                    continue
                # Property name: has_<suffix>.
                prop_label = f"has_{suffix}"
                prop_iri = make_property_iri(new_property_base_iri, prop_label)

                # Skip if an existing property of this name already covers
                # this exact domain->range pair.
                existing = obj_props_dict.get(prop_iri)
                if existing:
                    existing_domain_iris = {safe_get_iri(d) for d in existing.get("domain") or []}
                    existing_range_iris = {safe_get_iri(r) for r in existing.get("range") or []}
                    if short_iri in existing_domain_iris and long_iri in existing_range_iris:
                        continue
                    # Merge into existing property.
                    if short_iri not in existing_domain_iris:
                        existing.setdefault("domain", []).append({
                            "kind": "entity",
                            "name": safe_name_from_iri(short_iri),
                            "iri": short_iri,
                            "python_name": None,
                            "type": "ThingClass",
                        })
                    if long_iri not in existing_range_iris:
                        existing.setdefault("range", []).append({
                            "kind": "entity",
                            "name": safe_name_from_iri(long_iri),
                            "iri": long_iri,
                            "python_name": None,
                            "type": "ThingClass",
                        })
                    continue

                _, entry = create_new_object_property_entry(
                    label=prop_label,
                    description=(
                        f"Inferred relation: {_local_name(short_iri)} "
                        f"has a {suffix} ({_local_name(long_iri)})."
                    ),
                    domain_iri=short_iri,
                    range_iri=long_iri,
                    new_property_base_iri=new_property_base_iri,
                )
                entry.setdefault("annotations", {})["auto_created_via"] = ["stem_inference"]
                obj_props_dict[prop_iri] = entry
                created.append(prop_iri)

    return obj_props_dict, created


# ---------------------------------------------------------------------------
# Geographic-entity inference (Stage 4 post-pass).
#
# Goal: after class minting + relation minting, find classes the LLM left
# parented at owl:Thing in the default namespace that are CLEARLY geographic
# entities (named landforms, named places) and re-home them under the
# appropriate geography class. This catches cases like "Strait of Hormuz"
# and "Kharg Island" where the LLM didn't propose a geography parent
# because the surrounding text discussed them in a non-geographic context
# (shipping, oil exports).
#
# Two independent signal sources (a class triggers if EITHER fires):
#   1. Label / local-name contains a generic landform keyword
#      ("strait", "island", "peninsula", "river", "sea", ...).
#   2. Class is the DOMAIN or RANGE of a "located-in"-style relation
#      pointing to a class already in the geography namespace.
#
# When a match fires:
#   - Find the most-specific geography class to re-parent under (the one
#     whose local name matches the triggering keyword, if any; fall back
#     to a generic root like GeographicEntity / Place / SpatialThing).
#   - Move the class's IRI into the parent's namespace (so "Strait of
#     Hormuz" goes from default:strait_of_hormuz to
#     geography#strait_of_hormuz).
#   - Rewrite every reference to the old IRI in classes_dict (other
#     superclasses), obj_props_dict (domain/range), data_props_dict
#     (domain), and instances_dict (types/direct_types).
#   - Annotate the moved class with `inferred_geographic: true` for audit.
# ---------------------------------------------------------------------------


# Generic landform / place-type vocabulary. Single words only -- multi-word
# checks are done by splitting the candidate's local-name on underscores and
# splitting labels on whitespace. Avoids ambiguous terms like "state"
# (administrative AND non-geographic meaning) and "country" / "region" /
# "province" (the LLM already handles named countries via Stage 2, and these
# tokens appear in many non-geographic contexts).
_LANDFORM_KEYWORDS: frozenset[str] = frozenset({
    "strait", "island", "islands", "peninsula", "mountain", "mountains",
    "river", "sea", "gulf", "bay", "lake", "channel", "ocean", "continent",
    "archipelago", "delta", "cape", "isthmus", "basin", "valley", "plateau",
    "desert", "harbor", "harbour", "fjord", "coast", "coastline", "shore",
    "shoreline", "atoll", "reef", "lagoon", "estuary", "tributary",
})

# Event-shape tokens. If a candidate class's label/local-name contains
# ANY of these alongside a landform keyword, the class is an EVENT named
# after a geographic location, not the location itself. Examples:
# "Strait of Hormuz crisis", "conflict in the Strait of Hormuz",
# "Russia-Ukraine war", "Suez Canal blockage". Re-homing them under
# Strait / Canal / Country would be wrong (they belong under Event in
# Layer G). Skip geographic-inference for these.
_EVENT_STOP_WORDS: frozenset[str] = frozenset({
    "crisis", "closure", "war", "disruption", "shortage", "conflict",
    "incident", "shutdown", "blockage", "attack", "sanction", "sanctions",
    "embargo", "dispute", "agreement", "treaty", "ban", "restriction",
    "restrictions", "escalation", "mobilization", "summit",
})

# Generic geographic root labels we'll look up if no specific landform class
# matches. First hit wins.
_GENERIC_GEO_ROOT_LABELS: tuple[str, ...] = (
    "geographicentity", "geographicfeature", "geographic_entity",
    "geographic feature", "place", "spatialthing", "spatial thing",
    "location", "geographicarea", "geographic area",
)


def _candidate_tokens(class_record: dict, iri: str) -> set[str]:
    """Tokens worth scanning for landform keywords: local-name split on
    underscores, plus each label split on whitespace."""
    tokens: set[str] = set()
    local = _local_name(iri)
    tokens.update(t for t in re.split(r"[_\s]+", local.lower()) if t)
    for label in (class_record.get("labels") or []):
        if isinstance(label, str):
            text = label
        elif isinstance(label, dict):
            text = label.get("value") or ""
        else:
            text = ""
        text = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
        tokens.update(t for t in text.split() if t)
    return tokens


def _rewrite_iri_references(
    old_iri: str,
    new_iri: str,
    new_name: str,
    classes_dict: dict,
    obj_props_dict: dict,
    data_props_dict: dict,
    instances_dict: dict,
) -> None:
    """In-place rewrite of every reference to old_iri across the four
    dicts. Updates superclasses on other classes, domain/range on
    properties, types/direct_types on instances. The class record itself
    is moved from old_iri key to new_iri key by the caller."""

    def _rewrite_entity_ref(ref: Any) -> bool:
        """If ref is a dict with iri==old_iri, mutate it to new_iri and
        return True. Otherwise no-op return False."""
        if isinstance(ref, dict) and ref.get("iri") == old_iri:
            ref["iri"] = new_iri
            if "name" in ref:
                ref["name"] = new_name
            return True
        return False

    # Other classes' superclasses + restrictions.
    for rec in classes_dict.values():
        for supr in rec.get("superclasses") or []:
            _rewrite_entity_ref(supr)
        for eq in rec.get("equivalent_to") or []:
            _rewrite_entity_ref(eq)

    # Object properties' domain + range.
    for prop in obj_props_dict.values():
        for end in ("domain", "range"):
            for ref in prop.get(end) or []:
                _rewrite_entity_ref(ref)

    # Data properties' domain.
    for prop in data_props_dict.values():
        for ref in prop.get("domain") or []:
            _rewrite_entity_ref(ref)

    # Instances' types + direct_types.
    for inst in instances_dict.values():
        for end in ("types", "direct_types"):
            for ref in inst.get(end) or []:
                _rewrite_entity_ref(ref)


def infer_geographic_placement(
    classes_dict: dict,
    obj_props_dict: dict,
    data_props_dict: dict,
    instances_dict: dict,
) -> list[dict]:
    """Stage-4 post-pass that detects geographic-entity classes by their
    LOCAL-NAME / LABEL tokens and re-homes them under the geography
    ontology.

    Mutates all four dicts in place. Returns a list of audit records, one
    per re-homed class, each shaped as:
        {"old_iri": ..., "new_iri": ..., "matched_parent": ...,
         "signal": "landform_keyword:<kw>"}

    A class is considered for re-homing when ALL of:
      - Its current namespace is NOT one of the "real" ontology
        namespaces (so it currently lives in `default_base_iri` /
        the synthesized space).
      - Its current parent IS owl:Thing OR not set.

    From the candidate set, the class is re-homed when:
      - One of its tokens (local-name + labels) is in _LANDFORM_KEYWORDS.
        The matched keyword is then used to look up an existing class
        with that keyword as its local name (e.g. "Strait") inside any
        namespace. First match wins. If no specific match, fall back to
        a generic geographic root (GeographicEntity / Place / ...).

    NOTE: A relation-context signal (`is_part_of` / `within` to a class
    in the geography namespace) was previously used here but produced
    cascading false positives -- the LLM uses those predicates non-
    spatially all the time ("Helium is_part_of Qatar's gas output" was
    re-homing Helium as geographic). The signal has been removed; only
    the landform-keyword signal remains. `obj_props_dict` is kept in the
    function signature so callers don't need to change but is now used
    only by `_rewrite_iri_references` when an IRI moves.
    """
    audit: list[dict] = []

    # Build a {token -> existing_class_iri} index restricted to classes
    # whose local-name IS one of the landform keywords or in
    # _GENERIC_GEO_ROOT_LABELS. We don't want random classes that happen
    # to contain "river" in their label (like "river_basin_management")
    # to be matched as candidate parents.
    parent_by_keyword: dict[str, str] = {}
    generic_geo_iri: str | None = None
    for iri, rec in classes_dict.items():
        local = _local_name(iri).lower()
        # Specific landform match: local name IS a keyword (singular or plural).
        if local in _LANDFORM_KEYWORDS:
            parent_by_keyword.setdefault(local, iri)
            # Also index the singular form if local is plural.
            if local.endswith("s") and local[:-1] in _LANDFORM_KEYWORDS:
                parent_by_keyword.setdefault(local[:-1], iri)
        # Generic geographic root by label / local-name.
        if not generic_geo_iri:
            label_keys = {local.replace("_", "")}
            for lab in (rec.get("labels") or []):
                if isinstance(lab, str):
                    label_keys.add(lab.lower().replace(" ", ""))
            if any(k in _GENERIC_GEO_ROOT_LABELS for k in label_keys):
                generic_geo_iri = iri

    # Iterate candidates and re-home.
    for iri in list(classes_dict.keys()):
        rec = classes_dict.get(iri)
        if rec is None:
            continue
        # Skip classes already in a "real" domain namespace -- only the
        # default-namespace and other-namespace synthesized classes are
        # candidates. We detect "real" by checking if the namespace
        # contains one of the source-ontology hostnames.
        ns = _namespace_of(iri).lower()
        if "geography" in ns or "ontocape" in ns or "intelligence-artifact" in ns:
            continue
        if "w3.org/2006/time" in ns:
            continue
        # Skip if already has a non-Thing parent.
        cur_parent = _first_super_iri(rec)
        if cur_parent and cur_parent != _OWL_THING_IRI:
            continue

        # Try landform-keyword signal first.
        tokens = _candidate_tokens(rec, iri)
        # If the class label looks like an event named after a place
        # ("Strait of Hormuz crisis", "Russia-Ukraine war"), skip geo
        # inference. Layer G concept_grouping will route these to Event.
        if tokens & _EVENT_STOP_WORDS:
            continue
        matched_keyword: str | None = None
        target_parent: str | None = None
        signal: str | None = None
        for tok in tokens:
            if tok in _LANDFORM_KEYWORDS:
                matched_keyword = tok
                # Prefer a specific landform class with this keyword as local name.
                specific = parent_by_keyword.get(tok) or parent_by_keyword.get(
                    tok[:-1] if tok.endswith("s") else tok
                )
                if specific:
                    target_parent = specific
                    signal = f"landform_keyword:{tok}"
                else:
                    target_parent = generic_geo_iri
                    signal = f"landform_keyword:{tok}"
                break

        if target_parent is None:
            continue

        # Compute new IRI in the target parent's namespace, preserving the
        # current local-name slug.
        old_local = _local_name(iri)
        target_ns = _namespace_of(target_parent)
        new_iri = target_ns + old_local
        if new_iri == iri:
            # Same namespace already -- just re-parent in place without IRI move.
            rec["superclasses"] = [{
                "kind": "entity",
                "name": _local_name(target_parent),
                "iri": target_parent,
                "python_name": None,
                "type": "ThingClass",
            }]
            rec.setdefault("annotations", {})["inferred_geographic"] = [True]
            rec.setdefault("annotations", {})["inferred_geographic_signal"] = [signal]
            audit.append({
                "old_iri": iri, "new_iri": iri,
                "matched_parent": target_parent, "signal": signal,
            })
            continue
        if new_iri in classes_dict:
            # Conflict: a class with the target IRI already exists.
            # Re-parent in place without moving IRI (avoid clobbering).
            rec["superclasses"] = [{
                "kind": "entity",
                "name": _local_name(target_parent),
                "iri": target_parent,
                "python_name": None,
                "type": "ThingClass",
            }]
            rec.setdefault("annotations", {})["inferred_geographic"] = [True]
            rec.setdefault("annotations", {})["inferred_geographic_signal"] = [signal]
            audit.append({
                "old_iri": iri, "new_iri": iri,
                "matched_parent": target_parent,
                "signal": signal + " (kept-iri:conflict)",
            })
            continue

        # Move the record to the new IRI.
        new_name = safe_name_from_iri(new_iri)
        rec["iri"] = new_iri
        rec["name"] = new_name
        rec["namespace"] = target_ns
        rec["superclasses"] = [{
            "kind": "entity",
            "name": _local_name(target_parent),
            "iri": target_parent,
            "python_name": None,
            "type": "ThingClass",
        }]
        rec.setdefault("annotations", {})["inferred_geographic"] = [True]
        rec.setdefault("annotations", {})["inferred_geographic_signal"] = [signal]
        del classes_dict[iri]
        classes_dict[new_iri] = rec
        _rewrite_iri_references(
            iri, new_iri, new_name,
            classes_dict, obj_props_dict, data_props_dict, instances_dict,
        )
        audit.append({
            "old_iri": iri, "new_iri": new_iri,
            "matched_parent": target_parent, "signal": signal,
        })

    return audit


# ---------------------------------------------------------------------------
# Layer G: top-level concept grouping (LLM-driven).
#
# After all Stage-4 sub-steps run, many newly-minted classes still sit at
# owl:Thing in the synthesized namespace. They'd be more useful organized
# under a small set of high-level concept classes (Material, Technology
# Concept, Infrastructure, etc.). Those concept names are chosen BY THE LLM
# at runtime via a single `concept_grouping` call -- we don't bake a fixed
# taxonomy into the code.
#
# Two helpers here:
#   - `_collect_orphan_classes` -- pure-Python projector. Builds the
#     {iri, label, description} list the LLM consumes.
#   - `apply_concept_grouping` -- pure-Python consumer. Takes the LLM
#     output (top-level concepts + assignments) and mints concept classes
#     + re-parents orphans. Skips orphans whose LABEL doesn't resolve.
#
# The actual LLM call lives in pipeline_llm.py (`_propose_concept_grouping`).
# ---------------------------------------------------------------------------


def _collect_orphan_classes(
    classes_dict: dict,
    default_base_iri: str,
) -> list[dict]:
    """Return one `{iri, label, description}` per orphan class.

    A class is an orphan when:
      - its IRI lives under `default_base_iri` (the synthesized namespace),
        AND
      - its first superclass is either missing or owl:Thing.
    """
    base = normalize_namespace(default_base_iri)
    out: list[dict] = []
    for iri, rec in classes_dict.items():
        if not iri.startswith(base):
            continue
        parent = _first_super_iri(rec)
        if parent and parent != _OWL_THING_IRI:
            continue
        labels = rec.get("labels") or []
        label = ""
        if labels:
            first = labels[0]
            if isinstance(first, str):
                label = first.strip()
            elif isinstance(first, dict):
                v = first.get("value")
                if isinstance(v, str):
                    label = v.strip()
        if not label:
            label = (rec.get("name") or _local_name(iri)).strip()
        descs = rec.get("descriptions") or []
        description = ""
        if descs:
            first = descs[0]
            if isinstance(first, str):
                description = first.strip()
        out.append({"iri": iri, "label": label, "description": description})
    return out


_DOMAIN_CONCEPTS_NS = "https://veerla-ramrao.ai/ontology/domain-concepts#"
# Domain-concepts classes that anchor TABLE structure, not concepts. They stay
# off the Layer G menu; table_concept_grouping places classes under them.
_NON_CONCEPT_ROOTS = frozenset({"FinancialTable", "FinancialObservation", "TimePeriod", "Dimension"})
# Agent / place kinds from the other core ontologies (FOAF, ORG, geography),
# offered when present so a kind-of-company orphan has somewhere to go.
_AGENT_ROOT_LABELS = ("Organization", "Person", "GeographicFeature")


_OWL_DEPRECATED = "http://www.w3.org/2002/07/owl#deprecated"
# Topics, not types (domain_concepts v2): never offered as a parent.
_TOPIC_ROOT = "ConceptArea"


def _is_deprecated(rec: dict) -> bool:
    values = (rec.get("annotations") or {}).get(_OWL_DEPRECATED) or []
    for v in values if isinstance(values, list) else [values]:
        v = v.get("value") if isinstance(v, dict) else v
        if v is True or str(v).strip().lower() == "true":
            return True
    return False


def concept_root_menu(classes_dict: dict) -> list[dict[str, str]]:
    """The Layer G root menu: [{LABEL, DESCRIPTION}] read from the merged
    ontology, so every label the model may answer with resolves.

    Roots are the domain-concepts TYPE roots: classes directly under owl:Thing,
    or under a class outside domain-concepts (InformationArtifact under
    foaf:Document), minus the table anchors, the ConceptArea topic root and
    deprecated classes; then the agent/place kinds. Empty when the merge has
    no domain-concepts layer; the prompt then falls back to its built-in list.
    """
    def _desc(rec: dict) -> str:
        for key in ("comments", "descriptions"):
            for v in rec.get(key) or []:
                text = v.get("value") if isinstance(v, dict) else v
                if isinstance(text, str) and text.strip():
                    return " ".join(text.split())[:200]
        return ""

    menu: list[dict[str, str]] = []
    seen: set[str] = set()
    for iri, rec in classes_dict.items():
        if not iri.startswith(_DOMAIN_CONCEPTS_NS):
            continue
        label = iri[len(_DOMAIN_CONCEPTS_NS):]
        parent = _first_super_iri(rec)
        if label in _NON_CONCEPT_ROOTS or label == _TOPIC_ROOT or _is_deprecated(rec):
            continue
        if parent and parent != _OWL_THING_IRI and parent.startswith(_DOMAIN_CONCEPTS_NS):
            continue
        menu.append({"LABEL": label, "DESCRIPTION": _desc(rec)})
        seen.add(label.lower())
    if not menu:
        return []
    index = _build_label_to_iri_index(classes_dict)
    for label in _AGENT_ROOT_LABELS:
        iri = index.get(label.lower())
        if iri and label.lower() not in seen:
            menu.append({"LABEL": label, "DESCRIPTION": _desc(classes_dict.get(iri, {}))})
    # DomainConcept last: the prompt calls it the last resort.
    menu.sort(key=lambda r: r["LABEL"] == "DomainConcept")
    return menu


def apply_concept_grouping(
    classes_dict: dict,
    default_base_iri: str,
    llm_result: dict,
    default_parent_iri: str | None = None,
) -> tuple[list[str], list[dict]]:
    """Apply the LLM's `concept_grouping` proposal.

    `llm_result` is expected to have:
      NEW_SUBCONCEPTS:    [{LABEL, DESCRIPTION, PARENT_ROOT}, ...]
                          (TOP_LEVEL_CONCEPTS, the pre-2026-10-24 key, is
                          read the same way; PARENT_ROOT is optional)
      ASSIGNMENTS:        [{CLASS_LABEL, CONCEPT_LABEL}, ...]

    A minted concept is parented at its PARENT_ROOT when that label resolves
    to an existing class, else at `default_parent_iri`.

    Behavior:
      - For each proposed concept, mint a class under `default_base_iri`
        parented at `default_parent_iri` (owl:Thing) -- UNLESS a class
        with that label already exists in `classes_dict` (resolved via
        case-insensitive label/name index). Newly-minted concept classes
        carry `auto_created_via: ['concept_grouping']`.
      - For each assignment, resolve CLASS_LABEL to an orphan IRI via the
        label index and CONCEPT_LABEL to the (newly-minted or existing)
        concept IRI. Re-parent the orphan -- replace its superclasses
        with a single entry pointing at the concept. Add
        `inferred_concept_grouping: ['<CONCEPT_LABEL>']` annotation.
      - Skip assignments where either label fails to resolve.

    Returns (newly_minted_concept_iris, audit_records).
    """
    if not isinstance(llm_result, dict):
        return [], []
    concepts_input = (
        list(llm_result.get("NEW_SUBCONCEPTS") or [])
        + list(llm_result.get("TOP_LEVEL_CONCEPTS") or [])
    )
    assignments_input = llm_result.get("ASSIGNMENTS") or []
    if not concepts_input and not assignments_input:
        return [], []

    new_concept_iris: list[str] = []
    # Map: {lower-case concept LABEL -> concept IRI}.
    concept_by_label: dict[str, str] = {}

    # Build / mint concept classes first so assignments can resolve them.
    initial_label_index = _build_label_to_iri_index(classes_dict)
    for entry in concepts_input:
        if not isinstance(entry, dict):
            continue
        concept_label = normalize_to_string(entry.get("LABEL"))
        if not concept_label:
            continue
        concept_description = normalize_to_string(entry.get("DESCRIPTION"))
        key = concept_label.strip().lower()

        # Reuse an existing class if the label already matches one.
        existing = initial_label_index.get(key)
        if existing:
            concept_by_label[key] = existing
            continue

        # Mint a new concept class, under its root when the root resolves.
        root_label = normalize_to_string(entry.get("PARENT_ROOT"))
        root_iri = (
            initial_label_index.get(root_label.strip().lower()) if root_label else None
        )
        new_iri, new_entry = create_new_class_entry(
            label=concept_label,
            description=concept_description,
            new_class_base_iri=default_base_iri,
            default_parent_iri=root_iri or default_parent_iri,
        )
        # Tag with audit annotation.
        anns = new_entry.setdefault("annotations", {})
        anns["auto_created_via"] = ["concept_grouping"]
        if new_iri not in classes_dict:
            classes_dict[new_iri] = new_entry
            new_concept_iris.append(new_iri)
            concept_by_label[key] = new_iri
        else:
            concept_by_label[key] = new_iri

    # Build fresh label index after concept minting so assignment resolution
    # can find them.
    label_index = _build_label_to_iri_index(classes_dict)

    audit: list[dict] = []
    for entry in assignments_input:
        if not isinstance(entry, dict):
            continue
        class_label = normalize_to_string(entry.get("CLASS_LABEL"))
        concept_label = normalize_to_string(entry.get("CONCEPT_LABEL"))
        if not class_label or not concept_label:
            continue

        # Resolve orphan class via label index. Skip if it's not actually
        # in classes_dict (LLM may have hallucinated labels).
        class_iri = label_index.get(class_label.strip().lower())
        if not class_iri:
            continue
        # Resolve concept via the concept_by_label map first, then fall back
        # to the label index (covers the case where the concept was already
        # an existing class).
        concept_iri = concept_by_label.get(concept_label.strip().lower())
        if not concept_iri:
            concept_iri = label_index.get(concept_label.strip().lower())
        if not concept_iri:
            continue

        # Skip if the candidate is the concept class itself (self-loop).
        if class_iri == concept_iri:
            continue

        rec = classes_dict.get(class_iri)
        if rec is None:
            continue
        # Skip if the class already has a non-Thing parent (e.g. geography
        # pass already re-homed it -- don't disturb).
        cur_parent = _first_super_iri(rec)
        if cur_parent and cur_parent != _OWL_THING_IRI:
            continue
        # Skip if the class is the concept class we just minted (don't
        # re-parent a concept under another concept).
        if class_iri in new_concept_iris:
            continue

        rec["superclasses"] = [{
            "kind": "entity",
            "name": _local_name(concept_iri),
            "iri": concept_iri,
            "python_name": None,
            "type": "ThingClass",
        }]
        rec.setdefault("annotations", {})["inferred_concept_grouping"] = [concept_label]
        audit.append({
            "class_iri": class_iri,
            "concept_iri": concept_iri,
            "concept_label": concept_label,
        })

    return new_concept_iris, audit


# A DOMAIN/RANGE the model refused to commit to: "Organization or
# AppStoreOperator", "SegmentOperatingExpense or SegmentAsset". `match_dedup`
# rule 3a asks the model to GENERALISE relation endpoints; when it cannot find
# one class covering both, it hedges with a disjunction instead. That string
# then reached `_automint_endpoint_class` and was minted verbatim as a CLASS --
# the live DB has 7 of them, each carrying an `auto_created_from_relation`
# annotation that proves the path.
#
# A disjunction is not a class. Split it and resolve the parts instead.
_DISJUNCTION_LABEL_RE = re.compile(
    r"\s+or\s+|\s+and/or\s+|\s*\|\s*|\s+/\s+", re.IGNORECASE
)


def split_disjunction_label(text: str) -> list[str]:
    """Split a hedged endpoint label into its alternatives.

    Returns [] when the label is not a disjunction, so callers can use a
    truthy check as "is this hedged?". Parts are stripped and empties
    dropped; a single surviving part also returns [] (nothing to choose
    between)."""
    if not text or not isinstance(text, str):
        return []
    if not _DISJUNCTION_LABEL_RE.search(text):
        return []
    parts = [p.strip() for p in _DISJUNCTION_LABEL_RE.split(text)]
    parts = [p for p in parts if p]
    return parts if len(parts) >= 2 else []


def _class_depth(iri: str | None, classes_dict: dict, _limit: int = 50) -> int:
    """Length of the superclass chain above `iri`. Used to pick the MORE
    GENERAL of two resolved disjunction alternatives -- which is what
    `match_dedup` rule 3a was asking the model for in the first place."""
    depth = 0
    seen: set[str] = set()
    cur = iri
    while cur and cur not in seen and depth < _limit:
        seen.add(cur)
        cur = _first_super_iri(classes_dict.get(cur, {}))
        if cur:
            depth += 1
    return depth


def _is_garbage_endpoint(text: str) -> bool:
    """An endpoint label too long to be a class name (probably a sentence)
    or containing newlines is treated as garbage -- skip the relation.

    Also rejects a still-unsplit disjunction as a backstop: callers should
    have resolved it via `split_disjunction_label` first, so reaching here
    with one means no alternative resolved and minting it verbatim would
    put another `X or Y` pseudo-class into the ontology."""
    if not text:
        return True
    if "\n" in text or "\r" in text:
        return True
    if len(text) > _MAX_AUTOMINT_LABEL_LEN:
        return True
    if split_disjunction_label(text):
        return True
    if looks_like_iri(text) or _never_a_class(text):
        return True
    return False


def _is_open_endpoint(value: Any) -> bool:
    """A relation endpoint the model left as NONE: no restriction on that side."""
    from backend.app.services.class_junk_filter import non_class_reason

    return non_class_reason(normalize_to_string(value)) == "placeholder"


def _never_a_class(label: Any) -> bool:
    """A value, placeholder or bare verb (`6.5`, `NONE`, `Lowers`). Imported
    here because class_junk_filter only imports this module inside a function."""
    from backend.app.services.class_junk_filter import non_class_reason

    return non_class_reason(label) is not None


def looks_like_iri(text: Any) -> bool:
    """An identifier, not a name: a raw IRI or its slugged form.

    Reaching an auto-mint with one means the referenced class is not in the
    (pruned) ontology; minting it verbatim produced classes named
    "http_purl_org_net_ocre_ocre_owl_ocre400015" -- 38 in one DeepSeek run,
    1 in a Qwen run (2026-10-14). Never a legitimate new class name.
    """
    t = str(text or "").strip().lower()
    return "://" in t or t.startswith(("http_", "https_", "urn:"))


def _automint_endpoint_class(
    label: str,
    classes_dict: dict,
    rel_label: str,
    rel_description: str,
    inferred_parent_iri: str | None,
    default_parent_iri: str | None,
    new_class_base_iri: str,
    created_iris: list[str],
) -> str:
    """Mint a new class for an unresolved relation endpoint. Uses the
    inferred parent (from the other endpoint) when available, else
    default_parent_iri. Returns the new class's IRI and appends it to
    `created_iris`.

    Caller is responsible for having already done the fuzzy-dedup lookup
    (label_index / token_index). This helper is the "create" half of
    "look up or create."
    """
    parent_iri = inferred_parent_iri or default_parent_iri
    # Geographic-parent safety guard: if the OTHER endpoint's parent is in
    # the geography namespace but this label has no landform signal, the
    # inherited parent is almost certainly wrong (e.g. 'Subsidy' inheriting
    # 'Country' from 'Iran'). Fall back to default parent + default ns.
    if not _is_safe_geo_parent_for(label, parent_iri):
        parent_iri = default_parent_iri
    base = _derive_namespace_from_parent_iri(parent_iri, new_class_base_iri)
    new_iri, entry = create_new_class_entry(
        label=label,
        description=(
            f"Auto-created from relation '{rel_label}'"
            + (f" ({rel_description})" if rel_description else "")
        ),
        new_class_base_iri=base,
        default_parent_iri=parent_iri,
    )
    entry.setdefault("annotations", {})["auto_created_from_relation"] = [rel_label]
    if new_iri not in classes_dict:
        classes_dict[new_iri] = entry
        created_iris.append(new_iri)
    return new_iri


def add_new_relations_from_match_results(
    loaded_ontology: dict,
    match_results: dict,
    new_property_base_iri: str,
    default_parent_iri: str | None = None,
    new_class_base_iri: str | None = None,
    inplace: bool = False,
) -> tuple[dict, list[str], list[dict], list[str]]:
    """Add LLM-proposed object properties from `MATCH NOT FOUND RELATIONS`
    into object_properties_dict. Each entry is expected to look like:

        {
            "LABEL": "treats",
            "DESCRIPTION": "A Drug treats a Disease.",
            "DOMAIN": "Drug",
            "RANGE": "Disease"
        }

    Resolution order for DOMAIN/RANGE:
      1. If the value is already a known class IRI (key of classes_dict),
         use it directly.
      2. Look it up case-insensitively in the label/name index.
      3. Try the fuzzy lookup (tokenized + substring + same-parent).
      4. AUTO-MINT a new class for the unresolved endpoint:
         - Inherit the OTHER endpoint's parent if it has a non-owl:Thing
           parent (so 'Washington' next to 'Kharg Island' parented at
           GeographicEntity also lands under GeographicEntity, in the same
           namespace).
         - Otherwise use default_parent_iri / default namespace.
         - Annotate with `auto_created_from_relation: [<rel_label>]`.
      5. Skip the relation only if the endpoint is genuinely garbage
         (empty, >80 chars, or contains newlines).

    IMPORTANT: call this AFTER `add_new_classes_from_match_not_found` so
    classes proposed by the same LLM run are already in classes_dict.

    Returns:
      (extended_ontology, created_property_iris, skipped_relations,
       auto_minted_class_iris)
    """
    result = loaded_ontology if inplace else deepcopy(loaded_ontology)
    classes_dict = result.setdefault("classes_dict", {})
    obj_props_dict = result.setdefault("object_properties_dict", {})

    created_props: list[str] = []
    auto_minted_classes: list[str] = []
    skipped: list[dict] = []
    reused_existing = 0
    base_iri = new_class_base_iri or new_property_base_iri

    # Build a case-insensitive label index over EXISTING object_properties
    # so the LLM's free-text labels ("holds" / "hasMember" / "knows") get
    # routed to the canonical FOAF/ORG predicates already in the merge,
    # rather than minting merged#holds when org:holds already exists.
    existing_pred_label_index: dict[str, str] = {}
    for prop_iri, prop_data in obj_props_dict.items():
        if not isinstance(prop_data, dict):
            continue
        labels = prop_data.get("labels") or []
        for lab in labels:
            if isinstance(lab, str) and lab.strip():
                existing_pred_label_index.setdefault(lab.strip().lower(), prop_iri)
            elif isinstance(lab, dict):
                v = lab.get("value")
                if isinstance(v, str) and v.strip():
                    existing_pred_label_index.setdefault(v.strip().lower(), prop_iri)
        name = prop_data.get("name")
        if isinstance(name, str) and name.strip():
            existing_pred_label_index.setdefault(name.strip().lower(), prop_iri)
        # Also index the IRI's local-name (the tail after `#` or final `/`)
        # so labels like "hasPost" route to org#hasPost even when the
        # explicit label field is missing.
        tail = prop_iri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]
        if tail:
            existing_pred_label_index.setdefault(tail.strip().lower(), prop_iri)

    idx = _ClassIndexes(classes_dict)

    def _try_resolve(value: Any) -> tuple[str | None, str | None, str | None]:
        """Return (resolved_iri, normalized_text, reason_if_unresolved).
        Uses both the exact label index and the fuzzy token-based lookup."""
        text = normalize_to_string(value)
        if not text:
            return None, text, "empty"
        if text in classes_dict:
            return text, text, None
        label_index = idx.label
        hit = label_index.get(text.lower())
        if hit:
            return hit, text, None
        token_index = idx.token
        hit = _fuzzy_lookup_class(text, None, classes_dict, label_index, token_index, idx.postings)
        if hit:
            return hit, text, None
        # Hedged endpoint ("Organization or AppStoreOperator"): resolve the
        # alternatives rather than minting the whole string as a class.
        alternatives = split_disjunction_label(text)
        if alternatives:
            resolved = []
            for part in alternatives:
                part_iri, _, _ = _try_resolve_simple(part)
                if part_iri:
                    resolved.append(part_iri)
            if len(resolved) == 1:
                return resolved[0], text, None
            if len(resolved) > 1:
                # Both sides are real classes but the model would not choose.
                # Take the MORE GENERAL one -- that is exactly the
                # generalisation `match_dedup` rule 3a asks for, and it keeps
                # the relation reusable instead of pinned to one narrow end.
                return (
                    min(resolved, key=lambda i: _class_depth(i, classes_dict)),
                    text,
                    None,
                )
            # Nothing resolved -> fall through unresolved. `_is_garbage_endpoint`
            # then skips the relation rather than minting "X or Y" as a class.
        return None, text, f"could not resolve '{text}' to a class IRI"

    def _try_resolve_simple(text: str) -> tuple[str | None, str | None, str | None]:
        """`_try_resolve` without the disjunction branch -- used to resolve the
        individual alternatives of a disjunction without recursing."""
        if not text:
            return None, text, "empty"
        if text in classes_dict:
            return text, text, None
        label_index = idx.label
        hit = label_index.get(text.lower())
        if hit:
            return hit, text, None
        token_index = idx.token
        hit = _fuzzy_lookup_class(text, None, classes_dict, label_index, token_index, idx.postings)
        if hit:
            return hit, text, None
        return None, text, f"could not resolve '{text}' to a class IRI"

    for item in match_results.get("MATCH NOT FOUND RELATIONS", []):
        if not isinstance(item, dict):
            continue
        label = normalize_to_string(item.get("LABEL"))
        description = normalize_to_string(item.get("DESCRIPTION"))
        if not label:
            skipped.append({"relation": item, "reason": "missing LABEL"})
            continue

        # Step 0: if `label` is already an existing predicate IRI (from
        # the upstream canonical-label coercion) OR matches an existing
        # predicate by label/name/local-name, REUSE that predicate
        # instead of minting a new one. This prevents the merged#holds
        # vs org#holds explosion the user observed.
        existing_iri: str | None = None
        if label in obj_props_dict:
            existing_iri = label
        else:
            existing_iri = existing_pred_label_index.get(label.lower())
        if existing_iri:
            # Best-effort: augment the existing predicate's domain/range
            # if the LLM's relation resolved to known classes that weren't
            # already listed. Never overwrite existing endpoint metadata.
            d_iri = None if _is_open_endpoint(item.get("DOMAIN")) else _try_resolve(item.get("DOMAIN"))[0]
            r_iri = None if _is_open_endpoint(item.get("RANGE")) else _try_resolve(item.get("RANGE"))[0]
            existing_entry = obj_props_dict[existing_iri]
            for end_key, end_iri in (("domain", d_iri), ("range", r_iri)):
                if not end_iri:
                    continue
                current = existing_entry.setdefault(end_key, [])
                if not any(safe_get_iri(e) == end_iri for e in current):
                    current.append({"iri": end_iri, "name": end_iri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]})
            reused_existing += 1
            continue

        # NONE means "any class": the predicate is real (Material causes NONE),
        # it just has no restriction on that side, so nothing gets minted.
        d_open = _is_open_endpoint(item.get("DOMAIN"))
        r_open = _is_open_endpoint(item.get("RANGE"))
        d_iri, d_text = (None, None) if d_open else _try_resolve(item.get("DOMAIN"))[:2]
        r_iri, r_text = (None, None) if r_open else _try_resolve(item.get("RANGE"))[:2]

        # If RANGE is unresolved but DOMAIN resolved, infer parent from DOMAIN
        # (and vice versa) so auto-minted endpoint inherits the right ontology.
        d_parent = _first_super_iri(classes_dict.get(d_iri, {})) if d_iri else None
        r_parent = _first_super_iri(classes_dict.get(r_iri, {})) if r_iri else None

        if d_iri is None and not d_open:
            if _is_garbage_endpoint(d_text):
                _why = (
                    "unresolvable disjunction"
                    if split_disjunction_label(d_text or "")
                    else "garbage"
                )
                skipped.append({"relation": item, "reason": f"DOMAIN {_why}: '{d_text}'"})
                continue
            d_iri = _automint_endpoint_class(
                label=d_text,
                classes_dict=classes_dict,
                rel_label=label,
                rel_description=description,
                inferred_parent_iri=r_parent,
                default_parent_iri=default_parent_iri,
                new_class_base_iri=base_iri,
                created_iris=auto_minted_classes,
            )
            idx.added(d_iri)

        if r_iri is None and not r_open:
            if _is_garbage_endpoint(r_text):
                _why = (
                    "unresolvable disjunction"
                    if split_disjunction_label(r_text or "")
                    else "garbage"
                )
                skipped.append({"relation": item, "reason": f"RANGE {_why}: '{r_text}'"})
                continue
            r_iri = _automint_endpoint_class(
                label=r_text,
                classes_dict=classes_dict,
                rel_label=label,
                rel_description=description,
                inferred_parent_iri=d_parent or _first_super_iri(classes_dict.get(d_iri, {})),
                default_parent_iri=default_parent_iri,
                new_class_base_iri=base_iri,
                created_iris=auto_minted_classes,
            )
            idx.added(r_iri)

        new_iri, entry = create_new_object_property_entry(
            label=label,
            description=description,
            domain_iri=d_iri,
            range_iri=r_iri,
            new_property_base_iri=new_property_base_iri,
        )
        if new_iri in obj_props_dict:
            existing = obj_props_dict[new_iri]
            for end in ("domain", "range"):
                seen = {safe_get_iri(d) for d in existing.get(end, [])}
                for d in entry.get(end, []):
                    if safe_get_iri(d) not in seen:
                        existing.setdefault(end, []).append(d)
            continue
        obj_props_dict[new_iri] = entry
        created_props.append(new_iri)

    if reused_existing:
        print(
            f"[relations] reused {reused_existing} existing predicate(s) "
            f"(skipped minting duplicate merged# entries for canonical "
            f"FOAF/ORG relations)"
        )
    return result, created_props, skipped, auto_minted_classes


# ============================================================
# FULL PIPELINE
# ============================================================

def prune_and_extend_loaded_ontology(
    loaded_ontology: dict,
    match_results: dict,
    max_hops: int,
    new_class_base_iri: str,
    default_parent_iri: str | None = None
) -> dict:
    """
    Full pipeline that expects loaded_ontology with keys:
      - classes_dict
      - object_properties_dict
      - data_properties_dict
      - instances_dict

    Returns:
    {
      "pruned_and_extended_ontology": ...,
      "detected_class_iris": [...],
      "kept_class_iris": [...],
      "created_class_iris": [...]
    }
    """
    validate_loaded_ontology_dict(loaded_ontology)

    classes_dict = loaded_ontology["classes_dict"]
    object_properties_dict = loaded_ontology["object_properties_dict"]
    data_properties_dict = loaded_ontology["data_properties_dict"]
    instances_dict = loaded_ontology["instances_dict"]

    detected_class_iris = extract_detected_iris(match_results)

    keep_class_iris = collect_related_class_iris(
        classes_dict=classes_dict,
        detected_class_iris=detected_class_iris,
        max_hops=max_hops
    )

    pruned_ontology = {
        "classes_dict": prune_classes_dict(classes_dict, keep_class_iris),
        "object_properties_dict": prune_object_properties_dict(object_properties_dict, keep_class_iris),
        "data_properties_dict": prune_data_properties_dict(data_properties_dict, keep_class_iris),
        "instances_dict": prune_instances_dict(instances_dict, keep_class_iris),
    }

    extended_ontology, created_class_iris = add_new_classes_from_match_not_found(
        loaded_ontology=pruned_ontology,
        match_results=match_results,
        new_class_base_iri=new_class_base_iri,
        default_parent_iri=default_parent_iri
    )

    return {
        "pruned_and_extended_ontology": extended_ontology,
        "detected_class_iris": detected_class_iris,
        "kept_class_iris": sorted(keep_class_iris),
        "created_class_iris": created_class_iris,
    }


# ============================================================
# OPTIONAL FILE HELPERS
# ============================================================

def load_json(path: str | Path) -> dict:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(data: dict, path: str | Path):
    path = Path(path)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


