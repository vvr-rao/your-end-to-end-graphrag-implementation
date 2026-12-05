"""Links for `A (B)`: two entities written together, with no relationship between them.

Brackets do not say HOW two things relate (a brand's ingredient, a place's
country, a synonym, an aside), so they never merge names (see
`db_entity_extract._short_form_supported`). They do say the text wrote the two
together. When nothing else links the pair, that becomes a `graphrag#relatedTo`
edge reading `A written together with B`; the text's own `A (B)` is its evidence.
The phrase holds no names: names in it made the edge match any question that
named either entity, ahead of relationships that answer it.

* A's name must end right at the bracket and B must be its whole content.
* Both must be entities of the same chunk, each under one unambiguous name.
* ANY other relationship between the two, either direction, takes precedence:
  no bracket link is written, and one stored earlier is removed.
* The link is never read as identity.

Pure functions, no DB, no LLM, nothing about a dataset.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Any

FOUND_BY = "bracket_pair"
RELATION = "written together with"
_MAX_NAME_WORDS = 10
_MAX_EVIDENCE = 300
_BRACKET_RE = re.compile(r"\(([^()\n]{2,80})\)")
_MARKDOWN_RE = re.compile(r"[*`]+")


@dataclass(frozen=True)
class BracketPair:
    subject: Hashable      # A
    object: Hashable       # B
    written: str           # `A (B)` as the text has it
    evidence: str


def name_index(entities: Iterable[tuple[Hashable, Iterable[str]]],
               normalize: Callable[[str], str]) -> dict[str, Hashable]:
    """normalised name -> entity. A name two entities share names neither."""
    out: dict[str, Hashable] = {}
    shared: set[str] = set()
    for key, names in entities:
        for n in {normalize(x or "") for x in names} - {""}:
            if n in out and out[n] != key:
                shared.add(n)
            out[n] = key
    return {n: k for n, k in out.items() if n not in shared}


def find_pairs(text: str, index: dict[str, Hashable], normalize: Callable[[str], str]) -> list[BracketPair]:
    """Each pair of different entities the text writes as `A (B)`, once."""
    out: list[BracketPair] = []
    seen: set[frozenset] = set()
    clean = _MARKDOWN_RE.sub("", text or "")
    for m in _BRACKET_RE.finditer(clean):
        b = index.get(normalize(m.group(1)))
        if b is None:
            continue
        start = clean.rfind("\n", 0, m.start()) + 1
        words = clean[start:m.start()].split()
        a, a_text = None, ""
        for k in range(min(_MAX_NAME_WORDS, len(words)), 0, -1):     # the fullest name
            if not normalize(words[-k]) or words[-k].startswith("("):
                continue                       # a dash, or an earlier bracket, is not the name
            run = " ".join(words[-k:])
            norm = normalize(run)
            # a comma or colon before the bracket, or a break inside the run, ends the name
            if norm in index and not re.search(r"[;:!?]\s|[,;:!?]$", run):
                a, a_text = index[norm], run
                break
        if a is None or a == b or frozenset((a, b)) in seen:
            continue
        seen.add(frozenset((a, b)))
        a_text = a_text.strip(" [\"'")
        end = clean.find("\n", m.end())
        line = clean[start:end if end >= 0 else len(clean)].strip()
        if len(line) > _MAX_EVIDENCE:
            at = max(0, m.start() - start - _MAX_EVIDENCE // 2)
            line = line[at:at + _MAX_EVIDENCE].strip()
        out.append(BracketPair(a, b, f"{a_text} ({m.group(1).strip()})", line))
    return out


def claims(resolved: Iterable[tuple[Any, Any, Any, Any, BracketPair]], predicate_iri: str,
           linked: set[frozenset[str]]) -> list[tuple[Any, Any, Any, Any, dict[str, Any]]]:
    """Relationship claims for the pairs nothing in ``linked`` joins.

    `resolved` is [(chunk_id, doc_id, subject_id, object_id, pair)]. `B (A)`
    supports the same link as `A (B)`: the first direction seen is kept."""
    first: dict[frozenset[str], tuple[Any, Any, BracketPair]] = {}
    out = []
    for chunk_id, doc_id, sid, oid, pair in resolved:
        key = frozenset((str(sid), str(oid)))
        if sid is None or oid is None or len(key) < 2 or key in linked:
            continue
        s, o, p = first.setdefault(key, (sid, oid, pair))
        out.append((chunk_id, doc_id, s, o, {
            "predicate_iri": predicate_iri, "relation": RELATION, "evidence": p.evidence,
            "confidence": 0.5, "found_by": FOUND_BY}))
    return out
