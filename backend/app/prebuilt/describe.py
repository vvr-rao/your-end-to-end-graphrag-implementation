"""Fresh descriptions for the classes a prebuilt ontology keeps, and the one
request before them that finds synonyms among those classes.

Each description is written from the class's name and its parent's name only,
in general terms: the model never sees a passage of the documents, so the text
cannot be taken from them. Task `class_definition_writer` (models.yaml).
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from backend.app.helpers.ontology_pruning import extract_json_from_output

TASK = "class_definition_writer"
BATCH = 40

SYSTEM = (
    "You write short, general definitions for classes of a financial-reporting ontology. "
    "For each class you get only its name and its parent class's name. Write one or two plain sentences "
    "that say what the class is, in general terms, in your own words. Do not name any company, person, "
    "product, place or year. Do not quote accounting standards or taxonomies. Write in English. "
    'Answer with one JSON object: {"results": [{"id": "<the id given>", "description": "<text>"}, ...]} '
    "with one entry per class, in the order given."
)


def user_prompt(batch: list[dict[str, str]], avoid: dict[str, str] | None = None) -> str:
    lines = []
    for x in batch:
        line = f'- id: {x["id"]} | class: {x["label"]} | parent: {x.get("parent") or "none"}'
        if avoid and x["id"] in avoid:
            line += f' | the previous text was refused ({avoid[x["id"]]}): write a different one'
        lines.append(line)
    return "Classes:\n" + "\n".join(lines)


async def write(router: Any, items: list[dict[str, str]], avoid: dict[str, str] | None = None,
                concurrency: int = 1) -> dict[str, str]:
    """{id: description} for items [{id, label, parent}]; an item the model
    skipped is missing from the result."""
    from backend.app.services import rate_gate

    sem = asyncio.Semaphore(rate_gate.at_once(max(1, concurrency)))  # the plan; each model's gate decides
    out: dict[str, str] = {}

    async def one(batch: list[dict[str, str]]) -> None:
        async with sem:
            res = await router.chat(TASK, system=SYSTEM, user=user_prompt(batch, avoid))
        try:
            data = extract_json_from_output(res.text or "")
        except (ValueError, json.JSONDecodeError):
            return
        wanted = {x["id"] for x in batch}
        for r in (data or {}).get("results") or []:
            if isinstance(r, dict) and r.get("id") in wanted and isinstance(r.get("description"), str):
                out[r["id"]] = " ".join(r["description"].split())

    await asyncio.gather(*(one(items[i:i + BATCH]) for i in range(0, len(items), BATCH)))
    return out


SYNONYMS = (
    "You are given the classes of a financial-reporting ontology, each with its parent class. Find the groups "
    "of classes that are the SAME concept under different names, so that a filing could use either name for "
    "exactly the same thing (audit firm / accounting firm). Do not group a class with a narrower or broader "
    "one (lease / short-term lease), an asset with a liability, an amount with the event or process that "
    "causes it, a balance with an expense, or two items a financial statement reports separately. When in "
    "doubt, leave them apart. Most classes have no synonym. "
    'Answer with one JSON object: {"groups": [[<number>, <number>], ...]}, and {"groups": []} when there are none.'
)


def synonyms_prompt(items: list[dict[str, str]]) -> str:
    return "Classes:\n" + "\n".join(
        f'{n}. {x["label"]} | parent: {x.get("parent") or "none"}' for n, x in enumerate(items, 1))


async def synonyms(router: Any, items: list[dict[str, str]]) -> list[list[str]] | None:
    """Groups of ids that name the same concept: one request over the whole list.
    None when the reply could not be read."""
    if len(items) < 2:
        return []
    res = await router.chat(TASK, system=SYNONYMS, user=synonyms_prompt(items))
    try:
        found = (extract_json_from_output(res.text or "") or {}).get("groups")
    except (ValueError, json.JSONDecodeError, AttributeError):
        return None
    if not isinstance(found, list):
        return None
    out, used = [], set()
    for g in found:
        ids = [n for n in dict.fromkeys(g if isinstance(g, list) else [])
               if isinstance(n, int) and 1 <= n <= len(items) and n not in used]
        if len(ids) > 1:
            used.update(ids)
            out.append([items[n - 1]["id"] for n in ids])
    return out
