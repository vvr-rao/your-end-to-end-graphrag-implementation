"""Run messages as the web app shows them.

The engine writes its messages for `cli ingest` in a terminal: they name commands
(`ingest approve <id>`), flags (--apply-edits) and folders inside the container
(/app/...). The web app has buttons for each of these and cannot open a
container's folder, so its API passes every run message through `for_ui`, which
names the button instead. The terminal keeps the original wording.
"""
from __future__ import annotations

import re
from typing import Any

# Order matters: the longer forms first.
_COMMANDS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(continue|go on)?\s*with `ingest resume [^`]*--accept-folder[^`]*`", re.I),
     r"\1 with the Resume button (it asks you to accept the changed folder)"),
    (re.compile(r"`ingest approve [^`]*--gpu-hours[^`]*`", re.I), "the Approve button"),
    (re.compile(r"`ingest approve[^`]*`", re.I), "the Approve button"),
    (re.compile(r"`ingest resume[^`]*`", re.I), "the Resume button"),
    (re.compile(r"`ingest cancel[^`]*`", re.I), "the Cancel button"),
    (re.compile(r"`ingest status[^`]*`", re.I), "the run page"),
    (re.compile(r"`ingest rollback[^`]*`", re.I), "the Roll back button"),
    (re.compile(r"\(--gpu-hours to change the longest time\)", re.I), "(the longest time can be changed there)"),
    (re.compile(r"(approve again )?with --apply-edits", re.I), r"\1with \"Check and apply my changes\" ticked"),
    (re.compile(r"add --apply-edits", re.I), "tick \"Check and apply my changes\" when you approve"),
    (re.compile(r"used with --apply-edits", re.I), "used when \"Check and apply my changes\" is ticked"),
    (re.compile(r"--apply-edits", re.I), "\"Check and apply my changes\""),
    (re.compile(r"--start-anyway", re.I), "\"Start anyway\""),
]
# Files and folders inside the container. The web app shows them on its own pages.
_PATHS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"on the run's page in the browser", re.I), "on this page"),
    (re.compile(r" \(also in /[^)]*classes\.md\)"), ""),
    (re.compile(r"Open (?:/[^\s`'\"]+/)?merged\.owl in Protégé", re.I),
     "Download merged.owl on this page, open it in Protégé"),
    (re.compile(r"in (?:/[^\s`'\"]+/)?table-metadata/?(?=[:\s.,])", re.I), "on this page"),
    (re.compile(r"in (?:/[^\s`'\"]+/)?selection\.json", re.I), "on this page"),
    (re.compile(r"(?<![\w.])/(?:app|data|var|tmp|home)/[^\s`'\",;)]+"), "(a folder of the ingestion service)"),
]


def for_ui(text: Any) -> Any:
    """The same message, with buttons named in place of commands and container paths."""
    if not isinstance(text, str) or not text:
        return text
    out = text
    for pattern, words in (*_COMMANDS, *_PATHS):
        out = pattern.sub(words, out)
    return re.sub(r"  +", " ", out)


def problem_for_ui(problem: Any) -> Any:
    if not isinstance(problem, dict):
        return problem
    return {k: (for_ui(v) if k in ("message", "detail") else v) for k, v in problem.items()}


def result_for_ui(result: Any) -> Any:
    if not isinstance(result, dict):
        return result
    return {k: (for_ui(v) if isinstance(v, str) else v) for k, v in result.items()}
