"""Whether this machine can do the run, decided before anything starts: memory,
disk space and the source folder, against what the run needs.

Costs and the GPU are shown by their own lines in the plan. Figures that come
from the container (cgroup) are used when it has a limit; otherwise the host's.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.app.ingestion import machine
from backend.app.ingestion.rules import KEEP

MB = 1024 * 1024
RESERVE_MB = 600  # on a machine, never planned for: the system and other programs need it
CONTAINER_RESERVE_MB = 100  # in a container only the run lives; its file cache is dropped before a kill

# Peak memory of an ontology build, fitted on saved runs of this project
# (scripts/tpm_check.py uses the same figures): items per 1,000 corpus tokens,
# and memory per item at the peak.
BUILD_ITEMS_PER_1K_TOKENS = {"classes": 11.9, "instances": 32.2, "relations": 13.5}
BUILD_PEAK_KB_PER_ITEM = 4.4
BUILD_BASE_MB = 120
# What a run needs beyond the build: the supervising program and one step,
# about 130 MB each once loaded (measured 2026-12-21), and one batch of
# documents with its chunks and embeddings (inferred, generous).
STEP_BASE_MB = 450


@dataclass
class Readiness:
    lines: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)  # each one stops the run before it starts
    warnings: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if self.blocked:
            return f"BLOCKED ({len(self.blocked)})"
        return f"READY, {len(self.warnings)} warning(s)" if self.warnings else "READY"


def build_peak_mb(tokens: int) -> int:
    k = tokens / 1000
    return int(BUILD_BASE_MB + sum(rate * k for rate in BUILD_ITEMS_PER_1K_TOKENS.values()) * BUILD_PEAK_KB_PER_ITEM
               / 1024)


def check(plan: dict[str, Any], config: dict[str, Any], *, run_dir: Path, cache_dir: Path,
          group: machine.Container | None | bool = True, host: tuple[int, int] | None | bool = True,
          disk: Any = shutil.disk_usage) -> Readiness:
    """`group`, `host` and `disk` are read from this machine unless tests give them."""
    r = Readiness()
    group = machine.container() if group is True else group
    host = machine.host_memory() if host is True else host
    _machine(r, group, host, plan)
    _source(r, plan)
    _disk(r, plan, config, run_dir, cache_dir, disk)
    _settings(r, config)
    return r


def _machine(r: Readiness, group: machine.Container | None, host: tuple[int, int] | None,
             plan: dict[str, Any]) -> None:
    cpus = machine.cpus(group)
    if group is not None and group.memory_limit:
        free = (group.memory_limit - (group.memory_used or 0)) // MB
        total, where, reserve = group.memory_limit // MB, "container limit", CONTAINER_RESERVE_MB
        if host:  # a container can have a limit larger than the host has free
            free = min(free, host[0] // MB)
    elif host:
        free, total, where, reserve = host[0] // MB, host[1] // MB, "this machine", RESERVE_MB
    else:
        r.lines.append(f"Machine     {cpus:g} CPUs; memory cannot be read here")
        r.warnings.append("Memory could not be read; check it before a large run.")
        return
    r.lines.append(f"Machine     {cpus:g} CPUs, {total:,} MB ({where}), {free:,} MB free")
    usable = max(0, free - reserve)
    tokens = int((plan.get("figures") or {}).get("tokens_high") or 0)
    need = STEP_BASE_MB + (build_peak_mb(tokens) if plan.get("ontology_mode") != KEEP and tokens else 0)
    what = "ontology build and loading" if plan.get("ontology_mode") != KEEP else "loading"
    if need > usable:
        r.lines.append(f"Memory      {what} needs about {need:,} MB, {usable:,} MB usable    DOES NOT FIT")
        r.blocked.append(f"Memory: the run needs about {need:,} MB and {usable:,} MB can be used "
                         f"({reserve} MB are kept free). Close other programs, give the container more "
                         "memory, or choose a subset of the documents.")
    elif need > 0.8 * usable:
        r.lines.append(f"Memory      {what} needs about {need:,} MB, {usable:,} MB usable    TIGHT")
        r.warnings.append("Memory is tight: close other programs before the run.")
    else:
        r.lines.append(f"Memory      {what} needs about {need:,} MB, {usable:,} MB usable    FITS")


def _source(r: Readiness, plan: dict[str, Any]) -> None:
    figures, sample = plan.get("figures") or {}, plan.get("sample") or {}
    if not plan.get("documents"):
        return
    not_used = [f"{figures[k]} {label}" for k, label in (("unsupported", "unsupported"), ("unreadable", "unreadable"),
                                                         ("outside", "outside the approved folders")) if figures.get(k)]
    r.lines.append(f"Source      {figures.get('documents', 0)} documents readable"
                   + (f"; not used: {', '.join(not_used)}" if not_used else ""))
    if sample:
        how = "all read" if sample.get("all") else f"sample of {sample['files']} of {sample['of']}"
        r.lines.append(f"            {how}: {sample['mb_per_second']} MB/s, {sample['pages_per_second']} pages/s")
        if not sample.get("all") and any((m or 0) > 50 for m in (sample.get("margin_percent") or {}).values()):
            r.warnings.append("The token estimate is uncertain by more than half: the documents differ a lot.")


def _disk(r: Readiness, plan: dict[str, Any], config: dict[str, Any], run_dir: Path, cache_dir: Path,
          disk: Any) -> None:
    """Destinations on the same drive are added together."""
    reserve = int((config.get("ingestion") or {}).get("min_free_disk_mb", 500)) * 10**6
    tokens = int((plan.get("figures") or {}).get("tokens_high") or 0)
    needs = {"run folder": 20 * 10**6 + tokens * 2, "cache": tokens * 4}  # logs and replies; summaries and tables
    drives: dict[Any, dict[str, Any]] = {}
    for name, path in (("run folder", run_dir), ("cache", cache_dir)):
        existing = next((p for p in [path, *path.parents] if p.exists()), path)
        try:
            device, free = os.stat(existing).st_dev, disk(existing).free
        except OSError:
            r.warnings.append(f"The free space for the {name} ({path}) cannot be read.")
            continue
        d = drives.setdefault(device, {"names": [], "need": 0, "free": free})
        d["names"].append(name)
        d["need"] += needs[name]
    for d in drives.values():
        what = " and ".join(d["names"])
        need = d["need"] + reserve
        verdict = "OK" if d["free"] >= need else "BLOCKED"
        r.lines.append(f"Disk        {what}: {d['free'] / 1e9:.1f} GB free, needs {need / 1e9:.1f} GB   {verdict}")
        if verdict == "BLOCKED":
            r.blocked.append(f"Disk: the {what} need {need / 1e9:.1f} GB with the {reserve / 1e6:.0f} MB reserve, and "
                             f"{d['free'] / 1e9:.1f} GB are free. Free some space or choose a subset.")
    if plan.get("copy_database"):
        r.lines.append("            the database's working copy needs as much room as the database itself, on its "
                       "server's disk (not checked here)")


def _settings(r: Readiness, config: dict[str, Any]) -> None:
    c = config.get("concurrency") or {}
    chunking = config.get("chunking") or {}
    shown = ", ".join(f"{k} {c[k]}" for k in ("summarization", "class_proposal", "entity_extraction") if k in c)
    r.lines.append(f"Settings    requests at a time: {shown or 'defaults'}; documents loaded "
                   f"{chunking.get('register_batch_text_mb', 64)} MB of text at a time")


def lines(r: Readiness) -> list[str]:
    head = f"\nReadiness{'':<40}{r.verdict}"
    return [head, *(f"  {line}" for line in r.lines), *(f"  To fix: {b}" for b in r.blocked),
            *(f"  Note: {w}" for w in r.warnings)]
