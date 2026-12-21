"""What this machine, or the container it runs in, allows: memory, CPUs and the
signs that memory ran out.

A container is limited by its control group, not by the host: a 2 GB container
on a 16 GB host has 2 GB. Limits are read from cgroup v2, then cgroup v1; on a
host with neither (macOS, Windows, a plain Linux shell) the host figures apply.
Every reader takes its folders as arguments, so tests can build fake ones.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

CGROUP = Path("/sys/fs/cgroup")
PROC_SELF_CGROUP = Path("/proc/self/cgroup")
_UNLIMITED = 1 << 60  # cgroup v1 writes a huge number for "no limit"


@dataclass(frozen=True)
class Container:
    """Limits from the control group. None means no limit is set there."""
    memory_limit: int | None  # bytes
    memory_used: int | None  # bytes in use, without inactive file cache (as Docker and Kubernetes count)
    cpus: float | None
    oom_kills: int | None  # processes the kernel killed for memory in this group so far
    version: str  # 'v2' or 'v1'
    memory_file: Path | None = None  # where memory_used comes from, re-read while a run works
    events_file: Path | None = None


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None


def _int(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _own_path(proc_cgroup: Path, controller: str | None) -> str:
    """This process's group below the cgroup root ('/' inside most containers)."""
    for line in (_read(proc_cgroup) or "").splitlines():
        hid, _, rest = line.partition(":")
        names, _, path = rest.partition(":")
        if (controller is None and hid == "0" and names == "") or (controller and controller in names.split(",")):
            return path or "/"
    return "/"


def _groups(base: Path, own: str) -> list[Path]:
    """The process's own group, then each parent up to the root: a parent's limit applies too."""
    out, here = [], Path(own.strip("/"))
    while True:
        folder = base / here
        if folder.is_dir():
            out.append(folder)
        if here == Path("."):
            return out
        here = here.parent


def _working_set(usage: Path | None, cache_key: str) -> int | None:
    """Memory in use minus inactive file cache, the working set Docker and
    Kubernetes report. Not all file cache: it includes shared memory, which
    cannot be freed, and recently used cache is freed only under pressure."""
    if usage is None:
        return None
    used = _int(_read(usage))
    if used is None:
        return None
    for line in (_read(usage.parent / "memory.stat") or "").splitlines():
        key, _, value = line.partition(" ")
        if key == cache_key and (n := _int(value)) is not None:
            return max(0, used - n)
    return used


def _oom_kills(events: Path) -> int | None:
    for line in (_read(events) or "").splitlines():
        key, _, value = line.partition(" ")
        if key == "oom_kill":
            return _int(value)
    return None


def _v2(base: Path, own: str) -> Container | None:
    groups = _groups(base, own)
    if not groups or not (base / "cgroup.controllers").exists():
        return None
    limit, memory_file, events_file, cpus = None, None, None, None
    for g in groups:
        value = _int(_read(g / "memory.max"))  # 'max' -> None
        if value is not None and (limit is None or value < limit):
            limit, memory_file, events_file = value, g / "memory.current", g / "memory.events"
        quota, _, period = (_read(g / "cpu.max") or "max").partition(" ")
        q, p = _int(quota), _int(period)
        if q and p and (cpus is None or q / p < cpus):
            cpus = q / p
    memory_file = memory_file or next((g / "memory.current" for g in groups if (g / "memory.current").exists()), None)
    events_file = events_file or next((g / "memory.events" for g in groups if (g / "memory.events").exists()), None)
    return Container(limit, _working_set(memory_file, "inactive_file"), cpus,
                     _oom_kills(events_file) if events_file else None, "v2", memory_file, events_file)


def _v1(base: Path, proc_cgroup: Path) -> Container | None:
    memory_root, cpu_root = base / "memory", base / "cpu"
    if not memory_root.is_dir():
        return None
    limit, memory_file, oom_file = None, None, None
    for g in _groups(memory_root, _own_path(proc_cgroup, "memory")):
        value = _int(_read(g / "memory.limit_in_bytes"))
        if value is not None and value < _UNLIMITED and (limit is None or value < limit):
            limit, memory_file, oom_file = value, g / "memory.usage_in_bytes", g / "memory.oom_control"
    memory_file = memory_file or memory_root / "memory.usage_in_bytes"
    oom_file = oom_file or memory_root / "memory.oom_control"
    cpus = None
    for g in _groups(cpu_root, _own_path(proc_cgroup, "cpu")) if cpu_root.is_dir() else []:
        q, p = _int(_read(g / "cpu.cfs_quota_us")), _int(_read(g / "cpu.cfs_period_us"))
        if q and q > 0 and p and (cpus is None or q / p < cpus):
            cpus = q / p
    return Container(limit, _working_set(memory_file, "total_inactive_file"), cpus, _oom_kills(oom_file), "v1",
                     memory_file, oom_file)


def container(base: Path = CGROUP, proc_cgroup: Path = PROC_SELF_CGROUP) -> Container | None:
    """The control group's limits, or None where there is no control group (macOS, Windows)."""
    try:
        return _v2(base, _own_path(proc_cgroup, None)) or _v1(base, proc_cgroup)
    except OSError:
        return None


def memory_used(group: Container) -> int | None:
    """The group's memory in use now, re-read (for watching a run)."""
    return _working_set(group.memory_file, "inactive_file" if group.version == "v2" else "total_inactive_file")


def oom_kills(group: Container) -> int | None:
    return _oom_kills(group.events_file) if group.events_file else None


def cpus(group: Container | None = None) -> float:
    """CPUs this process may use: the container quota, the CPUs it is pinned to, or all of them."""
    try:
        pinned = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pinned = os.cpu_count() or 1
    quota = group.cpus if group else None
    return min(pinned, quota) if quota else float(pinned)


def limit_memory(host: tuple[int, int], group: Container | None) -> tuple[int, int]:
    """(available, total) MB, the smaller of the host's and the container's."""
    available, total = host
    if group is None or group.memory_limit is None:
        return available, total
    mb = 1024 * 1024
    limit = group.memory_limit // mb
    free = (group.memory_limit - (group.memory_used or 0)) // mb
    return (min(available, free) if available >= 0 else free), (min(total, limit) if total >= 0 else limit)


def host_memory(meminfo: Path = Path("/proc/meminfo")) -> tuple[int, int] | None:
    """(available, total) bytes of the host, where it can be read without
    starting a program: Linux, or any system with psutil. None elsewhere."""
    try:
        import psutil  # optional, not a project dependency

        vm = psutil.virtual_memory()
        return int(vm.available), int(vm.total)
    except Exception:  # not installed, or not supported here
        pass
    values: dict[str, int] = {}
    for line in (_read(meminfo) or "").splitlines():
        key, _, rest = line.partition(":")
        if key in ("MemAvailable", "MemTotal") and rest.split():
            values[key] = int(rest.split()[0]) * 1024
    if "MemAvailable" in values and values.get("MemTotal"):
        return values["MemAvailable"], values["MemTotal"]
    return None


def memory_in_use(group: Container | None) -> tuple[float, int] | None:
    """(share of the limit in use, the limit in bytes) now: the container's limit
    when it has one, otherwise the host's memory. None when nothing can be read."""
    if group is not None and group.memory_limit:
        used = memory_used(group)
        return (used / group.memory_limit, group.memory_limit) if used is not None else None
    host = host_memory()
    return (1 - host[0] / host[1], host[1]) if host else None
