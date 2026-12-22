"""Container limits, the file listing and the sample (no database, no network)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from backend.app.ingestion import inputs, machine
from backend.app.ingestion.control import IngestError

SENTENCE = "The committee reviewed the annual report and approved the budget for next year. "
needs_links = pytest.mark.skipif(sys.platform == "win32", reason="links need extra rights on Windows")


# --- container limits ------------------------------------------------------------


def _files(root: Path, files: dict[str, str]) -> None:
    for name, value in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(value, encoding="ascii")


def _v2(tmp: Path, own: str = "/") -> tuple[Path, Path]:
    base = tmp / "cgroup"
    _files(base, {"cgroup.controllers": "cpu memory"})
    proc = tmp / "proc_cgroup"
    proc.write_text(f"0::{own}\n", encoding="ascii")
    return base, proc


def test_cgroup_v2_limits_inside_a_container(tmp_path: Path) -> None:
    base, proc = _v2(tmp_path)
    _files(base, {"memory.max": str(1 << 30), "memory.current": str(600 << 20),
                  "memory.stat": f"anon 1\nfile {100 << 20}\ninactive_file {60 << 20}\nshmem {10 << 20}\n"
                                 f"file_dirty {5 << 20}\nfile_writeback {5 << 20}\n",
                  "memory.pressure": "some avg10=12.50 avg60=1.00 avg300=0.10 total=123\n"
                                     "full avg10=3.00 avg60=0.50 avg300=0.00 total=45\n", "cpu.max": "150000 100000",
                  "memory.events": "low 0\nhigh 0\nmax 3\noom 1\noom_kill 2\n"})
    g = machine.container(base, proc)
    assert g is not None and g.version == "v2"
    # Of 100 MB file cache, shared memory and pages to be written (20 MB) cannot be freed at once.
    assert g.memory_limit == 1 << 30 and g.memory_used == 520 << 20
    assert g.cpus == 1.5 and g.oom_kills == 2
    assert machine.limit_memory((16000, 32000), g) == (504, 1024)  # the container, not the 32 GB host
    assert machine.memory_in_use(g) == (520 / 1024, 1 << 30)
    assert machine.stall(g) == 12.5


def test_cgroup_v2_a_parent_limit_applies(tmp_path: Path) -> None:
    base, proc = _v2(tmp_path, "/outer/inner")
    _files(base, {"outer/memory.max": str(512 << 20), "outer/memory.current": str(100 << 20),
                  "outer/inner/memory.max": "max", "outer/inner/memory.current": str(90 << 20),
                  "outer/inner/cpu.max": "max 100000"})
    g = machine.container(base, proc)
    assert g is not None and g.memory_limit == 512 << 20 and g.memory_used == 100 << 20 and g.cpus is None


def test_cgroup_v2_without_a_limit_keeps_the_host_figures(tmp_path: Path) -> None:
    base, proc = _v2(tmp_path)
    _files(base, {"memory.max": "max", "memory.current": str(1 << 30), "memory.events": "oom_kill 0\n"})
    g = machine.container(base, proc)
    assert g is not None and g.memory_limit is None and g.oom_kills == 0
    assert g.memory_used == 1 << 30 and machine.stall(g) is None  # no memory.stat, no memory.pressure
    assert machine.limit_memory((2000, 4000), g) == (2000, 4000)


def test_cgroup_v1_limits(tmp_path: Path) -> None:
    base = tmp_path / "cgroup"
    proc = tmp_path / "proc_cgroup"
    proc.write_text("5:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n", encoding="ascii")
    _files(base, {"memory/docker/abc/memory.limit_in_bytes": str(2 << 30),
                  "memory/docker/abc/memory.usage_in_bytes": str(1 << 30),
                  "memory/docker/abc/memory.stat": f"total_cache {256 << 20}\ntotal_inactive_file {100 << 20}\n"
                                                            f"total_shmem {16 << 20}\ntotal_dirty {8 << 20}\n"
                                                            f"total_writeback {8 << 20}\n",
                  "memory/docker/abc/memory.oom_control": "oom_kill_disable 0\nunder_oom 0\noom_kill 1\n",
                  "memory/memory.limit_in_bytes": str(1 << 62),  # the root: no limit
                  "cpu/docker/abc/cpu.cfs_quota_us": "200000", "cpu/docker/abc/cpu.cfs_period_us": "100000",
                  "cpu/cpu.cfs_quota_us": "-1", "cpu/cpu.cfs_period_us": "100000"})
    g = machine.container(base, proc)
    assert g is not None and g.version == "v1"
    assert g.memory_limit == 2 << 30 and g.memory_used == 800 << 20 and g.cpus == 2.0 and g.oom_kills == 1
    assert machine.stall(g) is None  # cgroup v1 has no memory.pressure


def test_no_control_group_means_the_host(tmp_path: Path) -> None:
    assert machine.container(tmp_path / "none", tmp_path / "none") is None
    assert machine.limit_memory((-1, -1), None) == (-1, -1)
    assert machine.cpus(None) >= 1


def test_host_memory_from_meminfo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "psutil", None)  # as when it is not installed
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:  4000000 kB\nMemFree: 1 kB\nMemAvailable:  1000000 kB\n", encoding="ascii")
    assert machine.host_memory(meminfo) == (1000000 * 1024, 4000000 * 1024)
    assert machine.host_memory(tmp_path / "missing") is None


def test_tpm_check_sizes_by_the_container(monkeypatch: pytest.MonkeyPatch) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    import tpm_check

    monkeypatch.setattr(tpm_check, "_host_mem_mb", lambda: (14000, 16000))
    monkeypatch.setattr(machine, "container", lambda *a: machine.Container(2 << 30, 512 << 20, 2.0, 0, "v2"))
    assert tpm_check._mem_mb() == (1536, 2048)


# --- listing -----------------------------------------------------------------------


def _corpus(root: Path) -> Path:
    docs = root / "docs"
    _files(docs, {"a.txt": SENTENCE * 5, "sub/b.txt": SENTENCE * 4, "notes.docx": "x", ".hidden/c.txt": "c",
                  ".DS_Store": "x", "sub/d.TXT": SENTENCE * 2})
    return docs


def test_listing_without_opening_files(tmp_path: Path) -> None:
    rows = {r["path"]: r for r in inputs.listing(_corpus(tmp_path))}
    assert set(rows) == {"a.txt", "notes.docx", "sub/b.txt", "sub/d.TXT"}  # hidden files and folders skipped
    assert rows["notes.docx"]["status"] == "unsupported" and rows["sub/d.TXT"]["kind"] == "txt"
    assert all(r["sha256"] is None and r["tokens_low"] is None for r in rows.values())


def test_an_empty_or_missing_folder_is_not_an_empty_corpus(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    for folder in (tmp_path / "empty", tmp_path / "missing"):
        with pytest.raises(IngestError, match="not connected"):
            inputs.listing(folder)


@needs_links
def test_links_inside_are_followed_and_links_outside_are_refused(tmp_path: Path) -> None:
    docs = _corpus(tmp_path)
    outside = tmp_path / "outside"
    _files(outside, {"secret.txt": "secret", "deep/more.txt": "more"})
    shared = tmp_path / "shared"
    _files(shared, {"ok.txt": SENTENCE * 3})
    (docs / "secret.txt").symlink_to(outside / "secret.txt")
    (docs / "elsewhere").symlink_to(outside, target_is_directory=True)
    (docs / "same.txt").symlink_to(docs / "a.txt")
    (docs / "shared").symlink_to(shared, target_is_directory=True)
    (docs / "sub" / "loop").symlink_to(docs, target_is_directory=True)
    rows = {r["path"]: r for r in inputs.listing(docs)}
    assert rows["secret.txt"]["status"] == rows["elsewhere"]["status"] == "outside"
    assert not any(p.startswith("elsewhere/") for p in rows)  # nothing below a refused link is listed
    assert rows["same.txt"]["status"] == "eligible"
    assert rows["shared"]["status"] == "outside"
    assert not any(p.startswith("sub/loop/") for p in rows)  # a loop is walked once
    # A folder named in ingestion.source_roots may be linked to.
    rows = {r["path"]: r for r in inputs.listing(docs, inputs.roots_for(docs, [str(shared)]))}
    assert rows["shared/ok.txt"]["status"] == "eligible" and rows["secret.txt"]["status"] == "outside"


@needs_links
def test_a_link_re_pointed_outside_counts_as_changed(tmp_path: Path) -> None:
    docs = _corpus(tmp_path)
    copy = tmp_path / "outside.txt"
    copy.write_bytes((docs / "a.txt").read_bytes())
    os.utime(copy, ns=((docs / "a.txt").stat().st_atime_ns, (docs / "a.txt").stat().st_mtime_ns))
    (docs / "link.txt").symlink_to(docs / "a.txt")
    items = inputs.scan(docs)
    assert inputs.changed(docs, items) == []
    (docs / "link.txt").unlink()
    (docs / "link.txt").symlink_to(copy)  # same size, same date, same content: still not allowed
    assert inputs.changed(docs, items) == ["link.txt"]


@needs_links
def test_a_supervised_step_refuses_a_link_outside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.services.ontology_io import iter_documents

    docs = _corpus(tmp_path)
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    (docs / "x.txt").symlink_to(tmp_path / "secret.txt")
    listed = tmp_path / "documents.json"
    listed.write_text('["a.txt", "x.txt"]', encoding="utf-8")
    monkeypatch.setenv("YEGI_DOCUMENT_LIST", str(listed))
    monkeypatch.setenv("YEGI_SOURCE_ROOTS", f'["{os.path.realpath(docs)}"]')
    with pytest.raises(PermissionError, match=r"x\.txt"):
        list(iter_documents(docs))
    listed.write_text('["a.txt", "gone.txt"]', encoding="utf-8")
    assert [p.name for p in iter_documents(docs)] == ["a.txt"]


def test_a_folder_on_another_drive_or_without_its_files_is_not_connected(tmp_path: Path) -> None:
    docs = _corpus(tmp_path)
    mark = inputs.marks(docs, inputs.scan(docs))
    assert inputs.connected(docs, mark)
    assert not inputs.connected(docs, mark | {"device": mark["device"] + 1})
    (docs / mark["known"][0]["path"]).unlink()
    assert not inputs.connected(docs, mark)


# --- the sample ----------------------------------------------------------------------


def test_a_small_corpus_is_read_completely(tmp_path: Path) -> None:
    found = inputs.survey(_corpus(tmp_path))
    assert found.sample["all"] and found.sample["files"] == 3
    readable = [i for i in found.items if i["status"] == "eligible"]
    assert len(readable) == 3 and all(i["sha256"] and i["tokens_low"] == i["tokens_high"] > 0 for i in readable)


def test_a_large_corpus_is_sampled_and_the_rest_estimated(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    _files(docs, {f"t{n:03d}.txt": SENTENCE * (2 + n) for n in range(120)})
    found = inputs.survey(docs, limits=inputs.SampleLimits(files=10, megabytes=200, seconds=60))
    s = found.sample
    assert s["files"] == 10 and s["of"] == 120 and not s["all"] and s["estimated"] == 110
    opened = [i for i in found.items if i["sha256"]]
    assert len(opened) == 10 and max(i["size"] for i in found.items) in {i["size"] for i in opened}  # largest read
    from backend.app.services.token_budget import count_tokens

    exact = sum(count_tokens(SENTENCE * (2 + n)) for n in range(120))
    totals = inputs.totals(found.items)
    assert totals["tokens_low"] <= exact <= totals["tokens_high"]  # same text throughout: the range holds the truth
    assert s["margin_percent"]["txt"] is not None


def test_the_sample_stops_at_its_byte_budget(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    _files(docs, {f"t{n:02d}.txt": SENTENCE * 1250 for n in range(30)})  # 100 kB each
    found = inputs.survey(docs, limits=inputs.SampleLimits(files=20, megabytes=0.25, seconds=60))
    assert 1 <= found.sample["files"] <= 3 and all(i["tokens_high"] for i in found.items)


def test_sample_limits_from_config() -> None:
    assert inputs.SampleLimits.from_config({"sample": {"files": "12", "megabytes": 5, "other": 1}}) == \
        inputs.SampleLimits(files=12, megabytes=5.0, seconds=60)


def test_totals_leave_out_files_a_run_does_not_use() -> None:
    items = [{"status": s, "kind": "txt", "tokens_low": 10, "tokens_high": 20}
             for s in ("eligible", "unsupported", "unreadable", "outside")]
    t = inputs.totals(items)
    assert t["documents"] == 1 and t["tokens_high"] == 20 and t["outside"] == 1


# --- loading in batches ---------------------------------------------------------------


def test_documents_are_loaded_in_batches_by_size() -> None:
    from backend.app.services.db_document_ingest import _batches

    class Doc:
        def __init__(self, n: int) -> None:
            self.text = "x" * n

    sizes = [[len(d.text) for d in b] for b in _batches(iter(Doc(n) for n in [40, 40, 30, 100, 5]), None, 100)]
    assert sizes == [[40, 40], [30], [100], [5]]  # a document larger than a batch is a batch of its own
    assert [[len(d.text) for d in b] for b in _batches(iter(Doc(n) for n in [1, 2, 3]), 2, 100)] == [[1, 2]]


# --- readiness --------------------------------------------------------------------------


class _Disk:
    def __init__(self, free: int) -> None:
        self.free = free

    def __call__(self, path: Path) -> _Disk:
        return self


def _plan(tokens: int, mode: str = "expand-only") -> dict:
    return {"documents": "/docs", "ontology_mode": mode, "copy_database": False,
            "figures": {"documents": 10, "tokens_high": tokens, "unsupported": 2, "outside": 1},
            "sample": {"all": False, "files": 4, "of": 10, "mb_per_second": 12.0, "pages_per_second": 30.0,
                       "margin_percent": {"pdf": 20}}}


def test_readiness_on_a_small_container(tmp_path: Path) -> None:
    from backend.app.ingestion import readiness

    group = machine.Container(1 << 30, 100 << 20, 2.0, 0, "v2")  # 1 GB container, 100 MB used
    host = (30 << 30, 32 << 30)  # on a 32 GB host
    config = {"ingestion": {"min_free_disk_mb": 500}, "concurrency": {"summarization": 8}}
    fits = readiness.check(_plan(10_000), config, run_dir=tmp_path / "run", cache_dir=tmp_path / "cache",
                           group=group, host=host, disk=_Disk(50 * 10**9))
    assert fits.verdict == "READY" and "1,024 MB (container limit)" in fits.lines[0]
    assert any("2 unsupported, 1 outside the approved folders" in line for line in fits.lines)
    assert sum(line.startswith("Disk") for line in fits.lines) == 1  # run folder and cache on one drive
    big = readiness.check(_plan(3_000_000), config, run_dir=tmp_path, cache_dir=tmp_path, group=group, host=host,
                          disk=_Disk(50 * 10**9))
    assert big.blocked and big.blocked[0].startswith("Memory") and "DOES NOT FIT" in "\n".join(big.lines)
    kept = readiness.check(_plan(3_000_000, "keep"), config, run_dir=tmp_path, cache_dir=tmp_path, group=group,
                           host=host, disk=_Disk(50 * 10**9))
    assert not kept.blocked  # no ontology build: only loading, in batches


def test_readiness_blocks_on_disk_and_reads_host_memory_without_a_container(tmp_path: Path) -> None:
    from backend.app.ingestion import readiness

    r = readiness.check(_plan(10_000), {"ingestion": {"min_free_disk_mb": 500}}, run_dir=tmp_path,
                        cache_dir=tmp_path, group=None, host=(4 << 30, 8 << 30), disk=_Disk(200 * 10**6))
    assert "(this machine)" in r.lines[0] and len(r.blocked) == 1 and r.blocked[0].startswith("Disk")
    unknown = readiness.check(_plan(10_000), {}, run_dir=tmp_path, cache_dir=tmp_path, group=None, host=None,
                              disk=_Disk(50 * 10**9))
    assert not unknown.blocked and unknown.warnings and unknown.verdict.startswith("READY, 1")


def test_a_folder_mounted_again_is_accepted_only_with_the_same_files(tmp_path: Path) -> None:
    """A network share or Docker Desktop folder mounted again gets another
    device number: accepted when the known files have the same size and content."""
    docs = _corpus(tmp_path)
    mark = inputs.marks(docs, inputs.scan(docs))
    assert len(mark["known"]) == 3 and all(k["sha256"] for k in mark["known"])
    elsewhere = mark | {"device": mark["device"] + 1}  # as recorded before the share was mounted again
    assert not inputs.connected(docs, elsewhere) and inputs.moved(docs, elsewhere)
    accepted = inputs.accept_folder(docs, elsewhere)
    assert accepted["device"] == mark["device"] and inputs.connected(docs, accepted)
    known = docs / mark["known"][0]["path"]
    text = known.read_text(encoding="utf-8")
    known.write_text(text[::-1], encoding="utf-8")  # same size, other content
    assert not inputs.moved(docs, elsewhere)
    with pytest.raises(IngestError, match="other content"):
        inputs.accept_folder(docs, elsewhere)
    known.unlink()
    with pytest.raises(IngestError, match="missing"):
        inputs.accept_folder(docs, elsewhere)


@needs_links
def test_the_standalone_listing_reads_what_the_ingest_listing_allows(tmp_path: Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """iter_documents (every command run by itself) enters linked folders that
    lead inside the approved folders, skips the rest, and lists exactly the
    readable files the listing of `cli ingest` finds."""
    from backend.app.core.config import get_settings
    from backend.app.services.ontology_io import iter_documents

    monkeypatch.delenv("YEGI_DOCUMENT_LIST", raising=False)
    docs = _corpus(tmp_path)
    shared = tmp_path / "shared"
    _files(shared, {"s1.txt": SENTENCE, "deep/s2.txt": SENTENCE, ".h.txt": "hidden"})
    outside = tmp_path / "outside"
    _files(outside, {"o.txt": "secret"})
    (docs / "shared").symlink_to(shared, target_is_directory=True)
    (docs / "elsewhere").symlink_to(outside, target_is_directory=True)
    (docs / "o.txt").symlink_to(outside / "o.txt")
    (docs / "sub" / "loop").symlink_to(docs, target_is_directory=True)
    (docs / "inner").symlink_to(docs / "sub", target_is_directory=True)
    config = tmp_path / "config.yaml"
    config.write_text(f"ingestion:\n  source_roots: ['{shared.as_posix()}']\n", encoding="utf-8")
    monkeypatch.setenv("APP_CONFIG_PATH", str(config))
    get_settings.cache_clear()
    try:
        read = [p.relative_to(docs).as_posix() for p in iter_documents(docs)]
    finally:
        get_settings.cache_clear()
    # sub/ is reached directly and through inner/: read once, under its own path.
    assert read == ["a.txt", "shared/deep/s2.txt", "shared/s1.txt", "sub/b.txt", "sub/d.TXT"]
    listed = inputs.listing(docs, inputs.roots_for(docs, [str(shared)]))
    assert read == [r["path"] for r in listed if r["status"] == "eligible"]
    assert {r["path"] for r in listed if r["status"] == "outside"} == {"elsewhere", "o.txt"}
