#!/usr/bin/env python3
"""Report your provider rate limits and recommend a concurrency setting.

    uv run python scripts/tpm_check.py [<documents-dir>] [--selection F]
    uv run python scripts/tpm_check.py --apply            # write the suggestions
    uv run python scripts/tpm_check.py --set entity_extraction=32 --set dedup=8
    uv run python scripts/tpm_check.py <documents-dir> --structured  # data tables in use

--structured (or qa.use_structured_data: true) sizes `evaluation` with the
table selector's large prompts as well; `table_profile` is the knob for
prune-expand / extract-entities --structured-data.

Pass a corpus directory to also size `streaming_batch_size`, which silently
CAPS effective concurrency: only the current batch's windows exist, so a
semaphore larger than that has nothing to schedule.

Reads each provider's authoritative rate-limit headers (one ~10-token probe per
model the active models.yaml routes to -- OpenAI, Anthropic and Groq) and turns
them into a per-STAGE suggestion for `concurrency:` in config/config.yaml. A
stage's suggestion is the minimum over every task it runs, so a stage that
mixes a cheap model with a tight one is sized by the tight one, and the report
names the task that binds.

Nothing is written unless --apply (write every suggestion) or --set
stage=N (write your own value) is passed; the skills ask the user first.

WHY THIS EXISTS: the shipped default of 4 was tuned for a low tier. On a
tier-3+ account it leaves most of the allowance unused -- a 1.6M-token
corpus spent ~4 hours summarizing at under 1% of a 10M TPM limit. Raising
concurrency cuts wall time close to linearly. It does NOT reduce cost: the
same tokens are sent either way.

Reads only whether keys are present, never prints key values.
"""
from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# The sizing itself lives in the backend, so `cli ingest` sizes every run with it.
from backend.app.core.config import get_settings  # noqa: E402
from backend.app.services import concurrency_sizing as _sizing
from backend.app.services.concurrency_sizing import (  # noqa: F401
    _PAGE_VISION_MAX,
    _PAGE_VISION_MB,
    _RESERVE_MB,
    _TABLE_WORKER_MB,
    _TABLE_WORKERS_MAX,
    INPUT_TOKENS_PER_CALL,
    LARGE_CALL_CAP,
    LARGE_CALL_TASKS,
    MAX_SUGGESTION,
    OUTPUT_TOKENS_PER_CALL,
    PHASE2_STAGES,
    QUESTION_CALLS,
    QUESTION_STRUCTURED_CALLS,
    QUESTIONS_PER_WORKER_MINUTE,
    STAGE_TASKS,
    STRUCTURED_ONLY_TASKS,
    TARGET_UTILISATION,
    TYPICAL_CALL_TOKENS,
    _num,
    call_shape,
    probe,
    question_bound,
    suggest,
    suggest_why,
    table_concurrency_for_budget,
)


def _task_specs() -> dict[str, dict]:
    return (get_settings().models_config.get("tasks") or {})


def _models_in_use() -> list[tuple[str, str]]:
    """Every distinct (provider, chat model) a stage in STAGE_TASKS routes to."""
    specs = _task_specs()
    seen: list[tuple[str, str]] = []
    for tasks in STAGE_TASKS.values():
        for t in tasks:
            spec = specs.get(t) or {}
            key = (spec.get("provider"), spec.get("model"))
            if key[0] and key[1] and key not in seen:
                seen.append(key)
    return seen


def stage_suggestions(limits_by_model: dict[tuple[str, str], dict],
                      structured: bool = True) -> dict[str, dict]:
    """Per stage: the suggestion and the task/model that binds it."""
    return _sizing.stage_suggestions(limits_by_model, structured, specs=_task_specs(), stages=STAGE_TASKS)


def apply_concurrency(path: Path, values: dict[str, int]) -> list[str]:
    """Set `concurrency.<stage>: N` in a YAML file, keeping every comment.

    A line edit, not a YAML round-trip: config.yaml is mostly comments that
    record measurements, and a dump would erase them. Missing keys are added at
    the end of the block. Returns a line per change. The file keeps its own
    line endings (newline="": no translation, so a LF file stays LF on
    Windows and a CRLF file stays CRLF).
    """
    with open(path, encoding="utf-8", newline="") as fh:
        text = fh.read()
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines(keepends=True)
    try:
        start = next(i for i, ln in enumerate(lines) if ln.rstrip() == "concurrency:")
    except StopIteration:
        lines.append(f"{nl}concurrency:{nl}")
        start = len(lines) - 1
    end = start + 1
    while end < len(lines) and (
        not lines[end].strip() or lines[end].startswith((" ", "\t"))
    ):
        end += 1
    changes: list[str] = []
    pending = dict(values)
    for i in range(start + 1, end):
        m = re.match(r"^(\s+)([a-z_]+):\s*(\S+)(.*)$", lines[i].rstrip("\r\n"))
        if m and m.group(2) in pending:
            new = pending.pop(m.group(2))
            if str(new) != m.group(3):
                changes.append(f"concurrency.{m.group(2)}: {m.group(3)} -> {new}")
            lines[i] = f"{m.group(1)}{m.group(2)}: {new}{m.group(4)}{nl}"
    insert_at = end
    while insert_at > start + 1 and not lines[insert_at - 1].strip():
        insert_at -= 1
    for k, v in pending.items():
        lines.insert(insert_at, f"  {k}: {v}{nl}")
        insert_at += 1
        changes.append(f"concurrency.{k}: (unset) -> {v}")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("".join(lines))
    return changes


def _mem_linux() -> tuple[int, int]:
    vals = {}
    for line in open("/proc/meminfo"):
        k, _, rest = line.partition(":")
        if k in ("MemAvailable", "MemTotal"):
            vals[k] = int(rest.split()[0]) // 1024
    return vals.get("MemAvailable", -1), vals.get("MemTotal", -1)


def parse_vm_stat(text: str, page_size: int) -> int:
    """MB genuinely reclaimable, from macOS `vm_stat`.

    free + inactive + speculative: inactive pages are evictable, so counting
    only 'free' understates available memory several-fold on macOS.
    """
    total_pages = 0
    for key in ("Pages free", "Pages inactive", "Pages speculative"):
        for line in text.splitlines():
            if line.startswith(key + ":"):
                total_pages += int(line.split(":")[1].strip().rstrip("."))
                break
    return (total_pages * page_size) // (1024 * 1024)


def _mem_macos() -> tuple[int, int]:
    import subprocess

    total = int(subprocess.run(["sysctl", "-n", "hw.memsize"],
                               capture_output=True, text=True).stdout.strip())
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = 4096
    if "page size of" in vm:
        page = int(vm.split("page size of")[1].split("bytes")[0].strip())
    return parse_vm_stat(vm, page), total // (1024 * 1024)


def _mem_windows() -> tuple[int, int]:
    import ctypes

    class _MemStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    st = _MemStatus()
    st.dwLength = ctypes.sizeof(_MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))  # type: ignore[attr-defined]
    mb = 1024 * 1024
    return st.ullAvailPhys // mb, st.ullTotalPhys // mb


def _win_mem_raw() -> tuple[int, int]:
    """(total physical, total page file) in MB. Windows only."""
    import ctypes

    class _M(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    st = _M()
    st.dwLength = ctypes.sizeof(_M)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))  # type: ignore[attr-defined]
    mb = 1024 * 1024
    return st.ullTotalPhys // mb, st.ullTotalPageFile // mb


def _mem_mb() -> tuple[int, int]:
    """(available, total) MB on Linux, macOS or Windows. (-1,-1) if unknown.

    Inside a container the container's memory limit applies, when it is lower
    than the host's: a 2 GB container on a 16 GB host has 2 GB.
    """
    from backend.app.ingestion import machine

    return machine.limit_memory(_host_mem_mb(), machine.container())


def _host_mem_mb() -> tuple[int, int]:
    """The host's (available, total) MB. Prefers psutil when the user happens to
    have it; otherwise uses each platform's own interface rather than adding a
    dependency for one function."""
    try:
        import psutil  # optional, not a project dependency

        vm = psutil.virtual_memory()
        return vm.available // (1024 * 1024), vm.total // (1024 * 1024)
    except Exception:
        pass
    try:
        if sys.platform.startswith("linux"):
            return _mem_linux()
        if sys.platform == "darwin":
            return _mem_macos()
        if sys.platform.startswith("win"):
            return _mem_windows()
    except Exception:
        pass
    return -1, -1


def _has_swap() -> bool:
    """Whether the OS can page out. False means an over-commit is a HARD KILL."""
    try:
        import psutil

        return psutil.swap_memory().total > 0
    except Exception:
        pass
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/swaps") as fh:
                return len(fh.read().strip().splitlines()) > 1
        if sys.platform == "darwin":
            import subprocess

            out = subprocess.run(["sysctl", "-n", "vm.swapusage"],
                                 capture_output=True, text=True).stdout
            return "total = 0.00M" not in out and bool(out.strip())
        if sys.platform.startswith("win"):
            # ullTotalPageFile is physical RAM PLUS the page file, so swap
            # exists only when it exceeds physical. Windows usually has a page
            # file, but it can be disabled on perf-tuned machines -- and that
            # is precisely when the "no swap = hard kill" warning matters, so
            # this must actually be measured rather than assumed.
            total_phys, total_page = _win_mem_raw()
            return total_page > total_phys * 1.05
    except Exception:
        pass
    return False


# --------------------------------------------------------------------------- #
# Build memory: the PIPELINE's own peak on THIS machine (the one the skills
# and the detached run use), projected from the corpus. Concurrency is a small
# share of it; the peak is Stage 4 + the OWL export holding the whole expanded
# ontology at once. Any mode -- the stages are the same.
# Measured 2026-10-19: Qwen v5 on the 415.7k-token web-search corpus proposed
# 11.9 distinct classes, 32.2 instances and 13.5 relations per 1k tokens; the
# 30k-class / 90k-instance / 20k-relation export test peaked at 706 MB over a
# ~112 MB base, 4.3 KB per item. Linear in tokens on purpose: vocabularies
# saturate (fitted exponent 0.75-0.91), so a large corpus lands BELOW this.
# --------------------------------------------------------------------------- #
from backend.app.ingestion.readiness import (  # noqa: E402 - one set of figures for both
    BUILD_BASE_MB,
    BUILD_ITEMS_PER_1K_TOKENS,
    BUILD_PEAK_KB_PER_ITEM,
)


def build_memory_check(corpus_tokens: int, mem: tuple[int, int] | None = None) -> dict:
    """Projected peak MB of a build of `corpus_tokens` vs this machine's RAM.
    verdict: fits (<= 80% of usable), tight (<= usable), does_not_fit, or
    unknown (memory unreadable). `mem` = (available, total) MB, for tests."""
    k = corpus_tokens / 1000
    items = {name: int(rate * k) for name, rate in BUILD_ITEMS_PER_1K_TOKENS.items()}
    peak = int(BUILD_BASE_MB + sum(items.values()) * BUILD_PEAK_KB_PER_ITEM / 1024)
    avail, total = mem if mem is not None else _mem_mb()
    out = {"corpus_tokens": int(corpus_tokens), **items, "peak_mb": peak,
           "available_mb": int(avail), "total_mb": int(total),
           # RAM a machine needs for this to "fit": peak within 80% of usable.
           "needs_total_mb": int(peak / 0.8 + _RESERVE_MB)}
    if avail < 0:
        out["verdict"] = "unknown"
        return out
    budget = max(0, avail - _RESERVE_MB)
    out["budget_mb"] = budget
    out["verdict"] = "fits" if peak <= 0.8 * budget else ("tight" if peak <= budget else "does_not_fit")
    return out


def print_build_memory(check: dict) -> None:
    v = check["verdict"]
    print(f"\n  Build memory (this machine): projected peak ~{check['peak_mb']:,} MB for "
          f"{check['corpus_tokens']:,} tokens (~{check['classes']:,} classes, {check['instances']:,} "
          f"instances, {check['relations']:,} relations -- an upper bound)")
    if v == "unknown":
        print("    Memory could not be read here; check it with the OS command before a large run.")
        return
    print(f"    available {check['available_mb']:,} MB, usable {check['budget_mb']:,} MB -> "
          + {"fits": "FITS", "tight": "TIGHT -- close other apps before the run",
             "does_not_fit": "DOES NOT FIT"}[v])
    if v != "fits":
        print(f"    For headroom use a machine with ~{check['needs_total_mb'] / 1024:.1f} GB free, or build a "
              f"subset first (--select-subset / --limit).")


def advise_memory(batch_size: int, table_conc: int, page_conc: int = 1) -> dict[str, int]:
    """Recommend memory-bound settings from what this machine actually has.
    Returns the table knobs it suggests ({} when memory cannot be read), which
    --apply writes alongside the rate-limit suggestions."""
    avail, total = _mem_mb()
    if avail < 0:
        print("\n\nMemory: could not be read on this platform "
              f"({sys.platform}) -- skipping memory-based advice. "
              "Linux, macOS and Windows are supported; check the OS command "
              "manually (see the run-prune-expand skill).")
        return {}
    swap = _has_swap()
    print(f"\n\nMachine memory: {avail:,} MB available of {total:,} MB total"
          f"  |  swap: {'yes' if swap else 'NONE'}")
    if not swap:
        print("  No swap: exceeding RAM is a HARD KILL mid-run, not a slowdown.")

    budget = max(0, avail - _RESERVE_MB)
    rec_table, rec_pages = table_concurrency_for_budget(budget)
    print(f"\n  usable budget: {budget:,} MB "
          f"(available minus a {_RESERVE_MB} MB reserve)")

    print(f"\n  concurrency.table_extraction: {table_conc}  ->  suggest {rec_table}")
    print(f"    Each PDF extracts in its own subprocess (~{_TABLE_WORKER_MB} MB "
          f"budgeted, 152 MB measured).")
    print(f"    Serial extraction is often the long pole: 18 PDFs at 1 = ~100 min.")
    if rec_table > table_conc:
        print(f"    -> raising to {rec_table} could cut that to ~{100 // rec_table} min.")
    elif rec_table < table_conc:
        print(f"    -> LOWER it: not enough free memory for {table_conc} workers.")

    print(f"\n  concurrency.table_page_vision: {page_conc}  ->  suggest {rec_pages}")
    print(f"    Whole-page vision calls in flight per PDF (~{_PAGE_VISION_MB} MB each, "
          f"counted in the worker budget above).")
    print("    Each page is a decode-bound call (serverless Qwen3-VL: 40-150 s); 8 in")
    print("    flight finished 8 pages in 150 s vs ~8x that one at a time. Output is identical.")

    # streaming_batch_size holds N documents' extracted text, not their files.
    # Even large labels are a few hundred KB of text, so this is cheap; the
    # config's own note puts 16 docs at ~50 MB.
    rec_batch = 32 if budget >= 1200 else (16 if budget >= 600 else 8)
    print(f"\n  chunking.streaming_batch_size: {batch_size}  ->  suggest {rec_batch}")
    print(f"    Holds N documents' extracted TEXT (~50 MB at 16 docs), so it is")
    print(f"    cheap -- but it CAPS effective concurrency (see the corpus table).")
    if avail < 1200:
        print(f"\n  NOTE: under ~1.2 GB free. Close other applications (an IDE can")
        print(f"    hold 1.5+ GB) before a long paid run.")
    return {"table_extraction": rec_table, "table_page_vision": rec_pages}


def _selected_paths(selection_path: str) -> set[str] | None:
    """Resolved paths of the documents a selection.json marked selected.

    Returns None (meaning "no filter") if the file is missing or malformed --
    sizing the whole corpus is a harmless over-estimate, whereas refusing to
    run would block the mandatory pre-flight gate.
    """
    import json
    from pathlib import Path

    try:
        report = json.loads(Path(selection_path).read_text(encoding="utf-8"))
        chosen = {
            str(Path(d["path"]).resolve())
            for d in report.get("documents", [])
            if d.get("selected")
        }
    except (OSError, ValueError, KeyError) as exc:
        print(f"  (could not read {selection_path}: {exc}; sizing the FULL corpus)")
        return None
    if not chosen:
        print(f"  ({selection_path} selected nothing; sizing the FULL corpus)")
        return None
    return chosen


def analyse_corpus(
    docs_dir: str, batch_size: int, concurrency: int, selection_path: str | None = None
) -> None:
    """Explain how batch size and concurrency interact for THIS corpus.

    streaming_batch_size is a stop-the-world barrier: pipeline_llm awaits each
    batch before loading the next, so windows from later documents do not exist
    yet. Effective concurrency is therefore
        min(concurrency, windows_in_the_current_batch)
    and a semaphore bigger than the batch's window count is simply idle.
    """
    from pathlib import Path

    from backend.app.services.document_io import load_documents
    from backend.app.services.evaluated_summarizer import get_encoder

    print(f"\n\nCorpus plan for {docs_dir}")
    print("  (extracting + tokenising -- may take a minute on a large corpus)")
    enc = get_encoder()
    docs = list(load_documents(Path(docs_dir)))
    if selection_path:
        chosen = _selected_paths(selection_path)
        if chosen is not None:
            before = len(docs)
            docs = [d for d in docs if str(d.path.resolve()) in chosen]
            print(f"  sizing the SELECTED subset only: {len(docs)} of {before} document(s)")
    if not docs:
        print("  no documents found.")
        return
    toks = [len(enc.encode(d.text)) for d in docs]
    print_build_memory(build_memory_check(sum(toks)))
    wins = [max(1, -(-t // 11500)) for t in toks]   # 12k window - 500 overlap
    n, total_w = len(docs), sum(wins)

    print(f"\n  {n} document(s), {sum(toks):,} tokens -> ~{total_w} summarization windows")
    print(f"  largest doc: {max(toks):,} tok ({max(wins)} windows)")

    print(f"\n{'batch_size':>11} {'batches':>8} {'windows/batch':>14} {'effective conc.':>16}  note")
    print("  " + "-" * 68)
    best = batch_size
    for b in sorted({4, 8, 16, 32, n}):
        if b < 1:
            continue
        nb = -(-n // b)
        per = total_w / nb
        eff = min(concurrency, per)
        note = "saturates" if per >= concurrency else f"CAPS concurrency at ~{per:.0f}"
        star = " <- current" if b == batch_size else ""
        print(f"{b:>11} {nb:>8} {per:>14.0f} {eff:>16.0f}  {note}{star}")
        if per >= concurrency and b <= n and (best == batch_size or b < best):
            best = b

    print(f"\n  Current: streaming_batch_size={batch_size}, concurrency.summarization={concurrency}")
    per_now = total_w / max(1, -(-n // batch_size))
    if per_now < concurrency:
        print(f"  -> Only ~{per_now:.0f} windows exist per batch, so {concurrency - per_now:.0f} "
              f"of your {concurrency} concurrency slots sit IDLE.")
        print(f"  -> RECOMMEND chunking.streaming_batch_size: {best} "
              f"(memory cost is small: ~50 MB at 16 docs).")
        print(f"     Raising concurrency alone will NOT help until you do.")
    else:
        print(f"  -> Batch size is not the constraint here; concurrency "
              f"{concurrency} is fully usable.")
    print("\n  Batches are SEQUENTIAL (a barrier), so each batch also runs at the")
    print("  speed of its slowest document -- one 6-window doc holds up its whole batch.")


def db_pool_report(mini_suggestion: int | None) -> None:
    """The THIRD constraint on concurrency, after TPM/RPM and memory.

    The pool cannot outgrow what the server accepts: Supabase free tier in
    SESSION mode caps the whole PROJECT at 15 client connections, shared by
    every process. Measured 2026-09-26, `extract-entities --concurrency 32` lost
    62 of its first 71 chunks to
    `(EMAXCONNSESSION) max clients reached in session mode` -- because the pool
    was GROWN to 32, not because workers held connections.

    Worker concurrency is a separate question. Only stages whose workers hold a
    connection across an LLM call (`_POOL_BOUND_STAGES`) are capped to the pool;
    extraction and artifact generation take a connection only for millisecond
    reads, so they run at their configured concurrency against a small pool.
    """
    try:
        from backend.app.cli.main import _POOL_BOUND_STAGES
        from backend.app.db.engine import configured_pool_ceiling
    except Exception as exc:                                   # pragma: no cover
        print(f"\nDATABASE pool: could not inspect ({exc}); skipping.")
        return

    cfg = get_settings().app_config
    db = (cfg.get("database") or {})
    conc = (cfg.get("concurrency") or {})
    ceiling = configured_pool_ceiling()

    print("\nDATABASE connection pool (the third limit -- NOT a rate limit)")
    dsn = get_settings().database_url or ""
    host = dsn.split("@")[-1].split("/")[0].split(":")[0]
    is_supabase = "supabase" in host
    if is_supabase:
        print("  target: Supabase  ->  SESSION MODE CAPS THE PROJECT AT 15 CLIENTS")
    elif host:
        print("  target: self-hosted / docker  ->  no fixed client cap")

    if ceiling is None:
        derived = min(16, max([4, *(int(v) for v in conc.values()
                                    if isinstance(v, (int, float)) and v)]))
        print("  database.pool_size is UNSET -> pool derived from the largest")
        print(f"  concurrency value: {derived} + {derived} overflow = {derived * 2},")
        print("  and a stage may raise it to 64. Fine on docker; on Supabase set")
        print("  database.pool_size explicitly or a big stage will exceed the cap.")
        cap = None
    else:
        print(f"  database.pool_size {db.get('pool_size')} + max_overflow "
              f"{db.get('max_overflow')} = {ceiling} connections (a HARD ceiling)")
        if is_supabase and ceiling > 15:
            print(f"  *** {ceiling} EXCEEDS the 15-client cap -- lower pool_size ***")
        cap = ceiling

    print("  Pool-capped stages (a worker holds its connection across LLM calls):")
    for k in sorted(_POOL_BOUND_STAGES):
        now = conc.get(k, "(unset)")
        note = ""
        if cap and isinstance(now, int) and now > cap:
            note = f"  -> CAPPED to {cap} at runtime"
        print(f"    concurrency.{k:<22} config {now}{note}")
    if cap and mini_suggestion and mini_suggestion > cap:
        print(f"  NOTE: the rate-limit suggestion above ({mini_suggestion}) exceeds the")
        print(f"  pool ceiling ({cap}), so DB-bound stages will run at {cap} however high")
        print("  you set them. Raising pool_size only helps if the SERVER allows it.")
    print("  NOT capped: summarization, entity_extraction and artifact_generation")
    print("  (their workers hold no DB session while waiting on the LLM, so they share")
    print("  the pool in millisecond slices), and every prune-expand stage, which")
    print("  never touches the database at all.")


_TABLE_KNOBS = ("table_extraction", "table_page_vision")


def _parse_sets(argv: list[str]) -> dict[str, int]:
    """`--set stage=N` pairs (repeatable). Unknown stages are rejected."""
    out: dict[str, int] = {}
    for i, a in enumerate(argv):
        if a == "--set" and i + 1 < len(argv):
            k, _, v = argv[i + 1].partition("=")
            if k not in STAGE_TASKS and k not in _TABLE_KNOBS:
                raise SystemExit(f"--set: unknown stage {k!r}; "
                                 f"one of {sorted([*STAGE_TASKS, *_TABLE_KNOBS])}")
            out[k] = int(v)
    return out


async def main() -> int:
    argv = sys.argv[1:]
    manual = _parse_sets(argv)
    do_apply = "--apply" in argv

    models = _models_in_use()
    if any(p == "deepinfra" for p, _ in models):
        print("This models.yaml routes to DeepInfra. A dedicated deployment is sized by")
        print("GPU memory and throughput, not rate limits -- run instead:")
        print("  uv run python scripts/deepinfra_sizing.py <docs-dir>\n")
    rows = await asyncio.gather(*[probe(p, m) for p, m in models])
    limits = {(r["provider"], r["model"]): r for r in rows}

    print("Provider rate limits (from each provider's own headers)\n")
    print(f"{'provider/model':<34} {'TPM (in/out)':>22} {'RPM':>8}")
    print("-" * 66)
    for r in rows:
        name = f"{r['provider']}/{r['model']}"
        if r.get("error"):
            print(f"{name:<34} {r['error'][:40]}")
            continue
        tok = (f"{r.get('itpm') or '?'}/{r.get('otpm') or '?'}"
               if r.get("itpm") or r.get("otpm") else f"{r.get('tpm') or '?'}")
        print(f"{name:<34} {tok:>22} {r.get('rpm') or '?':>8}")

    structured = "--structured" in argv or bool(
        (get_settings().app_config.get("qa") or {}).get("use_structured_data"))
    sugg = stage_suggestions(limits, structured=structured)
    cur = (get_settings().app_config.get("concurrency") or {})
    print("\nSuggested concurrency per stage (bound by its TIGHTEST task):\n")
    print(f"  {'stage':<22} {'now':>6} {'suggest':>8}   binding task (model)")
    for stage, sg in sugg.items():
        now = cur.get(stage, "unset")
        val = sg["value"] if sg["value"] is not None else "?"
        bind = (f"{sg['task']} ({sg['model']})" if sg.get("task")
                else "no limits known -- keep current")
        mark = ""
        if isinstance(now, int) and isinstance(sg["value"], int):
            mark = " <- raise" if now < sg["value"] // 2 else (
                " <- LOWER" if now > sg["value"] else "")
        print(f"  {stage:<22} {now!s:>6} {val!s:>8}   {bind}{mark}")
        if sg["unknown"]:
            print(f"  {'':<22} {'':>6} {'':>8}   (unprobed: {', '.join(sg['unknown'][:3])})")

    print("\n  Phase-2 stages (" + ", ".join(PHASE2_STAGES) + ") are sized by the")
    print("  RATE LIMIT above like every other stage. The database bounds the POOL,")
    print("  reported below, not their worker count -- except `evaluation`.")
    print("  Sizing uses each task's TYPICAL reply (measured), not its max_tokens")
    print("  ceiling. class_proposal / dedup / table_profile replies run to")
    print("  ~10k+ tokens, and many large calls at once throttle, so those stages are")
    print(f"  capped at {LARGE_CALL_CAP}: raise them INCREMENTALLY and watch for 429s.")
    print("  class_proposal is ~65% of prune-expand cost; dedup ~22%.")
    print("  `evaluation` = questions traced at once (eval-questions, evaluate-queries),")
    print(f"  sized per WHOLE question (~{QUESTIONS_PER_WORKER_MINUTE} questions/min per worker, every call")
    print("  of the parse -> answer chain), then capped to the database pool.")
    print("  `evaluation` " + ("includes" if structured else "leaves out")
          + " the table selector (table_query_select, ~100k-token prompts):"
          + (" structured data is in use." if structured else
             " pass --structured if questions will read data tables."))
    sel = (get_settings().app_config.get("corpus_selection") or {}).get(
        "label_concurrency", 8)
    mini = sugg.get("chunk_classification", {}).get("value")
    if mini:
        print(f"\n  corpus_selection.label_concurrency now {sel}: pass "
              f"--selection-concurrency {mini} to --select-subset runs.")
    print("\nThis buys SPEED, not savings. Wall time falls close to linearly;")
    print("total cost is unchanged because the same tokens are sent either way.")
    print("A higher value does slightly lower the prompt-cache hit rate")
    print("(measured 69% -> 49% going 4 -> 32, about +2% spend).")

    db_pool_report(sugg.get("evaluation", {}).get("value"))

    cfg0 = get_settings().app_config
    mem_sugg = advise_memory(
        int((cfg0.get("chunking") or {}).get("streaming_batch_size", 8)),
        int((cfg0.get("concurrency") or {}).get("table_extraction", 1)),
        int((cfg0.get("concurrency") or {}).get("table_page_vision", 1)),
    )

    if do_apply or manual:
        values = {k: v["value"] for k, v in sugg.items()
                  if do_apply and v["value"] is not None}
        if do_apply:
            values.update(mem_sugg)          # table workers + pages, from free memory
        values.update(manual)
        path = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
        changes = apply_concurrency(path, values)
        print(f"\nWROTE {path.relative_to(path.parent.parent)}:")
        for c in changes or ["(no changes -- already at these values)"]:
            print(f"  {c}")


    # Minimal arg handling: first positional is the corpus, optional
    # --selection <selection.json> narrows it to a chosen subset.
    set_values = {argv[i + 1] for i, a in enumerate(argv)
                  if a == "--set" and i + 1 < len(argv)}
    positional = [a for a in argv if not a.startswith("-") and a not in set_values]
    selection = None
    if "--selection" in sys.argv:
        i = sys.argv.index("--selection")
        if i + 1 < len(sys.argv):
            selection = sys.argv[i + 1]
            if selection in positional:
                positional.remove(selection)

    if positional:
        cfg2 = get_settings().app_config
        analyse_corpus(
            positional[0],
            int((cfg2.get("chunking") or {}).get("streaming_batch_size", 8)),
            int((cfg2.get("concurrency") or {}).get("summarization", 4)),
            selection_path=selection,
        )
    else:
        print("\nTip: pass a documents directory to also size "
              "chunking.streaming_batch_size,\n     which caps effective concurrency: "
              "uv run python scripts/tpm_check.py <docs-dir>")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
