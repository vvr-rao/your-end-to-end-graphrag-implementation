"""What is in the source folder, before anything is paid for: which files can be
read, about how many tokens they hold, and whether they change during the run.

Every file is listed from its size and date alone. Files are opened only for a
sample: all of them when the corpus is small, otherwise a spread of sizes and
kinds within a file, byte and time budget, from which the rest is estimated.
A link is followed only when it leads to a place inside an approved folder.
"""
from __future__ import annotations

import os
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf.errors import PyPdfError

from backend.app.ingestion.control import IngestError
from backend.app.services.document_io import check_extraction_quality, open_pdf, read_text_file
from backend.app.services.token_budget import count_tokens
from backend.app.services.versioning import sha256_of_file

_PAGES = 12  # read from each PDF, spread over the document
READABLE = ("pdf", "txt")
NOT_USED = ("unsupported", "unreadable", "outside")  # statuses of files a run leaves alone
KNOWN_FILES = 3  # files remembered to recognise the folder's drive


@dataclass(frozen=True)
class SampleLimits:
    """How much of a large corpus is opened to estimate it (`ingestion.sample` in config.yaml)."""
    files: int = 40
    megabytes: float = 200
    seconds: float = 60

    @classmethod
    def from_config(cls, settings: dict[str, Any]) -> SampleLimits:
        given = settings.get("sample") or {}
        return cls(**{k: type(getattr(cls(), k))(v) for k, v in given.items() if k in cls.__dataclass_fields__})


@dataclass
class Survey:
    items: list[dict[str, Any]]
    sample: dict[str, Any] = field(default_factory=dict)  # what was opened, how fast, and the margin


# --- listing -------------------------------------------------------------------


def roots_for(documents: Path, extra: list[str] | None = None) -> list[Path]:
    """The folders a link may lead into: the documents folder and those in
    `ingestion.source_roots`."""
    return [Path(os.path.realpath(p)) for p in [documents, *(extra or [])]]


def inside(path: Path, roots: list[Path]) -> bool:
    real = Path(os.path.realpath(path))
    return any(real == r or r in real.parents for r in roots)


def listing(documents: Path, roots: list[Path] | None = None) -> list[dict[str, Any]]:
    """Every file below the folder, from its size and date only. Hidden files and
    folders are skipped; a link that leads outside `roots` is listed as 'outside'
    and not followed."""
    if not connected(documents):
        raise IngestError(f"The documents folder {documents} does not exist, is empty or is not connected.")
    roots = roots or roots_for(documents)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()  # folders already walked, by their real path: a link loop is walked once

    def walk(folder: Path, relative: Path) -> None:
        real = os.path.realpath(folder)
        if real in seen:
            return
        seen.add(real)
        try:
            # Real entries before links: a folder reached both ways keeps its own path.
            entries = sorted(os.scandir(folder), key=lambda e: (e.is_symlink(), e.name))
        except OSError as exc:
            out.append(_row(relative, None, "unreadable", f"the folder cannot be read: {exc.strerror or exc}"))
            return
        for entry in entries:
            if entry.name.startswith("."):
                continue
            path, rel = Path(entry.path), relative / entry.name
            if entry.is_symlink() and not inside(path, roots):
                out.append(_row(rel, None, "outside", "a link to a place outside the approved folders"))
                continue
            try:
                if entry.is_dir():
                    walk(path, rel)
                elif entry.is_file():
                    st = entry.stat()
                    kind = Path(entry.name).suffix.lower().lstrip(".") or "none"
                    out.append(_row(rel, st, "eligible" if kind in READABLE else "unsupported",
                                    None if kind in READABLE else "only .pdf and .txt files can be read", kind))
            except OSError as exc:
                out.append(_row(rel, None, "unreadable", f"cannot be read: {exc.strerror or exc}"))

    walk(documents, Path())
    return sorted(out, key=lambda r: r["path"])


def _row(rel: Path, st: os.stat_result | None, status: str, reason: str | None, kind: str | None = None
         ) -> dict[str, Any]:
    return {"path": rel.as_posix(), "kind": kind or (rel.suffix.lower().lstrip(".") or "none"), "sha256": None,
            "tokens_low": None, "tokens_high": None, "status": status, "reason": reason,
            "size": st.st_size if st else 0, "modified_ns": st.st_mtime_ns if st else 0}


# --- reading -------------------------------------------------------------------


def survey(documents: Path, roots: list[Path] | None = None, limits: SampleLimits | None = None) -> Survey:
    """The listing, with tokens for every readable file: counted for the files
    opened, estimated for the rest."""
    limits = limits or SampleLimits()
    items = listing(documents, roots)
    readable = [i for i in items if i["status"] == "eligible"]
    if not readable:
        return Survey(items)
    small = len(readable) <= limits.files and sum(i["size"] for i in readable) <= limits.megabytes * 1e6
    chosen = readable if small else _spread(readable, limits.files)
    started, read_bytes, pages, opened = time.monotonic(), 0, 0, []
    for i in chosen:
        if not small and opened and (read_bytes >= limits.megabytes * 1e6
                                     or time.monotonic() - started >= limits.seconds):
            break
        pages += _open(documents / i["path"], i)
        read_bytes += i["size"]
        opened.append(i)
    seconds = max(time.monotonic() - started, 1e-6)
    sample = {"files": len(opened), "of": len(readable), "all": len(opened) == len(readable),
              "megabytes": round(read_bytes / 1e6, 1), "seconds": round(seconds, 1),
              "mb_per_second": round(read_bytes / 1e6 / seconds, 1), "pages_per_second": round(pages / seconds, 1),
              "unreadable": sum(i["status"] == "unreadable" for i in opened)}
    if not sample["all"]:
        sample.update(_estimate_rest(readable, opened))
    return Survey(items, sample)


def scan(documents: Path, roots: list[Path] | None = None, limits: SampleLimits | None = None
         ) -> list[dict[str, Any]]:
    return survey(documents, roots, limits).items


def _spread(readable: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Up to n files over kinds and sizes: the largest of each kind first, then
    evenly spaced through each kind's files ordered by size."""
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for i in sorted(readable, key=lambda i: (i["size"], i["path"])):
        by_kind.setdefault(i["kind"], []).append(i)
    chosen = [files[-1] for files in by_kind.values()]
    for files in by_kind.values():
        share = max(1, round((n - len(by_kind)) * len(files) / len(readable)))
        step = max(1, len(files) / share)
        chosen += [files[int(k * step)] for k in range(min(share, len(files)))]
    out, ids = [], set()
    for i in chosen:
        if id(i) not in ids and len(out) < n:
            ids.add(id(i))
            out.append(i)
    return out


def _open(path: Path, row: dict[str, Any]) -> int:
    """Read the file; set its hash, tokens and status. Returns the pages read."""
    try:
        text, row["tokens_low"], row["tokens_high"], pages = (_sample_pdf if row["kind"] == "pdf" else _read_text)(path)
        row["sha256"] = sha256_of_file(path)
        reason = None if text.strip() else "no text was found (a scan without text recognition?)"
        reason = reason or check_extraction_quality(path, text)
    except (OSError, PyPdfError, ValueError, KeyError, TypeError, AttributeError) as exc:
        reason, pages = f"cannot be read: {exc or type(exc).__name__}", 0
    if reason:
        row["status"], row["reason"] = "unreadable", reason
    return pages


def _estimate_rest(readable: list[dict[str, Any]], opened: list[dict[str, Any]]) -> dict[str, Any]:
    """Tokens of the files not opened, from the tokens per byte of the opened
    files of the same kind: mean +/- two standard errors."""
    rates: dict[str, list[float]] = {}
    for i in opened:
        if i["status"] == "eligible" and i["size"]:
            rates.setdefault(i["kind"], []).append((i["tokens_low"] + i["tokens_high"]) / 2 / i["size"])
    every = [r for rs in rates.values() for r in rs] or [0.25]
    margin = {}
    for kind in {i["kind"] for i in readable}:
        rs = rates.get(kind) or every
        mean = statistics.mean(rs)
        error = 2 * statistics.stdev(rs) / len(rs) ** 0.5 if len(rs) > 1 else mean / 2
        margin[kind] = round(100 * error / mean) if mean else None
        for i in readable:
            if i["kind"] == kind and i["tokens_low"] is None:
                i["tokens_low"], i["tokens_high"] = int(max(0.0, mean - error) * i["size"]), int((mean + error) * i["size"])
    return {"estimated": len(readable) - len(opened), "margin_percent": margin}


def _read_text(path: Path) -> tuple[str, int, int, int]:
    text = read_text_file(path)
    n = count_tokens(text)
    return text, n, n, 0


def _sample_pdf(path: Path) -> tuple[str, int, int, int]:
    with open_pdf(path) as reader:
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("it is protected with a password")
        total = len(reader.pages)
        step = max(1, total / _PAGES)
        chosen = sorted({int(i * step) for i in range(min(_PAGES, total))})
        pages = [reader.pages[i].extract_text() or "" for i in chosen]
    counts = [count_tokens(p) for p in pages]
    if len(counts) < 2 or len(counts) == total:
        return "\n".join(pages), sum(counts), sum(counts), len(chosen)
    mean, error = statistics.mean(counts), 2 * statistics.stdev(counts) / len(counts) ** 0.5
    return "\n".join(pages), int(max(0, mean - error) * total), int((mean + error) * total), len(chosen)


def totals(items: list[dict[str, Any]]) -> dict[str, int]:
    ok = [i for i in items if i["status"] not in NOT_USED]
    return {"documents": len(ok), "tokens_low": sum(i["tokens_low"] or 0 for i in ok),
            "tokens_high": sum(i["tokens_high"] or 0 for i in ok),
            "unsupported": sum(i["status"] == "unsupported" for i in items),
            "unreadable": sum(i["status"] == "unreadable" for i in items),
            "outside": sum(i["status"] == "outside" for i in items),
            "pdfs": sum(i["kind"] == "pdf" for i in ok)}


# --- during the run ------------------------------------------------------------


def changed(documents: Path, items: list[dict[str, Any]], roots: list[Path] | None = None) -> list[str]:
    """Readable files that are gone, have other content than when the run started,
    or now lead outside the approved folders."""
    roots = roots or roots_for(documents)
    out = []
    for i in items:
        if i["status"] in NOT_USED:
            continue
        path = documents / i["path"]
        try:
            same = inside(path, roots) and (
                (path.stat().st_size, path.stat().st_mtime_ns) == (i["size"], i["modified_ns"])
                or (i["sha256"] is not None and sha256_of_file(path) == i["sha256"]))
        except OSError:
            same = False
        if not same:
            out.append(i["path"])
    return out


def marks(folder: Path, items: list[dict[str, Any]]) -> dict[str, Any]:
    """What recognises the folder later: its drive, and a few of its files with
    their size and content (the smallest ones, so hashing them is quick)."""
    usable = sorted((i for i in items if i["status"] not in NOT_USED and i["size"]), key=lambda i: (i["size"], i["path"]))
    known = [{"path": i["path"], "size": i["size"], "sha256": i["sha256"] or sha256_of_file(folder / i["path"])}
             for i in usable[:KNOWN_FILES]]
    return {"device": os.stat(folder).st_dev, "known": known}


def connected(folder: Path, mark: dict[str, Any] | None = None) -> bool:
    """False when a drive was unplugged: the folder is gone, is an empty mount
    point, sits on another drive than when the run started (the empty folder the
    drive was mounted on), or the files it was recognised by are missing."""
    try:
        with os.scandir(folder) as entries:
            if next(entries, None) is None:
                return False
        if mark is None:
            return True
        return os.stat(folder).st_dev == mark["device"] and all((folder / k["path"]).exists() for k in mark["known"])
    except OSError:
        return False


def not_the_same(folder: Path, mark: dict[str, Any]) -> str | None:
    """Why the folder is not the one the run started with, judged by its known
    files' size and content alone; None when they all match."""
    for k in mark["known"]:
        path = folder / k["path"]
        try:
            if path.stat().st_size != k["size"] or sha256_of_file(path) != k["sha256"]:
                return f"{k['path']} has other content than when the run started"
        except OSError:
            return f"{k['path']} is missing"
    return None if mark["known"] else "the run knows no file to recognise it by"


def moved(folder: Path, mark: dict[str, Any]) -> bool:
    """The same files, but on another device number: a network share or a Docker
    Desktop folder mounted again. Only `ingest resume --accept-folder` continues."""
    try:
        return os.stat(folder).st_dev != mark["device"] and not_the_same(folder, mark) is None
    except OSError:
        return False


def accept_folder(folder: Path, mark: dict[str, Any]) -> dict[str, Any]:
    """The mark with the folder's new device, if its known files are the same."""
    if (why := not_the_same(folder, mark)) is not None:
        raise IngestError(f"{folder} is not accepted as the run's folder: {why}.")
    return mark | {"device": os.stat(folder).st_dev}
