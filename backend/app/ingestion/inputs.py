"""What is in the source folder, before anything is paid for: which files can be
read, about how many tokens they hold, and whether they change during the run."""
from __future__ import annotations

import os
import statistics
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from backend.app.ingestion.control import IngestError
from backend.app.services.document_io import check_extraction_quality, read_text_file
from backend.app.services.token_budget import count_tokens
from backend.app.services.versioning import sha256_of_file

_PAGES = 12  # read from each PDF, spread over the document


def scan(documents: Path) -> list[dict[str, Any]]:
    """Every file below the folder with its hash, token range and status:
    'eligible', 'unsupported' or 'unreadable' (with the reason)."""
    if not documents.is_dir():
        raise IngestError(f"The documents folder {documents} does not exist or is not connected.")
    out = []
    for path in sorted(documents.rglob("*")):
        relative = path.relative_to(documents)
        if not path.is_file() or any(p.startswith(".") for p in relative.parts):
            continue
        kind = path.suffix.lower().lstrip(".") or "none"
        row: dict[str, Any] = {"path": relative.as_posix(), "kind": kind, "sha256": None, "tokens_low": None,
                               "tokens_high": None, "status": "unsupported",
                               "reason": "only .pdf and .txt files can be read", **_stamp(path)}
        out.append(row)
        if kind not in ("pdf", "txt"):
            continue
        try:
            text, row["tokens_low"], row["tokens_high"] = (_sample_pdf if kind == "pdf" else _read_text)(path)
            row["sha256"] = sha256_of_file(path)
            reason = None if text.strip() else "no text was found (a scan without text recognition?)"
            reason = reason or check_extraction_quality(path, text)
        except (OSError, PyPdfError, ValueError, KeyError, TypeError, AttributeError) as exc:
            reason = f"cannot be read: {exc or type(exc).__name__}"
        row["status"], row["reason"] = ("unreadable", reason) if reason else ("eligible", None)
    return out


def _stamp(path: Path) -> dict[str, int]:
    st = path.stat()
    return {"size": st.st_size, "modified_ns": st.st_mtime_ns}


def _read_text(path: Path) -> tuple[str, int, int]:
    text = read_text_file(path)
    n = count_tokens(text)
    return text, n, n


def _sample_pdf(path: Path) -> tuple[str, int, int]:
    reader = PdfReader(str(path))
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("it is protected with a password")
    total = len(reader.pages)
    step = max(1, total / _PAGES)
    chosen = sorted({int(i * step) for i in range(min(_PAGES, total))})
    pages = [reader.pages[i].extract_text() or "" for i in chosen]
    counts = [count_tokens(p) for p in pages]
    if len(counts) < 2 or len(counts) == total:
        return "\n".join(pages), sum(counts), sum(counts)
    mean, error = statistics.mean(counts), 2 * statistics.stdev(counts) / len(counts) ** 0.5
    return "\n".join(pages), int(max(0, mean - error) * total), int((mean + error) * total)


def totals(items: list[dict[str, Any]]) -> dict[str, int]:
    ok = [i for i in items if i["status"] not in ("unsupported", "unreadable")]
    return {"documents": len(ok), "tokens_low": sum(i["tokens_low"] for i in ok),
            "tokens_high": sum(i["tokens_high"] for i in ok),
            "unsupported": sum(i["status"] == "unsupported" for i in items),
            "unreadable": sum(i["status"] == "unreadable" for i in items),
            "pdfs": sum(i["kind"] == "pdf" for i in ok)}


def changed(documents: Path, items: list[dict[str, Any]]) -> list[str]:
    """Eligible files that are gone or have other content than when the run started."""
    out = []
    for i in items:
        if i["status"] in ("unsupported", "unreadable"):
            continue
        path = documents / i["path"]
        try:
            same = _stamp(path) == {"size": i["size"], "modified_ns": i["modified_ns"]} or (
                sha256_of_file(path) == i["sha256"])
        except OSError:
            same = False
        if not same:
            out.append(i["path"])
    return out


def connected(folder: Path) -> bool:
    """False when a drive was unplugged: the folder is gone, or is an empty mount point."""
    try:
        with os.scandir(folder) as entries:
            return next(entries, None) is not None
    except OSError:
        return False
