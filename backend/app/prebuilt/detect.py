"""Whether a sample of the documents is clearly of a prebuilt ontology's domain.

CHOOSE FOR ME suggests a prebuilt ontology only when this says so, and says
why. Free: reads a few pages of up to `detect.sample_documents` files and
looks for the manifest's signals (e.g. "form 10-k", "statement of cash flows").
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.app.prebuilt.catalog import Prebuilt


@dataclass
class Finding:
    domain: str
    title: str
    matches: bool
    sampled: int = 0
    hits: int = 0  # sampled documents with enough signals
    examples: dict[str, list[str]] = field(default_factory=dict)  # file -> signals found
    kind: str = "domain"  # manifest detect.reads_like, e.g. "financial filings or reports"

    @property
    def why(self) -> str:
        if not self.sampled:
            return "no readable document to look at"
        shown = "; ".join(f"{name}: {', '.join(s[:3])}" for name, s in list(self.examples.items())[:3])
        return (f"{self.hits} of {self.sampled} sampled documents read like {self.kind}"
                + (f" ({shown})" if shown else ""))


def _pages(path: Path, n: int) -> str:
    from backend.app.services.document_io import open_pdf, read_text_file

    if path.suffix.lower() != ".pdf":
        return read_text_file(path)[:60_000]
    with open_pdf(path) as reader:
        if reader.is_encrypted and not reader.decrypt(""):
            return ""
        total = len(reader.pages)
        first = list(range(min(n, total)))
        spread = [int(i * total / (2 * n)) for i in range(2 * n)] if total > n else []
        return "\n".join(reader.pages[i].extract_text() or "" for i in sorted(set(first + spread)))


def sample(files: list[Path], n: int) -> list[Path]:
    """Up to n files spread over the list (sorted by name for repeatability)."""
    files = sorted(files)
    if len(files) <= n:
        return files
    step = len(files) / n
    return [files[int(i * step)] for i in range(n)]


def check(p: Prebuilt, files: list[Path]) -> Finding:
    d: dict[str, Any] = p.manifest.get("detect") or {}
    signals = [s.lower() for s in d.get("signals") or []]
    f = Finding(p.id, p.title, False, kind=str(d.get("reads_like") or "documents of this domain"))
    for path in sample(files, int(d.get("sample_documents", 10))):
        try:
            text = " ".join(_pages(path, int(d.get("pages_per_document", 3))).lower().split())
        except Exception:
            continue
        if not text.strip():
            continue
        f.sampled += 1
        found = [s for s in signals if s in text]
        if len(found) >= int(d.get("min_signals", 2)):
            f.hits += 1
            f.examples[path.name] = found
    f.matches = bool(f.sampled) and f.hits / f.sampled >= float(d.get("min_share", 0.6))
    return f
