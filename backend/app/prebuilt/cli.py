"""`cli prebuilt ...`: list the prebuilt ontologies, and the build steps the
engine runs for `ingest start --build-prebuilt <domain>`."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from backend.app.services import supervised


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("prebuilt", help="Prebuilt domain ontologies (list, build steps, approve).")
    s = p.add_subparsers(dest="prebuilt_command", required=True)

    s.add_parser("list", help="The prebuilt ontologies, what they hold and whether they are approved.").set_defaults(
        func=_list)
    d = s.add_parser("detect", help="Whether a documents folder clearly belongs to a prebuilt ontology's domain (free).")
    d.add_argument("documents", type=Path)
    d.set_defaults(func=_detect)

    for name, func, helptext in (
            ("generalize", _generalize, "Keep the generic classes of an expand-only run (free)."),
            ("describe", _describe, "Write fresh descriptions for the kept classes (paid: task class_definition_writer)."),
            ("check", _check, "The copy and name check; writes additions.owl and the kept / dropped lists.")):
        q = s.add_parser(name, help=helptext)
        q.add_argument("--domain", required=True)
        q.add_argument("--output", type=Path, required=True, help="The build's folder (written by every step).")
        if name == "generalize":
            q.add_argument("--expanded", type=Path, required=True, help="The expand-only output folder.")
            q.add_argument("--reviewed", type=Path, help="The ontology folder after its review, when it was changed there.")
        if name in ("generalize", "check"):
            q.add_argument("--documents", type=Path, required=True)
            q.add_argument("--check-sources", type=Path, default=None,
                           help="The SEC concepts and the name files (default: a check-sources folder in or above "
                                "--documents).")
        q.set_defaults(func=func)
    a = s.add_parser("approve", help="After the review: copy additions.owl into the domain and fix its hash.")
    a.add_argument("--domain", required=True)
    a.add_argument("--output", type=Path, required=True)
    a.set_defaults(func=_approve)


def _load(args: argparse.Namespace) -> Any:
    from backend.app.prebuilt import catalog

    return catalog.load(args.domain)


def _list(args: argparse.Namespace) -> int:
    from backend.app.prebuilt import build, catalog

    for p in catalog.available():
        problem = build.verify_approved(p) or "; ".join(catalog.verify_sources(p))
        state = ("approved " + p.approved["date"]) if p.approved else "base only (no classes from a corpus yet)"
        print(f"{p.id}: {p.title} — {state}" + (f" — PROBLEM: {problem}" if problem else ""))
        print(f"  {p.manifest.get('summary', '').strip()}")
    return 0


def _detect(args: argparse.Namespace) -> int:
    from backend.app.prebuilt import catalog, detect
    from backend.app.services.ontology_io import iter_documents

    files = list(iter_documents(args.documents))
    for p in catalog.available():
        f = detect.check(p, files)
        print(f"{p.id}: {'yes' if f.matches else 'no'} — {f.why}")
    return 0


def _generalize(args: argparse.Namespace) -> int:
    from backend.app.prebuilt import build
    from backend.app.prebuilt.catalog import check_folder

    s = build.generalize(_load(args), args.expanded, args.output, args.reviewed,
                         args.check_sources or check_folder(args.documents.resolve()))
    print(json.dumps(s, indent=2))
    supervised.report(folder=str(args.output), **{k: s[k] for k in ("created", "kept", "dropped")})
    return 0


def _router() -> Any:
    from backend.app.services.llm_router import LLMRouter

    return LLMRouter()


def _concurrency() -> int:
    """The run's sized value (concurrency.class_descriptions in its config.yaml).
    Outside a run nothing is sized, so requests go one at a time."""
    from backend.app.core.config import get_settings

    cfg = get_settings().app_config
    return max(1, int((cfg.get("concurrency") or {}).get("class_descriptions") or 1))


def _describe(args: argparse.Namespace) -> int:
    from backend.app.prebuilt import build

    s = asyncio.run(build.describe_kept(_router(), args.output, _concurrency(), _load(args)))
    print(json.dumps(s, indent=2))
    supervised.report(folder=str(args.output), **s)
    return 0 if s["described"] else 1


def _check(args: argparse.Namespace) -> int:
    from backend.app.prebuilt import build
    from backend.app.prebuilt.catalog import check_folder
    from backend.app.services.ontology_io import iter_documents

    documents = list(iter_documents(args.documents))
    root = args.check_sources or check_folder(args.documents.resolve())
    s = asyncio.run(build.check(_load(args), _router(), args.output, documents, _concurrency(), root))
    print(json.dumps(s, indent=2))
    print(f"Kept and dropped classes: {args.output / 'classes.md'}")
    supervised.report(folder=str(args.output), **s)
    return 0


def _approve(args: argparse.Namespace) -> int:
    from backend.app.prebuilt import build

    try:
        a = build.approve(_load(args), args.output)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Approved: {a['classes_added']} classes from the corpus, additions.owl sha256 {a['sha256'][:12]}.")
    return 0
