"""Fetch a supported domain ontology into source_ontologies/downloaded/<domain>/.

Supported domains: pharma (OCRe), finance (FIBO), manufacturing (OntoCAPE).

Upstream availability was verified live on 2026-07-21 — and it is uneven, which
is exactly why this goes through a registry instead of hardcoded URLs:

  - FIBO (finance): a real, direct, unauthenticated download works —
    https://spec.edmcouncil.org/fibo/ontology/master/latest/prod.rdf.zip
    (verified 200 OK, application/zip, ~1.5 MB of FIBO production RDF/XML).

  - OCRe (pharma): has no stated license, so it is not part of this repo. On
    first use the user has to confirm that they may use it. With a free BioPortal
    key (BIOPORTAL_API_KEY in .env) it is downloaded; without one, pass your own
    copy with --file. The file is kept, with its source, date and hash, and used
    again without asking.

  - OntoCAPE (manufacturing): RWTH Aachen gates the download behind a
    questionnaire form — there is no direct URL. It is NOT bundled in the repo
    (GPL + form-gated), so the user must supply it themselves; this script prints
    where to place the zip.

FIBO is also included in the repo (source_ontologies/finance_ontologies/), so a
clean clone can build that domain when the download is unavailable. Downloaded
files land under source_ontologies/downloaded/<domain>/ (gitignored).

Usage:
    python source_ontologies/fetch_ontology.py finance
    python source_ontologies/fetch_ontology.py pharma --accept-license
    python source_ontologies/fetch_ontology.py pharma --accept-license --file OCRe.zip
    python source_ontologies/fetch_ontology.py manufacturing  # vendored (form-gated upstream)

Prints the path to the ontology file ready to pass to `merge --ontology`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from download_ontology import download_ontology, hide_keys  # noqa: E402

HERE = Path(__file__).parent
DOWNLOADED = HERE / "downloaded"
SOURCE_RECORD = "source.json"

REGISTRY: dict[str, dict] = {
    "finance": {
        "name": "FIBO",
        "method": "direct",
        # Verified 2026-07-21: 200 OK, application/zip. merge accepts .zip directly.
        "url": "https://spec.edmcouncil.org/fibo/ontology/master/latest/prod.rdf.zip",
        "vendored": "finance_ontologies/prod.rdf.zip",
    },
    "pharma": {
        "name": "OCRe",
        "method": "bioportal",
        "bioportal_acronym": "OCRE",
        "page": "https://bioportal.bioontology.org/ontologies/OCRE",
        "license_note": "OCRe has no stated license. Check that you may use it.",
    },
    "manufacturing": {
        "name": "OntoCAPE",
        "method": "gated",
        "form_url": "https://www.avt.rwth-aachen.de/cms/avt/forschung/sonstiges/software/~ipts/ontocape/?lidx=1",
        "vendored": "manufacturing_supplychain_ontologies/OntoCAPE_domain+ontology.zip",
        "note": ("RWTH Aachen requires filling out a questionnaire before download; "
                 "there is no direct URL."),
    },
}

# Friendly aliases so callers can say what they mean.
ALIASES = {
    "fibo": "finance", "financial": "finance",
    "ocre": "pharma", "clinical": "pharma", "pharmaceutical": "pharma",
    "ontocape": "manufacturing", "manufacturing_supplychain": "manufacturing",
    "supplychain": "manufacturing", "supply_chain": "manufacturing",
}


def _use_vendored(cfg: dict, dest: Path) -> Path:
    src = HERE / cfg["vendored"]
    if not src.exists():
        # No live download AND no local copy. Give the user an actionable path
        # instead of a bare traceback -- this is the expected state for OntoCAPE,
        # which we deliberately do not ship (GPL + RWTH form-gated).
        if cfg.get("form_url"):
            hint = (f"It is not bundled in this repo. Request it from "
                    f"{cfg['form_url']}, then place the zip at:\n    {src}\nand re-run.")
        else:
            hint = f"Place a copy at:\n    {src}\nand re-run."
        raise SystemExit(
            f"[fetch] {cfg['name']}: no source available -- no live download and "
            f"no local copy.\n{hint}")
    out = dest / src.name
    shutil.copy2(src, out)
    print(f"[fetch] {cfg['name']}: using vendored copy -> {out}")
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _saved(dest: Path) -> Path | None:
    """The file from an earlier confirmed fetch, if it is still the same."""
    record = dest / SOURCE_RECORD
    if not record.exists():
        return None
    info = json.loads(record.read_text(encoding="utf-8"))
    path = dest / info["file"]
    return path if path.exists() and _sha256(path) == info["sha256"] else None


def _confirm(cfg: dict, accept: bool) -> None:
    print(f"[fetch] {cfg['license_note']}")
    if accept:
        return
    if sys.stdin is not None and sys.stdin.isatty():
        if input("Do you want to use it? [y/N] ").strip().lower() in ("y", "yes"):
            return
        raise SystemExit(f"[fetch] {cfg['name']}: not confirmed; nothing was fetched.")
    raise SystemExit(f"[fetch] {cfg['name']}: confirm by running the command again with --accept-license. "
                     f"Nothing was fetched.")


def _fetch_licensed(cfg: dict, dest: Path, apikey: str | None, accept: bool, own_file: Path | None) -> Path:
    """An ontology we may not distribute: the user confirms, then downloads it
    with their own key or supplies a copy. Never replaced by anything else."""
    name = cfg["name"]
    if own_file is None and (saved := _saved(dest)):
        print(f"[fetch] {name}: using the copy confirmed earlier -> {saved}. {cfg['license_note']}")
        return saved
    _confirm(cfg, accept)
    if own_file is not None:
        if own_file.suffix.lower() not in (".owl", ".rdf", ".ttl", ".xml", ".zip") or not own_file.is_file():
            raise SystemExit(f"[fetch] {own_file} is not an ontology file (.owl, .rdf, .ttl, .xml or .zip).")
        out, source = dest / own_file.name, "supplied by the user"
        if own_file.resolve() != out.resolve():
            shutil.copy2(own_file, out)
    elif apikey:
        source = f"https://data.bioontology.org/ontologies/{cfg['bioportal_acronym']}/download?download_format=rdf"
        try:
            out = download_ontology(source, str(dest), filename=f"{name}.rdf",
                                    headers={"Authorization": f"apikey token={apikey}"})
        except Exception as exc:
            raise SystemExit(f"[fetch] {name}: the BioPortal download failed "
                             f"({hide_keys(exc).replace(apikey, '***')}). Check BIOPORTAL_API_KEY in .env, or pass "
                             f"your own copy with --file. Nothing was fetched.") from None
    else:
        raise SystemExit(
            f"[fetch] {name} is not part of this repo. Either\n"
            f"  - create a free account at https://bioportal.bioontology.org, copy the API key from your account page "
            f"into .env as BIOPORTAL_API_KEY, and run this again; or\n"
            f"  - download it yourself from {cfg['page']} and pass it with --file <path>.\nNothing was fetched.")
    (dest / SOURCE_RECORD).write_text(json.dumps({
        "name": name, "file": out.name, "source": source, "sha256": _sha256(out),
        "fetched_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "license_note": cfg["license_note"], "confirmed_by_user": True,
    }, indent=2), encoding="utf-8")
    print(f"[fetch] {name}: ready -> {out}")
    return out


def fetch(domain: str, dest_root: Path | None = None, apikey: str | None = None, *,
          accept_license: bool = False, own_file: Path | None = None) -> Path:
    """Fetch the ontology for `domain`; return the path to the ready-to-merge file.

    FIBO is downloaded, or taken from the repo when that fails. OCRe needs the
    user's confirmation (`accept_license`, or a question on a terminal) and
    their BioPortal key or their own file. OntoCAPE has to be supplied.
    """
    key = ALIASES.get(domain, domain)
    if key not in REGISTRY:
        raise KeyError(f"unknown domain '{domain}'. Known: {', '.join(REGISTRY)} "
                       f"(aliases: {', '.join(ALIASES)})")
    cfg = REGISTRY[key]
    dest = (dest_root or DOWNLOADED) / key
    dest.mkdir(parents=True, exist_ok=True)

    method = cfg["method"]
    if method == "direct":
        try:
            out = download_ontology(cfg["url"], str(dest))
            print(f"[fetch] {cfg['name']}: downloaded {cfg['url']} -> {out}")
            return out
        except Exception as exc:  # network down / URL moved -> vendored
            print(f"[fetch] {cfg['name']}: live download failed ({exc}); falling back.")
            return _use_vendored(cfg, dest)

    if method == "bioportal":
        return _fetch_licensed(cfg, dest, apikey or os.environ.get("BIOPORTAL_API_KEY"), accept_license, own_file)

    if method == "gated":
        print(f"[fetch] {cfg['name']}: {cfg['note']}")
        print(f"[fetch] {cfg['name']}: to refresh, request it at {cfg['form_url']}")
        return _use_vendored(cfg, dest)

    raise ValueError(f"unknown method '{method}' for {cfg['name']}")


def add_license_flags(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--accept-license", action="store_true",
                    help="For OCRe (pharma), which has no stated license: confirm that you may use it.")
    ap.add_argument("--file", type=Path, default=None,
                    help="For OCRe (pharma): your own copy, used instead of the download.")


def load_env() -> None:
    """Make BIOPORTAL_API_KEY from .env available to this process only."""
    from dotenv import load_dotenv

    env = Path(os.environ.get("YEGI_ENV_FILE", HERE.parent / ".env"))
    if env.is_file():
        load_dotenv(env, override=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch a supported domain ontology.")
    ap.add_argument("domain", help="pharma | finance | manufacturing (aliases accepted)")
    ap.add_argument("--dest-root", type=Path, default=None,
                    help="Override the download root (default: source_ontologies/downloaded/).")
    add_license_flags(ap)
    args = ap.parse_args()
    load_env()
    path = fetch(args.domain, dest_root=args.dest_root, accept_license=args.accept_license, own_file=args.file)
    # Final line is JUST the path, so callers can capture it.
    print(path)


if __name__ == "__main__":
    main()
