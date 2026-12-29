"""Writes THIRD_PARTY_NOTICES for one image from what the image contains, while
it is built (backend/Dockerfile, frontend/Dockerfile). Standard library only.

    python third_party_notices.py --image chat --site-packages /opt/venv/lib/python3.12/site-packages \\
        --dpkg /var/lib/dpkg/status --yegi-code /app --out /THIRD_PARTY_NOTICES

Lists every Python, Debian, Alpine and npm package with its version, license
and source, records the option used for multi-licensed packages (choices.json),
and appends the full texts of the LGPL and MPL licenses in use.

Exits 1, which fails the image build, when:
- a package outside the base system (Python, npm) is GPL-only, AGPL, SSPL or
  BUSL, or its license is unknown;
- a multi-licensed package has no recorded choice, or one that is not offered;
- a file of Owlready2's bundled reasoners (Pellet, HermiT) is in the image;
- a file of an LGPL or MPL package differs from what the package installed
  (its RECORD hashes), or one of its files is also in YEGI's own code.
Debian and Alpine packages are the base system (glibc, bash and the like):
listed, never refused.
"""
from __future__ import annotations

import argparse
import base64
import csv
import email.parser
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFUSED = re.compile(r"AGPL|Affero|SSPL|Server Side Public|BUSL|Business Source|Commons Clause", re.I)
LGPL = re.compile(r"LGPL|Lesser General Public|Library General Public", re.I)
MPL = re.compile(r"MPL|Mozilla Public", re.I)
REASONERS = ("owlready2/pellet/", "owlready2/hermit/")
CLASSIFIERS = {  # license classifier -> SPDX id
    "MIT License": "MIT", "Apache Software License": "Apache-2.0", "BSD License": "BSD",
    "ISC License (ISCL)": "ISC", "Python Software Foundation License": "PSF-2.0", "The Unlicense (Unlicense)": "Unlicense",
    "Mozilla Public License 1.1 (MPL 1.1)": "MPL-1.1", "Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "GNU Lesser General Public License v2 (LGPLv2)": "LGPL-2.1-only",
    "GNU Lesser General Public License v2 or later (LGPLv2+)": "LGPL-2.1-or-later",
    "GNU Lesser General Public License v3 (LGPLv3)": "LGPL-3.0-only",
    "GNU Lesser General Public License v3 or later (LGPLv3+)": "LGPL-3.0-or-later",
    "GNU General Public License v2 (GPLv2)": "GPL-2.0-only", "GNU General Public License v2 or later (GPLv2+)": "GPL-2.0-or-later",
    "GNU General Public License v3 (GPLv3)": "GPL-3.0-only", "GNU General Public License v3 or later (GPLv3+)": "GPL-3.0-or-later",
    "GNU Affero General Public License v3": "AGPL-3.0-only",
}


def texts_for(expression: str) -> list[str]:
    """The full license texts (files in texts/) a license expression needs."""
    out = []
    if re.search(r"LGPL-?2|LGPLv2|Lesser General Public License v2|Library General Public", expression, re.I):
        out.append("LGPL-2.1-only")
    if re.search(r"LGPL-?3|LGPLv3|Lesser General Public License v3", expression, re.I):
        out += ["LGPL-3.0-only", "GPL-3.0-only"]  # LGPL-3.0 adds terms to GPL-3.0, which it refers to
    if re.search(r"MPL-?1\.1|MPL 1\.1|Mozilla Public License 1\.1", expression, re.I):
        out.append("MPL-1.1")
    if re.search(r"MPL-?2|MPL 2|Mozilla Public License 2", expression, re.I):
        out.append("MPL-2.0")
    return out


def refused(expression: str) -> str | None:
    """Why a license (the one used) cannot be in an image, or None."""
    if REFUSED.search(expression):
        return "AGPL, SSPL, BUSL or Commons Clause"
    rest = re.sub(r"LGPL\S*|(GNU )?(Lesser|Library) General Public License[^,;)]*", "", expression, flags=re.I)
    if re.search(r"GPL|General Public License", rest, re.I):
        return "GPL-only"  # the GPL applies, with no lesser license on offer
    return None


# --- Python -------------------------------------------------------------------------------------

def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def python_packages(site: Path, choices: dict, problems: list[str]) -> list[dict]:
    out = []
    for dist in sorted(site.glob("*.dist-info"), key=lambda p: p.name.lower()):
        meta = email.parser.Parser().parsestr((dist / "METADATA").read_text(encoding="utf-8", errors="replace"),
                                              headersonly=True)
        name, version = meta.get("Name", dist.name), meta.get("Version", "")
        expression = (meta.get("License-Expression") or "").strip()
        field = (meta.get("License") or "").strip()
        field = field.splitlines()[0][:120] if field and len(field) < 400 else ""  # some packages paste the whole text
        classifiers = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
        ids = [CLASSIFIERS.get(c, c) for c in classifiers if c != "OSI Approved"]
        offered = expression or field or " OR ".join(ids)
        multi = bool(re.search(r"\bOR\b", expression or field)) or (not expression and len(set(ids)) > 1)
        choice = choices.get(_normalise(name))
        if multi:
            if not choice:
                problems.append(f"{name} is offered under {offered or ids}: record the license used in choices.json")
                used = offered
            else:
                used = choice["use"]
                options = " ".join([expression, field, *ids])
                if not all(token.lower() in options.lower() for token in re.findall(r"[A-Za-z0-9.+-]+", used)
                           if token not in ("AND", "OR", "WITH")):
                    problems.append(f"{name}: the recorded choice {used} is not among its options ({options})")
        else:
            used = offered
        files = sorted(str(p) for p in dist.rglob("*") if p.is_file() and re.search(r"licen[cs]e|copying|notice",
                                                                                      p.name, re.I))
        if not used and choice:  # no license in the metadata: recorded after its license file was read
            text = "".join(Path(f).read_text(encoding="utf-8", errors="replace") for f in files)
            if choice.get("check") and choice["check"] in text:
                used, multi, offered = choice["use"], True, "not stated in its metadata"
            else:
                problems.append(f"{name}: its license files no longer match what choices.json records")
        if not used:
            problems.append(f"{name} {version}: no license in its metadata; check it and record it in choices.json")
        elif (why := refused(used)):
            problems.append(f"{name} {version} is {why} ({used})")
        urls = dict(u.split(", ", 1) for u in meta.get_all("Project-URL") or [] if ", " in u)
        source = next((urls[k] for k in urls if k.lower() in ("source", "source code", "repository", "code", "github")),
                      None) or meta.get("Home-page") or next(iter(urls.values()), None) \
            or f"https://pypi.org/project/{name}/{version}/"
        out.append({"name": name, "version": version, "offered": offered, "used": used,
                    "chosen": choice.get("why") if multi and choice else None, "source": source,
                    "license_files": files, "dist": dist})
    return out


def _record_check(site: Path, pkg: dict, problems: list[str]) -> tuple[int, set[str]]:
    """Compares the package's files with its RECORD. Returns (removed reasoner
    files, sha256 of its files) for the copy check."""
    removed, hashes = 0, set()
    record = pkg["dist"] / "RECORD"
    if not record.exists():
        problems.append(f"{pkg['name']}: no RECORD, so it cannot be shown to be unmodified")
        return 0, hashes
    for row in csv.reader(record.read_text(encoding="utf-8").splitlines()):
        if len(row) < 2 or not row[1].startswith("sha256="):
            continue
        path = (site / row[0]).resolve()
        if not path.exists():
            if any(r in row[0] for r in REASONERS):
                removed += 1
            else:
                problems.append(f"{pkg['name']}: {row[0]} is missing")
            continue
        data = path.read_bytes()
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        if digest != row[1][7:]:
            problems.append(f"{pkg['name']}: {row[0]} differs from the installed package")
        if len(data) >= 200:  # small files (an empty __init__.py) are alike by chance
            hashes.add(hashlib.sha256(data).hexdigest())
    return removed, hashes


# --- Debian and Alpine (the base system) ---------------------------------------------------------

def debian_packages(status: Path, docs: Path) -> list[dict]:
    out = []
    for block in status.read_text(encoding="utf-8", errors="replace").split("\n\n"):
        f = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line and not line.startswith(" "))
        if not f.get("Package") or "installed" not in f.get("Status", ""):
            continue
        name, version = f["Package"], f.get("Version", "")
        src = f.get("Source", name)
        src_name, _, src_version = src.partition(" ")
        src_version = src_version.strip("()") or version
        copyright_file = docs / name / "copyright"
        licenses = []
        if copyright_file.exists():
            text = copyright_file.read_text(encoding="utf-8", errors="replace")
            licenses = sorted({m.strip() for m in re.findall(r"^License:\s*(\S[^\n]*)", text, re.M)})
        out.append({"name": name, "version": version, "used": ", ".join(licenses) if licenses else
                    f"see {copyright_file}", "source": f"https://sources.debian.org/src/{src_name}/{src_version}/",
                    "license_files": [str(copyright_file)] if copyright_file.exists() else []})
    return sorted(out, key=lambda p: p["name"])


def alpine_packages(installed: Path) -> list[dict]:
    out, pkg = [], {}
    for line in installed.read_text(encoding="utf-8", errors="replace").splitlines() + [""]:
        if not line:
            if pkg.get("P"):
                out.append({"name": pkg["P"], "version": pkg.get("V", ""), "used": pkg.get("L", "not stated"),
                            "source": f"https://gitlab.alpinelinux.org/alpine/aports/-/tree/master/main/{pkg.get('o', pkg['P'])}"
                                      + (f" (upstream: {pkg['U']})" if pkg.get("U") else ""), "license_files": []})
            pkg = {}
        elif len(line) > 2 and line[1] == ":":
            pkg[line[0]] = line[2:]
    return sorted(out, key=lambda p: p["name"])


# --- npm (bundled into the UI) -------------------------------------------------------------------

def npm_packages(listing: Path, choices: dict, problems: list[str]) -> list[dict]:
    out = []
    for p in json.loads(listing.read_text(encoding="utf-8")):
        used = p.get("license") or ""
        if re.search(r"\bOR\b", used):
            choice = choices.get(p["name"].lower())
            if not choice:
                problems.append(f"npm {p['name']} is offered under {used}: record the license used in choices.json")
            else:
                used = choice["use"]
        if not used:
            problems.append(f"npm {p['name']} {p['version']}: no license stated")
        elif (why := refused(used)):
            problems.append(f"npm {p['name']} {p['version']} is {why} ({used})")
        out.append({"name": p["name"], "version": p["version"], "used": used, "source": p.get("source") or
                    f"https://www.npmjs.com/package/{p['name']}/v/{p['version']}", "text": p.get("text") or ""})
    return out


# --- YEGI's own code ----------------------------------------------------------------------------

def yegi_code_check(roots: list[Path], copyleft_hashes: set[str], problems: list[str]) -> int:
    """No file of an LGPL or MPL package in YEGI's code, and no such license header there."""
    checked = 0
    for root in roots:
        for f in root.rglob("*"):
            if not f.is_file() or "site-packages" in f.parts:
                continue
            data = f.read_bytes()
            checked += 1
            if hashlib.sha256(data).hexdigest() in copyleft_hashes:
                problems.append(f"{f} is a copy of a file of an LGPL or MPL package")
            if f.suffix in (".py", ".js", ".ts", ".tsx", ".sh") and re.search(
                    rb"GNU Lesser General Public License|Mozilla Public License|GNU Library General Public", data):
                problems.append(f"{f} carries an LGPL or MPL license header")
    return checked


# --- Writing ------------------------------------------------------------------------------------

def write(args: argparse.Namespace) -> int:
    choices = {k: v for k, v in json.loads((HERE / "choices.json").read_text(encoding="utf-8")).items()
               if not k.startswith("_")}
    problems: list[str] = []
    sections: list[tuple[str, list[dict]]] = []
    notes: list[str] = []
    copyleft_hashes: set[str] = set()
    if args.site_packages:
        site = Path(args.site_packages)
        py = python_packages(site, choices, problems)
        removed = 0
        for p in py:
            if LGPL.search(p["used"]) or MPL.search(p["used"]):
                n, hashes = _record_check(site, p, problems)
                removed += n
                copyleft_hashes |= hashes
                p["unmodified"] = True
        reasoner_files = [str(f) for r in REASONERS for f in (site / r).rglob("*") if f.is_file()]
        if reasoner_files:
            problems.append(f"{len(reasoner_files)} files of Owlready2's bundled reasoners (Pellet, HermiT) are in "
                            f"the image, e.g. {reasoner_files[0]}")
        sections.append((f"Python packages ({len(py)}), installed in {site}", py))
        notes.append(f"Owlready2: the files of its bundled Pellet and HermiT reasoners ({removed}) are not in this "
                     "image; YEGI never runs them. Owlready2's own files are as installed.")
        notes.append("LGPL and MPL Python packages are installed unmodified: every file is checked against the "
                     "SHA-256 hashes in the package's RECORD when the image is built.")
    if args.dpkg:
        sections.append(("Debian packages: the base system of the image", debian_packages(Path(args.dpkg), Path(args.docs))))
    if args.apk:
        sections.append(("Alpine packages: the base system of the image", alpine_packages(Path(args.apk))))
    if args.npm:
        sections.append(("npm packages bundled into the web app", npm_packages(Path(args.npm), choices, problems)))
    if args.yegi_code:
        roots = [Path(r) for r in args.yegi_code]
        checked = yegi_code_check(roots, copyleft_hashes, problems)
        notes.append(f"YEGI's own code ({checked} files under {', '.join(map(str, roots))}) holds no copy of a file of "
                     "an LGPL or MPL package and no LGPL or MPL license header.")

    if problems:
        print("THIRD_PARTY_NOTICES: the image cannot be built:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1

    lines = [f"THIRD-PARTY NOTICES: the YEGI {args.image} image", "",
             "YEGI is licensed under the Apache License 2.0: see LICENSE and NOTICE next to this file.",
             "This file was written while the image was built, from the packages the image contains.", ""]
    needed: dict[str, list[str]] = {}
    for title, pkgs in sections:
        lines += ["=" * 78, title, "=" * 78, ""]
        for p in pkgs:
            lines.append(f"{p['name']} {p['version']}")
            if p.get("chosen"):
                lines.append(f"  License used: {p['used']} (offered: {p['offered']}). {p['chosen']}")
            else:
                lines.append(f"  License: {p['used']}")
            lines.append(f"  Source: {p['source']}")
            if p.get("license_files"):
                lines.append(f"  License files in the image: {', '.join(p['license_files'])}")
            for t in texts_for(p["used"]):
                needed.setdefault(t, []).append(p["name"])
            if p.get("text"):
                lines += ["  License text:", *("    " + x for x in p["text"].strip().splitlines())]
            lines.append("")
    prebuilt = getattr(args, "prebuilt", None)
    for folder in sorted(Path(prebuilt).glob("*/LICENSES.txt")) if prebuilt else []:
        # Prebuilt ontologies (FIBO, OMG Commons, ...): their own licences and every copyright holder.
        lines += ["=" * 78, f"Prebuilt ontology: {folder.parent.name} (shipped in this image)", "=" * 78, "",
                  folder.read_text(encoding="utf-8").rstrip(), ""]
    lines += ["=" * 78, "Notes", "=" * 78, "", *(f"- {n}" for n in notes), ""]
    if needed:
        lines += ["=" * 78, "Full texts of the LGPL and MPL licenses used above", "=" * 78, ""]
        for t in ("LGPL-2.1-only", "LGPL-3.0-only", "GPL-3.0-only", "MPL-1.1", "MPL-2.0"):
            if t in needed:
                users = sorted(set(needed[t]))
                why = " (the LGPL-3.0 refers to it)" if t == "GPL-3.0-only" else ""
                lines += ["-" * 78, f"{t}{why}: used by {', '.join(users[:12])}"
                          + (f" and {len(users) - 12} more" if len(users) > 12 else ""), "-" * 78, "",
                          (HERE / "texts" / f"{t}.txt").read_text(encoding="utf-8").rstrip(), ""]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    counts = ", ".join(f"{len(p)} {t.split(' ')[0]}" for t, p in sections)
    print(f"THIRD_PARTY_NOTICES for {args.image}: {counts}; full texts: {', '.join(needed) or 'none'}")
    return 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--site-packages")
    p.add_argument("--dpkg")
    p.add_argument("--docs", default="/usr/share/doc")
    p.add_argument("--apk")
    p.add_argument("--npm")
    p.add_argument("--yegi-code", nargs="*")
    p.add_argument("--prebuilt", help="The prebuilt_ontologies folder: each domain's LICENSES.txt is added.")
    sys.exit(write(p.parse_args()))


if __name__ == "__main__":
    main()
