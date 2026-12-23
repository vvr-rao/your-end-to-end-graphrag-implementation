"""Checks a built image's files from outside (no Python needed in the image):

    python -m backend.tests.containers.image_check IMAGE --report report.json

Fails when the image holds OCRe (a file name, or an address under
purl.org/net/OCRe), Owlready2's Pellet or HermiT reasoners, keys or tests, or
lacks LICENSE and NOTICE, or when a Python package's license is one we cannot
ship (AGPL, SSPL, BUSL, Commons Clause, or GPL without a lesser alternative).
The report lists every Python and system package with its license, for the
license review before images are published.
"""
from __future__ import annotations

import argparse
import email.parser
import io
import json
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import IO

OCRE_NAME = re.compile(r"(?i)(^|[^a-z])ocre([^a-z]|$)")
OCRE_ADDRESS = b"purl.org/net/OCRe"
REASONERS = ("owlready2/pellet/", "owlready2/hermit/")
NEVER = (re.compile(r"(^|/)\.env($|\.)"), re.compile(r"^app/backend/tests/"), re.compile(r"^app/source_documents/"),
         re.compile(r"^app/config/(config|models)\.yaml$"))
NEVER_PACKAGES = {"weasyprint"}  # optional extra (sec-pdf) for the SEC downloader only
REFUSED = re.compile(r"AGPL|Affero|SSPL|Server Side Public|BUSL|Business Source|Commons Clause", re.I)
GPL = re.compile(r"\bGPL|General Public License", re.I)
LESSER = re.compile(r"LGPL|Lesser|Library General|MPL|Mozilla|MIT|BSD|Apache|ISC|PSF|Python Software", re.I)
# Where ontology content can be: data files, archives and the UI's own files.
# Not program code (.py): it may name the address in a comment, which is no copy of OCRe.
DATA = (".owl", ".rdf", ".ttl", ".nt", ".n3", ".owx", ".xml", ".json", ".jsonld", ".txt", ".csv", ".yaml", ".yml",
        ".html", ".js")


def scan(path: str, data: bytes) -> list[str]:
    """Problems in one file: OCRe's address in a data file, or OCRe inside an archive."""
    name = path.rsplit("/", 1)[-1].lower()
    if name.endswith(".zip"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                return [f"OCRe inside /{path}: {m}" for m in z.namelist()
                        if any(OCRE_NAME.search(part) for part in m.split("/")) or OCRE_ADDRESS in z.read(m)]
        except zipfile.BadZipFile:
            return []
    return [f"OCRe address inside /{path}"] if name.endswith(DATA) and OCRE_ADDRESS in data else []


def _license(meta: str) -> str:
    m = email.parser.Parser().parsestr(meta, headersonly=True)
    expression = (m.get("License-Expression") or "").strip()
    classifiers = [c.split("::")[-1].strip() for c in m.get_all("Classifier") or [] if c.startswith("License ::")]
    text = (m.get("License") or "").strip().splitlines()[0][:80] if m.get("License") else ""
    return expression or "; ".join(classifiers) or text or "UNKNOWN"


def _dpkg(f: IO[bytes]) -> list[dict[str, str]]:
    out = []
    for block in f.read().decode("utf-8", "replace").split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line and not line.startswith(" "))
        if fields.get("Package") and "installed" in fields.get("Status", ""):
            out.append({"name": fields["Package"], "version": fields.get("Version", "")})
    return out


def _apk(f: IO[bytes]) -> list[dict[str, str]]:
    out, pkg = [], {}
    for line in f.read().decode("utf-8", "replace").splitlines():
        if not line:
            if pkg:
                out.append(pkg)
            pkg = {}
        elif line[:2] in ("P:", "V:", "L:"):
            pkg[{"P:": "name", "V:": "version", "L:": "license"}[line[:2]]] = line[2:]
    return out + ([pkg] if pkg else [])


def check(image: str) -> dict:
    container = subprocess.run(["docker", "create", image], capture_output=True, text=True, check=True).stdout.strip()
    problems: list[str] = []
    python_packages: list[dict[str, str]] = []
    system_packages: list[dict[str, str]] = []
    found = {"LICENSE": False, "NOTICE": False, "THIRD_PARTY_NOTICES": False}
    files = 0
    try:
        export = subprocess.Popen(["docker", "export", container], stdout=subprocess.PIPE)
        with tarfile.open(fileobj=export.stdout, mode="r|") as tar:
            for member in tar:
                path = member.name.lstrip("./")
                files += 1
                if member.isdir():
                    continue
                name = path.rsplit("/", 1)[-1]
                if name in found and (path.startswith("app/") or path.startswith("usr/share/licenses/yegi/")):
                    found[name] = True
                if any(OCRE_NAME.search(part) for part in path.split("/")):
                    problems.append(f"OCRe file: /{path}")
                if any(r in path + "/" for r in REASONERS):
                    problems.append(f"reasoner bundled with Owlready2: /{path}")
                    continue
                if any(p.search(path) for p in NEVER):
                    problems.append(f"must not be in an image: /{path}")
                if not member.isfile():
                    continue
                f = tar.extractfile(member)
                if f is None:
                    continue
                if path.endswith(".dist-info/METADATA"):
                    meta = f.read().decode("utf-8", "replace")
                    head = email.parser.Parser().parsestr(meta, headersonly=True)
                    python_packages.append({"name": head.get("Name", ""), "version": head.get("Version", ""),
                                            "license": _license(meta)})
                elif path == "var/lib/dpkg/status":
                    system_packages += _dpkg(f)
                elif path == "lib/apk/db/installed":
                    system_packages += _apk(f)
                elif (path.startswith("app/") or path.startswith("usr/share/nginx/")) and member.size < 200 << 20 \
                        and name.lower().endswith((*DATA, ".zip")):
                    problems += scan(path, f.read())
        export.wait()
    finally:
        subprocess.run(["docker", "rm", container], capture_output=True)
    problems += [f"{n} missing" for n, ok in found.items() if not ok]
    for p in python_packages:
        if re.sub(r"[-_.]+", "-", p["name"]).lower() in NEVER_PACKAGES:
            problems.append(f"must not be in an image: Python package {p['name']}")
        lic = p["license"]
        if REFUSED.search(lic) or (GPL.search(lic) and not LESSER.search(lic)):
            problems.append(f"license not allowed: {p['name']} {p['version']} ({lic})")
    size = int(subprocess.run(["docker", "image", "inspect", "-f", "{{.Size}}", image],
                              capture_output=True, text=True, check=True).stdout.strip())
    return {"image": image, "size_mb": round(size / 2**20, 1), "files": files, "problems": problems,
            "python_packages": sorted(python_packages, key=lambda p: p["name"].lower()),
            "system_packages": sorted(system_packages, key=lambda p: p["name"])}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    r = check(a.image)
    a.report.write_text(json.dumps(r, indent=1), encoding="utf-8")
    copyleft = [f"{x['name']} ({x['license']})" for x in r["python_packages"] if GPL.search(x["license"])]
    print(f"{a.image}: {r['size_mb']} MB, {r['files']} files, {len(r['python_packages'])} Python and "
          f"{len(r['system_packages'])} system packages; GPL-family Python licenses (allowed, listed for the review): "
          f"{', '.join(copyleft) or 'none'}")
    for problem in r["problems"]:
        print(f"  PROBLEM: {problem}")
    sys.exit(1 if r["problems"] else 0)


if __name__ == "__main__":
    main()
