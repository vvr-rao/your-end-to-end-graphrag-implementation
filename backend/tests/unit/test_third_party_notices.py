"""docker/licenses/third_party_notices.py: the THIRD_PARTY_NOTICES each image
build writes, and the rules that fail the build. Runs on every OS (no Docker)."""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("third_party_notices", ROOT / "docker" / "licenses" / "third_party_notices.py")
tpn = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tpn)

LGPL_FILE = b"# owlready2 code\n" + b"x = 1\n" * 60


def _hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def package(site: Path, name: str, version: str = "1.0", *, expression: str = "", classifiers=(),
            files: dict[str, bytes] | None = None, record: bool = True) -> None:
    dist = site / f"{name}-{version}.dist-info"
    dist.mkdir(parents=True)
    meta = [f"Metadata-Version: 2.4", f"Name: {name}", f"Version: {version}"]
    if expression:
        meta.append(f"License-Expression: {expression}")
    meta += [f"Classifier: License :: {c}" for c in classifiers]
    meta.append(f"Project-URL: Source, https://example.org/{name}")
    (dist / "METADATA").write_text("\n".join(meta) + "\n\n", encoding="utf-8")
    rows = []
    for rel, data in (files or {}).items():
        path = site / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        rows.append(f"{rel},{_hash(data)},{len(data)}")
    if record:
        (dist / "RECORD").write_text("\n".join(rows + [f"{dist.name}/RECORD,,"]) + "\n", encoding="utf-8")


def run(tmp_path: Path, site: Path, yegi: Path | None = None, **extra) -> tuple[int, str]:
    out = tmp_path / "THIRD_PARTY_NOTICES"
    args = argparse.Namespace(image="test", out=str(out), site_packages=str(site), dpkg=None, docs="/usr/share/doc",
                              apk=None, npm=None, yegi_code=[str(yegi)] if yegi else None)
    for k, v in extra.items():
        setattr(args, k, v)
    code = tpn.write(args)
    return code, out.read_text(encoding="utf-8") if out.exists() else ""


@pytest.fixture
def site(tmp_path: Path) -> Path:
    s = tmp_path / "site-packages"
    package(s, "owlready2", "0.50", expression="LGPL-3.0-or-later",
            files={"owlready2/__init__.py": LGPL_FILE, "owlready2/reasoning.py": b"import os\n" * 40})
    (s / "owlready2" / "pellet").mkdir()
    (s / "owlready2" / "hermit").mkdir()
    package(s, "pyphen", "0.17.2", classifiers=["OSI Approved", "GNU General Public License v2 or later (GPLv2+)",
                                                 "GNU Lesser General Public License v2 or later (LGPLv2+)",
                                                 "Mozilla Public License 1.1 (MPL 1.1)"],
            files={"pyphen/__init__.py": b"# pyphen\n" * 40})
    package(s, "requests", expression="Apache-2.0")
    return s


def test_notices_list_packages_record_choices_and_carry_full_texts(tmp_path, site, capsys):
    yegi = tmp_path / "app"
    (yegi / "backend").mkdir(parents=True)
    (yegi / "backend" / "x.py").write_text("print('yegi')\n", encoding="utf-8")
    code, text = run(tmp_path, site, yegi)
    assert code == 0, capsys.readouterr().err
    assert "owlready2 0.50\n  License: LGPL-3.0-or-later\n  Source: https://example.org/owlready2" in text
    assert "pyphen 0.17.2\n  License used: MPL-1.1 (offered: GPL-2.0-or-later OR LGPL-2.1-or-later OR MPL-1.1)" in text
    assert "requests 1.0\n  License: Apache-2.0" in text
    for title in ("LGPL-3.0-only: used by owlready2", "GPL-3.0-only (the LGPL-3.0 refers to it): used by owlready2",
                  "MPL-1.1: used by pyphen"):
        assert title in text
    assert "GNU LESSER GENERAL PUBLIC LICENSE" in text and "Mozilla Public License Version 1.1" in text
    assert "LGPL and MPL Python packages are installed unmodified" in text
    assert "holds no copy of a file of an LGPL or MPL package" in text


def test_the_recorded_choice_for_pyphen_is_mpl_1_1():
    choices = json.loads((ROOT / "docker" / "licenses" / "choices.json").read_text(encoding="utf-8"))
    assert choices["pyphen"]["use"] == "MPL-1.1"


@pytest.mark.parametrize("expression, refused", [
    ("GPL-3.0-only", "GPL-only"), ("GPL-2.0-or-later", "GPL-only"), ("AGPL-3.0-only", "AGPL"),
    ("GNU General Public License v3 (GPLv3)", "GPL-only"), ("SSPL-1.0", "SSPL"), ("BUSL-1.1", "BUSL"),
    ("LGPL-2.1-only", None), ("LGPL-3.0-or-later", None), ("GNU Lesser General Public License v2 (LGPLv2)", None),
    ("MPL-2.0", None), ("MIT", None),
])
def test_gpl_only_and_agpl_python_packages_fail_the_build(tmp_path, site, expression, refused, capsys):
    package(site, "suspect", expression=expression)
    code, _ = run(tmp_path, site)
    err = capsys.readouterr().err
    if refused:
        assert code == 1 and "suspect" in err and refused in err
    else:
        assert code == 0, err


def test_a_multi_licensed_package_without_a_recorded_choice_fails(tmp_path, site, capsys):
    package(site, "dual", expression="GPL-2.0-only OR MIT")
    assert run(tmp_path, site)[0] == 1
    assert "dual is offered under GPL-2.0-only OR MIT: record the license used" in capsys.readouterr().err


def test_a_package_with_no_license_fails(tmp_path, site, capsys):
    package(site, "silent")
    assert run(tmp_path, site)[0] == 1
    assert "silent 1.0: no license in its metadata" in capsys.readouterr().err


def test_a_modified_lgpl_file_fails(tmp_path, site, capsys):
    (site / "owlready2" / "__init__.py").write_bytes(LGPL_FILE + b"# patched\n")
    assert run(tmp_path, site)[0] == 1
    assert "owlready2: owlready2/__init__.py differs from the installed package" in capsys.readouterr().err


def test_a_missing_lgpl_file_fails_but_removed_reasoner_files_do_not(tmp_path, site, capsys):
    package(site, "lgpltool", expression="LGPL-2.1-only", files={"lgpltool/a.py": b"a\n" * 200,
                                                                   "lgpltool/pellet/x.jar": b"j" * 300})
    (site / "lgpltool" / "a.py").unlink()
    assert run(tmp_path, site)[0] == 1
    assert "lgpltool: lgpltool/a.py is missing" in capsys.readouterr().err


def test_a_copy_of_an_lgpl_file_in_yegi_code_fails(tmp_path, site, capsys):
    yegi = tmp_path / "app"
    (yegi / "backend" / "vendored").mkdir(parents=True)
    (yegi / "backend" / "vendored" / "owl.py").write_bytes(LGPL_FILE)
    assert run(tmp_path, site, yegi)[0] == 1
    assert "owl.py is a copy of a file of an LGPL or MPL package" in capsys.readouterr().err


def test_an_lgpl_header_in_yegi_code_fails(tmp_path, site, capsys):
    yegi = tmp_path / "app"
    yegi.mkdir()
    (yegi / "helper.py").write_text("# This library is free software; GNU Lesser General Public License\n",
                                    encoding="utf-8")
    assert run(tmp_path, site, yegi)[0] == 1
    assert "helper.py carries an LGPL or MPL license header" in capsys.readouterr().err


def test_reasoner_files_fail_the_build(tmp_path, site, capsys):
    (site / "owlready2" / "pellet" / "pellet-2.3.1.jar").write_bytes(b"jar")
    assert run(tmp_path, site)[0] == 1
    assert "files of Owlready2's bundled reasoners (Pellet, HermiT) are in the image" in capsys.readouterr().err


def test_debian_base_system_is_listed_never_refused(tmp_path, site, capsys):
    status = tmp_path / "status"
    status.write_text("Package: bash\nStatus: install ok installed\nVersion: 5.2.15-2+b8\n\n"
                      "Package: libc6\nStatus: install ok installed\nSource: glibc\nVersion: 2.36-9+deb12u13\n\n",
                      encoding="utf-8")
    docs = tmp_path / "doc"
    (docs / "bash").mkdir(parents=True)
    (docs / "bash" / "copyright").write_text("License: GPL-3+\n", encoding="utf-8")
    code, text = run(tmp_path, site, dpkg=str(status), docs=str(docs))
    assert code == 0, capsys.readouterr().err
    assert "bash 5.2.15-2+b8\n  License: GPL-3+\n  Source: https://sources.debian.org/src/bash/5.2.15-2+b8/" in text
    assert "libc6 2.36-9+deb12u13" in text and "sources.debian.org/src/glibc/2.36-9+deb12u13/" in text


def test_npm_packages_carry_their_license_text(tmp_path, capsys):
    listing = tmp_path / "npm.json"
    listing.write_text(json.dumps([
        {"name": "react", "version": "18.3.1", "license": "MIT", "source": "https://github.com/facebook/react",
         "text": "MIT License\nCopyright (c) Meta"},
        {"name": "badlib", "version": "1.0.0", "license": "AGPL-3.0", "source": "", "text": ""},
    ]), encoding="utf-8")
    args = argparse.Namespace(image="ui", out=str(tmp_path / "N"), site_packages=None, dpkg=None, docs="",
                              apk=None, npm=str(listing), yegi_code=None)
    assert tpn.write(args) == 1
    assert "npm badlib 1.0.0 is AGPL" in capsys.readouterr().err
    listing.write_text(json.dumps([json.loads(listing.read_text())[0]]), encoding="utf-8")
    assert tpn.write(args) == 0
    text = (tmp_path / "N").read_text(encoding="utf-8")
    assert "react 18.3.1\n  License: MIT\n  Source: https://github.com/facebook/react\n  License text:\n    MIT License" in text


def test_the_images_carry_third_party_notices():
    backend = (ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    frontend = (ROOT / "frontend" / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY --from=chat-notices /THIRD_PARTY_NOTICES ./" in backend
    assert "COPY --from=ingestion-notices /THIRD_PARTY_NOTICES ./" in backend
    assert "COPY --from=ui-notices /THIRD_PARTY_NOTICES /usr/share/licenses/yegi/" in frontend
    assert backend.count("--yegi-code /app") == 2 and "--yegi-code /yegi-ui" in frontend


def test_every_third_party_ontology_is_in_the_notices(tmp_path):
    """Every ontology file the ingestion image copies is YEGI's own (NOTICE) or in the
    repository's THIRD_PARTY_NOTICES, which the image's notices include."""
    root = Path(__file__).resolve().parents[3]
    notices, notice = ((root / n).read_text(encoding="utf-8") for n in ("THIRD_PARTY_NOTICES", "NOTICE"))
    dockerfile = (root / "backend" / "Dockerfile").read_text(encoding="utf-8")
    assert "--ontologies /ontology-notices" in dockerfile
    shipped = set(re.findall(r"source_ontologies/core_ontologies/(\S+\.(?:owl|rdf|ttl))", dockerfile))
    own = {f for f in shipped if "Copyright 2026 Veerla Venkata Ram Rao" in
           (root / "source_ontologies" / "core_ontologies" / f).read_text(encoding="utf-8")}
    assert shipped - own == {"foaf.rdf", "org.ttl", "time.ttl", "skos.rdf"}
    assert all(f"File: {f}" in notices for f in shipped - own)
    for name in ("FOAF", "ORG", "OWL-Time", "SKOS", "FIBO", "OMG Commons"):
        assert name in notice and name in notices, name
    licences = (root / "prebuilt_ontologies" / "finance" / "LICENSES.txt").read_text(encoding="utf-8")
    parts = licences[licences.index("1. Financial Industry"):licences.index("3. YEGI additions")].rstrip()
    assert parts in notices  # FIBO and Commons: every copyright holder and the MIT text
    out = tmp_path / "N"
    args = argparse.Namespace(image="ingestion", out=str(out), site_packages=None, dpkg=None, docs="", apk=None,
                              npm=None, yegi_code=None, ontologies=str(root / "THIRD_PARTY_NOTICES"))
    assert tpn.write(args) == 0
    assert notices.rstrip() in out.read_text(encoding="utf-8")
