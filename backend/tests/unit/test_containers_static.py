"""The container setup, read as files: no Docker needed, so it runs on
Windows, macOS and Linux in CI. The images themselves are built and run in
.github/workflows/containers.yml."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from backend.tests.containers import image_check

ROOT = Path(__file__).resolve().parents[3]
COMPOSE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
BACKEND = (ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
FRONTEND = (ROOT / "frontend" / "Dockerfile").read_text(encoding="utf-8")
GPU_AND_SOURCE_KEYS = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "DEEPINFRA_WATCHDOG_API_KEY", "HF_TOKEN",
                       "BIOPORTAL_API_KEY", "FRED_API_KEY", "OPENFDA_API_KEY", "SEC_USER_AGENT", "RENDER_API_KEY")


def _stages(dockerfile: str) -> list[tuple[str, str]]:
    """(name, body) of each build stage, in order."""
    parts = re.split(r"^FROM .* AS (\S+)\s*$", dockerfile, flags=re.M)
    return list(zip(parts[1::2], parts[2::2], strict=True))


def test_services_publish_ports_on_this_computer_only() -> None:
    services = COMPOSE["services"]
    assert {"postgres", "chat", "ui", "ingestion"} <= set(services) and "redis" not in services
    for name, spec in services.items():
        for port in spec.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), (name, port)


def test_chat_gets_no_gpu_or_data_source_keys() -> None:
    chat = COMPOSE["services"]["chat"]["environment"]
    ingestion = COMPOSE["services"]["ingestion"]["environment"]
    assert not set(GPU_AND_SOURCE_KEYS) & set(chat)
    assert {"MODAL_TOKEN_ID", "BIOPORTAL_API_KEY"} <= set(ingestion)
    assert chat["BEARER_TOKEN"].startswith("${BEARER_TOKEN:?")  # compose refuses to start without one


def test_images_and_tools_are_pinned() -> None:
    images = [s["image"] for s in COMPOSE["services"].values() if "/" in s.get("image", "")]
    images += re.findall(r"^(?:FROM|ARG PYTHON_IMAGE=)\s*(\S+/?\S*:\S+)", BACKEND + FRONTEND, flags=re.M)
    assert images
    for image in images:
        assert re.search(r":\d+\.\d+\.\d+", image), f"not pinned to an exact version: {image}"
    assert COMPOSE["services"]["postgres"]["image"].endswith("-pg17-bookworm")
    assert "astral.sh/uv/install.sh" not in BACKEND  # no unpinned installer


def test_tools_and_the_upgrade_only_run_when_asked() -> None:
    services = COMPOSE["services"]
    for name in ("backup", "restore"):
        assert services[name]["profiles"] == ["tools"]
    for name in ("postgres16", "pg-upgrade"):
        assert services[name]["profiles"] == ["upgrade"]
    # The upgrade reads the volume of the `postgres` service before M6, under its old name.
    assert "ontologist_pg_data:/var/lib/postgresql/data" in services["postgres16"]["volumes"]
    assert "yegi_pg17_data:/var/lib/postgresql/data" in services["postgres"]["volumes"]


def test_backend_images_run_as_a_user_with_health_checks_and_licenses() -> None:
    stages = dict(_stages(BACKEND))
    assert list(stages)[-1] == "chat"  # the default target: what Render builds
    for name in ("chat", "ingestion"):
        body = stages[name]
        assert "USER yegi" in body and "HEALTHCHECK" in body, name
    assert "COPY LICENSE NOTICE" in stages["app"]
    assert "COPY LICENSE NOTICE" in FRONTEND and "nginx-unprivileged" in FRONTEND


def test_reasoners_are_removed_in_the_step_that_installs_them() -> None:
    """A later step could not take them out of the published image's layers."""
    for name, body in _stages(BACKEND):
        for step in re.findall(r"^RUN (.*?)(?=^\S|\Z)", body, flags=re.M | re.S):
            if "uv sync" in step:
                assert "owlready2/pellet" in step and "owlready2/hermit" in step, name
                # ... and left as empty folders: Owlready2 lists the Pellet folder when imported.
                assert re.search(r"mkdir \S+owlready2/pellet", step), name


def test_ontologies_are_copied_by_name_and_private_files_stay_out() -> None:
    assert not re.search(r"^COPY source_ontologies(/)?\s", BACKEND, flags=re.M)
    from backend.app.services.core_ontologies import CORE

    for f in CORE:
        assert f in BACKEND, f
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for rule in (".env", ".env.*", "**/*OCRe*", "source_documents/", "backend/tests/", "config/*.yaml"):
        assert rule in ignored, rule


def test_files_run_inside_linux_keep_lf_endings() -> None:
    """.gitattributes keeps them LF in a Windows checkout too (this test runs there)."""
    files = [ROOT / "backend" / "Dockerfile", ROOT / "frontend" / "Dockerfile", ROOT / "docker-compose.yml",
             *sorted(p for p in (ROOT / "docker").rglob("*") if p.is_file() and "__pycache__" not in p.parts)]
    for f in files:
        assert b"\r\n" not in f.read_bytes(), f


def test_render_builds_chat_and_has_no_worker() -> None:
    render = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    types = [s["type"] for s in render["services"]]
    assert "worker" not in types
    backend = next(s for s in render["services"] if s["name"] == "backend")
    assert backend["dockerfilePath"] == "./backend/Dockerfile" and "dockerCommand" not in backend
    assert "ANTHROPIC_API_KEY" in {e["key"] for e in backend["envVars"]}


@pytest.mark.parametrize("license_text, allowed", [
    ("MIT", True), ("Apache-2.0", True), ("LGPL-3.0-or-later", True),
    ("GNU General Public License v2 or later (GPLv2+); GNU Lesser General Public License v2 or later (LGPLv2+); "
     "Mozilla Public License 1.1 (MPL 1.1)", True),
    ("GNU General Public License v3 (GPLv3)", False), ("AGPL-3.0-only", False), ("SSPL-1.0", False),
    ("Business Source License 1.1", False),
])
def test_licenses_that_cannot_be_shipped_are_refused(license_text: str, allowed: bool) -> None:
    refused = bool(image_check.REFUSED.search(license_text)) or (
        bool(image_check.GPL.search(license_text)) and not image_check.LESSER.search(license_text))
    assert refused is not allowed


def test_package_lists_are_read() -> None:
    import io

    meta = "Metadata-Version: 2.1\nName: demo\nVersion: 1.0\nClassifier: License :: OSI Approved :: MIT License\n"
    assert image_check._license(meta) == "MIT License"
    dpkg = b"Package: bash\nStatus: install ok installed\nVersion: 5.2\n\nPackage: gone\nStatus: deinstall ok config-files\n"
    assert image_check._dpkg(io.BytesIO(dpkg)) == [{"name": "bash", "version": "5.2"}]
    apk = b"P:musl\nV:1.2\nL:MIT\n\nP:nginx\nV:1.31\nL:BSD-2-Clause\n"
    assert image_check._apk(io.BytesIO(apk)) == [{"name": "musl", "version": "1.2", "license": "MIT"},
                                                  {"name": "nginx", "version": "1.31", "license": "BSD-2-Clause"}]
    assert image_check.OCRE_NAME.search("OCRe.zip") and image_check.OCRE_NAME.search("ocre_v2.owl")
    assert not image_check.OCRE_NAME.search("procreate.txt")


def test_ocre_is_found_in_data_and_archives_not_in_code_comments() -> None:
    import io
    import zipfile

    address = b"<owl:Class rdf:about='http://purl.org/net/OCRe/study_design.owl#Trial'/>"
    assert image_check.scan("app/source_ontologies/x.owl", address)
    assert image_check.scan("app/data/graph.json", b'{"iri": "http://purl.org/net/OCRe/x"}')
    assert not image_check.scan("app/backend/app/io.py", b"# covers http://purl.org/net/OCRe/<file>.owl imports")
    assert not image_check.scan("app/core/viao.owl", b"<owl:Class rdf:about='https://example.org/x'/>")
    for member, content in (("inner.owl", address), ("OCRe/readme.txt", b"hello")):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(member, content)
        assert image_check.scan("app/x.zip", buffer.getvalue()), member


def test_diagnose_names_keys_but_never_shows_them(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from backend.app.core.config import get_settings
    from backend.app.ingestion import diagnose

    secret = "sk-this-must-never-be-printed-0123456789"
    for key, value in {"OPENAI_API_KEY": secret, "BEARER_TOKEN": "token-that-stays-hidden",
                       "DATABASE_URL": "postgresql://u:pw-hidden@localhost:1/x", "GRAPHRAG_CACHE_ROOT": str(tmp_path)}.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    try:
        r = diagnose.Report()
        diagnose._settings(r)
        diagnose._folder(r, "cache", tmp_path, write=True)
        text = "\n".join(r.lines())
    finally:
        get_settings.cache_clear()
    assert "OPENAI_API_KEY" in text and "BEARER_TOKEN" in text
    for hidden in (secret, "token-that-stays-hidden", "pw-hidden"):
        assert hidden not in text
    assert diagnose._where("postgresql+asyncpg://u:pw-hidden@db.example:5433/graph") == "db.example:5433/graph"
