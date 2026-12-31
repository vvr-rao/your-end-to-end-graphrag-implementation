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
    # Without a token the services refuse everything and say why (test_start_reasons.py).
    for service in (chat, ingestion):
        assert service["BEARER_TOKEN"] == "${BEARER_TOKEN:-}" and service["YEGI_EXPLAIN_START"] == "yes"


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
    assert services["pg-upgrade"]["profiles"] == ["upgrade"]
    # The upgrade reads the volume of the `postgres` service before M6, under its old
    # name, and runs Postgres 16 itself: no separate service is left running.
    assert "postgres16" not in services
    upgrade = services["pg-upgrade"]
    assert upgrade["image"].endswith("-pg16-bookworm")
    assert "ontologist_pg_data:/var/lib/postgresql/data" in upgrade["volumes"]
    assert list(upgrade["depends_on"]) == ["postgres"]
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


# --- migrate only on the compose postgres -------------------------------------

@pytest.mark.parametrize("env, runs", [
    ({"DATABASE_URL": "postgresql://ontologist:x@postgres:5432/ontologist"}, True),
    ({"DATABASE_URL": "postgresql+asyncpg://u:p@POSTGRES/db"}, True),
    ({"DATABASE_URL": "postgresql://u:p@aws-1-eu.pooler.supabase.com:5432/postgres"}, False),
    ({"DATABASE_URL": "postgresql://u:p@host.docker.internal:5432/db"}, False),
    ({"DATABASE_URL": "postgresql://u:p@postgres.example.org/db"}, False),
    ({"DATABASE_URL": "postgresql://u:p@db.example.org/db", "YEGI_MIGRATE_EXTERNAL": "yes"}, True),
    ({"DATABASE_URL": "postgresql://u:p@db.example.org/db", "YEGI_MIGRATE_EXTERNAL": "no"}, False),
    ({"DATABASE_URL": "not a url"}, False),
    ({}, False),
])
def test_migrate_writes_only_to_the_compose_postgres(env, runs) -> None:
    from backend.app.db import compose_migrate
    run, message = compose_migrate.plan(env)
    assert run is runs
    if not runs:
        assert "skipped" in message and "YEGI_MIGRATE_EXTERNAL=yes" in message
        assert "p@" not in message and ":x@" not in message  # never the password


def test_migrate_skip_runs_nothing(monkeypatch, capsys) -> None:
    from backend.app.db import compose_migrate
    calls = []
    monkeypatch.setattr(compose_migrate.subprocess, "call", lambda *a, **k: calls.append(a) or 0)
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:secret@db.example.org/db")
    monkeypatch.delenv("YEGI_MIGRATE_EXTERNAL", raising=False)
    assert compose_migrate.main() == 0 and calls == []
    out = capsys.readouterr().out
    assert "db.example.org" in out and "skipped" in out and "secret" not in out
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:secret@postgres:5432/ontologist")
    assert compose_migrate.main() == 0
    assert [c[0][-1] for c in calls] == ["db-migrate", "setup"]


def test_compose_migrate_service_uses_the_guard() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    migrate = compose["services"]["migrate"]
    assert migrate["command"] == ["python", "-m", "backend.app.db.compose_migrate"]
    assert migrate["environment"]["YEGI_MIGRATE_EXTERNAL"] == "${YEGI_MIGRATE_EXTERNAL:-no}"


# --- weasyprint stays out of the images ---------------------------------------

def test_weasyprint_is_an_optional_extra_outside_the_images() -> None:
    import tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert not any(d.lower().startswith("weasyprint") for d in project["dependencies"])
    assert any(d.lower().startswith("weasyprint") for d in project["optional-dependencies"]["sec-pdf"])
    dockerfile = (ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    assert "sec-pdf" not in dockerfile and "--all-extras" not in dockerfile


def test_local_images_are_built_never_pulled() -> None:
    """The images are not on any registry yet: `up` must build them, not try a pull."""
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    built = {name: s for name, s in compose["services"].items() if "build" in s}
    assert set(built) >= {"migrate", "chat", "ui", "ingestion"}
    for name, service in built.items():
        assert service["image"].endswith(":local"), name
        assert service.get("pull_policy") == "build", name


# --- hand-check fixes (macOS, 2026-12-24) ---------------------------------------

def test_reports_go_to_a_volume_the_image_user_can_write() -> None:
    """graph-stats keeps its last snapshot in .build/graph_stats (the "+N since last
    report" figures); /app is read-only to the image's user."""
    services = COMPOSE["services"]
    assert any(str(v).endswith(":/app/.build") for v in services["ingestion"]["volumes"])
    assert "yegi_build" in COMPOSE["volumes"]
    ingestion = dict(_stages(BACKEND))["ingestion"]
    assert "/app/.build" in ingestion.split("chown -R yegi:yegi")[1].splitlines()[0]
    assert "yegi_build:/volumes/build:ro" in services["backup"]["volumes"]
    assert "yegi_build:/volumes/build" in services["restore"]["volumes"]
    assert "for v in cache runs ontologies build" in (ROOT / "docker" / "backup.sh").read_text(encoding="utf-8")


def test_uploaded_files_live_in_a_volume_that_is_backed_up() -> None:
    services = COMPOSE["services"]
    assert services["ingestion"]["environment"]["YEGI_UPLOADS_DIR"] == "/data/staging"
    assert any(str(v).endswith(":/data/staging") for v in services["ingestion"]["volumes"])
    assert "yegi_staging:/volumes/staging:ro" in services["backup"]["volumes"]
    assert "yegi_staging:/volumes/staging" in services["restore"]["volumes"]
    assert "for v in cache runs ontologies build staging" in (ROOT / "docker" / "backup.sh").read_text(encoding="utf-8")
    ingestion = dict(_stages(BACKEND))["ingestion"]
    assert "/data/staging" in ingestion  # made in the image, owned by its user


def test_the_ingestion_image_has_modal_and_chat_does_not() -> None:
    stages = dict(_stages(BACKEND))
    assert "--extra modal" in stages["ingestion-packages"]
    assert "--extra modal" not in stages["chat-packages"] and "--extra" not in stages["chat-packages"]


def test_the_bundled_ui_is_always_allowed_to_call_chat() -> None:
    """A FRONTEND_ORIGIN copied from .env.example once locked the UI at :8080 out."""
    for name in ("chat", "ingestion"):
        env = COMPOSE["services"][name]["environment"]
        assert env["YEGI_UI_ORIGINS"] == ("http://localhost:${YEGI_UI_PORT:-8080},"
                                          "http://127.0.0.1:${YEGI_UI_PORT:-8080}"), name
        assert env["FRONTEND_ORIGIN"] == "${FRONTEND_ORIGIN:-}", name  # no default: nothing to override
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert not re.search(r"^FRONTEND_ORIGIN=", example, flags=re.M)
    assert re.search(r"^# FRONTEND_ORIGIN=", example, flags=re.M)


def test_the_upgrade_stops_its_postgres_16_however_it_ends() -> None:
    script = (ROOT / "docker" / "pg-upgrade.sh").read_text(encoding="utf-8")
    start = script.index("pg_ctl -D \"$data\" -l")
    assert script.index("trap stop_old EXIT") < start  # set before the server starts
    assert "listen_addresses=''" in script  # a socket only: nothing else can connect
    # Refusals that need no server come before it starts.
    for check in ("PG_VERSION", "postmaster.pid"):
        assert script.index(check) < start, check


def test_a_separate_tables_folder_is_attached_read_only_and_defaults_to_the_documents() -> None:
    ingestion = COMPOSE["services"]["ingestion"]
    volumes = ingestion["volumes"]
    assert "${YEGI_TABLES:-${YEGI_DOCUMENTS:-./source_documents}}:/data/tables:ro" in volumes
    assert "${YEGI_DOCUMENTS:-./source_documents}:/data/documents:ro" in volumes
    assert ingestion["environment"]["YEGI_TABLES_DIR"] == "/data/tables"
    # CHAT never sees the source folders.
    assert not any("/data/" in str(v) for v in COMPOSE["services"]["chat"].get("volumes") or [])
