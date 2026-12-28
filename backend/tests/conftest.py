"""Settings for every test: no real keys, no real .env, no network.

See guard/sitecustomize.py for what is blocked. A test that needs the network is
marked `live`, which is skipped unless you run `pytest -m live` with
YEGI_LIVE_TESTS=1.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

GUARD = Path(__file__).resolve().parent / "guard"
BLOCKED_LOG = Path(tempfile.mkdtemp(prefix="yegi-tests-")) / "blocked.txt"

# Assigned, not defaulted: a key exported in the shell must not be used either.
DUMMY_KEYS = {name: f"dummy-{name.lower().replace('_', '-')}" for name in (
    "OPENAI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY", "DEEPINFRA_API_KEY", "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET", "MODAL_LLM_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "BIOPORTAL_API_KEY",
    "LANGSMITH_API_KEY", "RENDER_API_KEY", "BEARER_TOKEN",
)}
DUMMY_KEYS["BEARER_TOKEN"] = "dummy-bearer-token-long-enough-for-the-check"  # CHAT refuses one under 32 characters
os.environ.update(DUMMY_KEYS)
os.environ.update({
    # Nothing listens on port 1. Tests that use a database set their own address.
    "DATABASE_URL": "postgresql://x:y@localhost:1/db",
    "YEGI_ENV_FILE": "",
    "YEGI_TEST_BLOCKED_LOG": str(BLOCKED_LOG),
    "PYTHONPATH": os.pathsep.join(filter(None, [str(GUARD), os.environ.get("PYTHONPATH")])),
})
# A local proxy would carry a call out past the guard; a base URL would redirect it.
for _name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "OPENAI_BASE_URL", "ANTHROPIC_BASE_URL",
              "MODAL_LLM_BASE_URL", "YEGI_TEST_NETWORK"):
    os.environ.pop(_name, None)
    os.environ.pop(_name.lower(), None)

from backend.tests.prepare import TOKENIZERS  # noqa: E402

os.environ["TIKTOKEN_CACHE_DIR"] = str(TOKENIZERS)
sys.path.insert(0, str(GUARD))
sys.modules.pop("sitecustomize", None)
import sitecustomize  # noqa: E402, F401

import pytest  # noqa: E402

_dsn = os.environ.get("ONTOLOGY_BUILD_TEST_DSN", "")
if _dsn and urlsplit(_dsn).hostname not in ("localhost", "127.0.0.1", "::1"):
    raise pytest.UsageError("ONTOLOGY_BUILD_TEST_DSN must be a database on this computer")


def pytest_sessionstart(session: pytest.Session) -> None:
    if not TOKENIZERS.is_dir() or not any(TOKENIZERS.iterdir()):
        raise pytest.UsageError("tokenizer files are missing (tests cannot download them). Run once:\n"
                                "    uv run python -m backend.tests.prepare")


@pytest.fixture(autouse=True)
def blocked_calls(request, monkeypatch):
    """Fails a test that tried to reach the network or read the real .env, even
    if the code under test swallowed the error. Yields the list of attempts;
    only the guard's own tests clear it."""
    if request.node.get_closest_marker("live") and os.environ.get("YEGI_LIVE_TESTS") == "1":
        monkeypatch.setenv("YEGI_TEST_NETWORK", "allowed")

    def attempts() -> list[str]:
        return BLOCKED_LOG.read_text(encoding="utf-8").splitlines() if BLOCKED_LOG.exists() else []

    BLOCKED_LOG.unlink(missing_ok=True)
    yield attempts
    found = attempts()
    BLOCKED_LOG.unlink(missing_ok=True)
    if found:
        pytest.fail("this test tried to leave the test environment: " + "; ".join(sorted(set(found))), pytrace=False)


@pytest.fixture(autouse=True)
def _db_url_switch_clears_cached_settings(monkeypatch):
    """Tests that point at a real database (ONTOLOGY_BUILD_TEST_DSN) do
    ``monkeypatch.setenv("DATABASE_URL", DSN)`` then ``reset_engine_cache()``.
    The engine reads the lru_cached ``get_settings()``, so once any earlier test
    had built Settings with the placeholder URL above, those tests connected as
    user "x" -- they only passed when run alone. Within tests,
    ``reset_engine_cache`` therefore also drops the cached Settings; and after a
    test that used it, both caches are cleared again so the next test neither
    reuses the DSN-bound engine (``set_pool_minimum`` refuses once an engine
    exists) nor the DSN settings."""
    from backend.app.core import config as _cfg
    from backend.app.db import engine as _eng

    original = _eng.reset_engine_cache
    used = []

    def _reset() -> None:
        used.append(True)
        _cfg.get_settings.cache_clear()
        original()

    monkeypatch.setattr(_eng, "reset_engine_cache", _reset)
    yield
    if used:
        _cfg.get_settings.cache_clear()
        original()


@pytest.fixture(autouse=True)
def _no_network_class_embeddings(monkeypatch):
    """The source-class relation pass (on by default in prune-expand /
    expand-only) embeds every source class with the configured embedder --
    a real API call whenever .env holds a key. Block it suite-wide; the pass
    then falls back to same-name candidates. Tests that exercise embedding
    candidates pass their own fake embedder."""
    from backend.app.services import source_class_relations as _scr

    def _blocked():
        raise RuntimeError("network embeddings are disabled in tests")

    monkeypatch.setattr(_scr, "_default_embedder", _blocked)


@pytest.fixture(autouse=True)
def _own_cache(monkeypatch, tmp_path_factory):
    """Every test gets an empty cache: a scripted reply must never reach the
    user's own cache, nor a saved one reach a test."""
    import uuid

    monkeypatch.setenv("GRAPHRAG_CACHE_ROOT", str(tmp_path_factory.getbasetemp() / "cache" / uuid.uuid4().hex))
