"""Top-level conftest — provides minimum env vars so Settings() loads in tests."""

from __future__ import annotations

import os

os.environ.setdefault("DATABASE_URL", "postgresql://x:y@localhost:5432/db")
os.environ.setdefault("BEARER_TOKEN", "test-bearer-token")


import pytest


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
