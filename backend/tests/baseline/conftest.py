from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

import pytest

from backend.tests.baseline.support import DATA, ScriptedReplies, use_shipped_config, use_word_vectors

DSN = os.environ.get("ONTOLOGY_BUILD_TEST_DSN", "")


@pytest.fixture
def db_url(monkeypatch: pytest.MonkeyPatch):
    """Points the app at the throwaway test database."""
    if not urlparse(DSN).path.endswith("_test"):
        pytest.skip("set ONTOLOGY_BUILD_TEST_DSN to a migrated database named *_test")
    monkeypatch.setenv("DATABASE_URL", DSN)
    from backend.app.db.engine import reset_engine_cache

    reset_engine_cache()


@pytest.fixture
async def db(db_url):
    """An empty graph in the throwaway test database; yields `session_scope`.
    Emptied again afterwards, so no test leaves rows for the next file."""
    from sqlalchemy import text

    from backend.app.db.engine import dispose_engine
    from backend.app.db.session import session_scope

    async def empty() -> None:
        async with session_scope() as s:
            tables = (await s.execute(text(
                "SELECT string_agg(format('graphrag.%I', tablename), ', ') FROM pg_tables WHERE schemaname = 'graphrag' "
                "AND tablename NOT IN ('alembic_version', 'graph_version_state')"))).scalar()
            await s.execute(text(f"TRUNCATE {tables} CASCADE"))

    await empty()
    yield session_scope
    await empty()
    await dispose_engine()


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ScriptedReplies:
    from backend.app.services.llm_router import LLMRouter

    use_shipped_config(monkeypatch, tmp_path)
    use_word_vectors(monkeypatch)
    replies = ScriptedReplies(DATA / "replies.json")

    async def chat(self, task, **kw):
        return await replies.chat(self, task, **kw)

    monkeypatch.setattr(LLMRouter, "chat", chat)
    return replies
