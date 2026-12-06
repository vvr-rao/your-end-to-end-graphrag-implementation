"""structured.sql_reader: few round trips per query, one bad query never
poisons the next, read-only and timeout still enforced, and the post-load
tests give the same verdicts in parallel as one at a time."""
from __future__ import annotations

import os
from urllib.parse import urlparse

import pytest

DSN = os.environ.get("ONTOLOGY_BUILD_TEST_DSN", "")
_SAFE = urlparse(DSN).path.rstrip("/").endswith("_test") if DSN else False
pytestmark = pytest.mark.skipif(
    not _SAFE, reason="set ONTOLOGY_BUILD_TEST_DSN to a migrated database named *_test")


@pytest.fixture
async def eng(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DSN)
    from sqlalchemy import event

    from backend.app.db.engine import dispose_engine, get_engine, reset_engine_cache

    reset_engine_cache()
    sent: list[str] = []

    def _count(conn, cursor, statement, *a, **k):
        sent.append(" ".join(statement.split())[:80])

    event.listen(get_engine().sync_engine, "before_cursor_execute", _count)
    yield sent
    event.remove(get_engine().sync_engine, "before_cursor_execute", _count)
    await dispose_engine()


async def test_inside_reading_a_query_is_one_statement(eng):
    from backend.app.services.structured.sql_reader import read_session, reading

    async with reading():
        for i in range(5):
            async with read_session(5000) as s:
                assert (await s.execute(f"SELECT {i}")).scalar() == i
    queries = [q for q in eng if not q.startswith(("SAVEPOINT", "RELEASE"))]
    assert len(queries) == 6, queries            # one setup + five queries
    assert sum("set_config" in q for q in eng) == 1


async def test_a_failed_query_does_not_poison_the_next(eng):
    from backend.app.services.structured.sql_reader import read_session, reading

    async with reading():
        with pytest.raises(Exception):
            async with read_session(5000) as s:
                await s.execute("SELECT * FROM no_such_table_here")
        async with read_session(5000) as s:      # sets up a fresh transaction
            assert (await s.execute("SELECT 42")).scalar() == 42


async def test_caught_failure_inside_the_block_still_resets(eng):
    """run_sql catches its own errors: the reader must still roll back."""
    from backend.app.services.structured.sql_reader import read_session, reading

    async with reading():
        async with read_session(5000) as s:
            try:
                await s.execute("SELECT 1/0")
            except Exception:
                pass
        async with read_session(5000) as s:
            assert (await s.execute("SELECT 7")).scalar() == 7


@pytest.mark.parametrize("inside", [True, False])
async def test_read_only_search_path_and_timeout_hold(eng, inside):
    from contextlib import AsyncExitStack

    from backend.app.services.structured.sql_reader import read_session, reading

    async with AsyncExitStack() as stack:
        if inside:
            await stack.enter_async_context(reading())
        async with read_session(1234) as s:
            assert (await s.execute("SHOW statement_timeout")).scalar() == "1234ms"
            assert (await s.execute("SHOW search_path")).scalar() == "graphrag"
            assert (await s.execute("SHOW transaction_read_only")).scalar() == "on"
        with pytest.raises(Exception, match="read-only"):
            async with read_session(1234) as s:
                await s.execute("CREATE TABLE graphrag.zz_reader_must_not_write (x int)")


async def test_adopted_session_keeps_its_path_and_stays_writable(eng):
    """analysis runs on the caller's session: timeout only."""
    from sqlalchemy import text

    from backend.app.db.session import session_scope
    from backend.app.services.structured.sql_reader import read_session, reading

    async with session_scope() as sess:
        before = (await sess.execute(text("SHOW search_path"))).scalar()
        async with reading(sess, read_only=False, search_path=None):
            async with read_session(999) as s:
                assert (await s.execute("SHOW statement_timeout")).scalar() == "999ms"
                assert (await s.execute("SHOW search_path")).scalar() == before
                assert (await s.execute("SHOW transaction_read_only")).scalar() == "off"


async def test_analysis_and_tests_match_one_at_a_time(eng, tmp_path, monkeypatch):
    """Same verdicts with the tests run concurrently as with one at a time,
    on a table loaded from scratch (the generic DB fixture's data)."""
    import copy

    from backend.tests.unit import test_structured_db as tdb

    if not hasattr(tdb, "_profile"):
        pytest.skip("structured DB fixture not available")
    pytest.importorskip("pyarrow")
    from backend.app.db.session import session_scope
    from backend.app.services.structured import sql_reader
    from backend.app.services.structured.analysis import analyze_table
    from backend.app.services.structured.db_load import registered_tables
    from backend.app.services.structured.metadata import column_types
    from backend.app.services.structured.refine import ensure_tested

    async with session_scope() as s:
        reg = await registered_tables(s)
    if not reg:
        pytest.skip("no loaded structured table in the test database")
    base = {n: r["meta"] for n, r in reg.items()}

    async def run(conc: int) -> dict:
        monkeypatch.setattr(sql_reader, "sql_concurrency", lambda: conc)
        partners = copy.deepcopy(base)
        types = {n: column_types(m) for n, m in partners.items()}
        out = {}
        for name, meta in partners.items():
            async with session_scope() as s:
                meta["analysis"] = await analyze_table(s, meta)
            await ensure_tested(meta, analysis=meta["analysis"], all_types=types,
                                partners=partners, force=True)
            out[name] = (meta["analysis"].get("total_rows"), meta["analysis"].get("grain"),
                         [((it.get("verification") or {}).get("status"), it.get("sql"))
                          for _sec, it in __import__("backend.app.services.structured.refine",
                                                     fromlist=["items"]).items(meta)])
        return out

    assert await run(1) == await run(8)
