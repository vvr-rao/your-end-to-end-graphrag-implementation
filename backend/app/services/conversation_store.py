"""Give saved conversations their own database."""
from __future__ import annotations

from sqlalchemy import text

from backend.app.core.config import get_settings
from backend.app.db.engine import get_conversation_engine
from backend.app.db.local_schema import CONVERSATIONS, CONVERSATIONS_SCHEMA, apply_steps, create_database
from backend.app.db.models.conversation import Conversation, ConversationTurn
from backend.app.db.models.retrieval import RetrievalEvidence, RetrievalRun
from backend.app.db.session import conversation_scope, session_scope

TABLES = [m.__table__ for m in (Conversation, ConversationTurn, RetrievalRun, RetrievalEvidence)]


async def setup_conversations() -> dict[str, int]:
    """Create the conversations database and its tables if needed, then copy
    conversations that are still in the graph database. Safe to repeat; the
    originals are not changed. Returns how many rows were copied per table."""
    dsn = get_settings().conversations_database_url
    if not dsn:
        raise ValueError("CONVERSATIONS_DATABASE_URL is not set")
    await create_database(dsn)
    await apply_steps(get_conversation_engine(), CONVERSATIONS_SCHEMA, CONVERSATIONS)
    copied = {}
    async with session_scope() as graph, conversation_scope() as saved:
        if not (await graph.execute(text("SELECT to_regclass('graphrag.deleted_documents') IS NOT NULL"))).scalar_one():
            return {}  # no graph yet, or before migration 0018
        for table in TABLES:
            here = {i for (i,) in (await saved.execute(text(f"SELECT id FROM graphrag.{table.name}"))).all()}
            copied[table.name] = 0
            rows = await graph.stream(table.select().execution_options(yield_per=200))
            async for batch in rows.mappings().partitions(200):
                new = [dict(r) for r in batch if r["id"] not in here]
                if new:
                    await saved.execute(table.insert(), new)
                    copied[table.name] += len(new)
    return copied
