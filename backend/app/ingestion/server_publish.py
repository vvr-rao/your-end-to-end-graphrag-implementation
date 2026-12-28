"""Publishing the local graph to a server's database (such as Supabase behind Render).

A server has ONE database, which also holds CHAT's own tables (conversations,
saved answers, settings), so the switch is between schemas, never databases:

1. Checks, with nothing written: the address, encryption, versions, the
   embedding model, the space, the OCRe confirmation, every table's side.
2. A backup of the server's whole `graphrag` schema into backups/.
3. The local graph tables (never CHAT's) are dumped and restored into
   `graphrag_incoming` on the server, then counted and checked there, and given
   the owner and grants of the schema they replace.
4. One short transaction (about a second through Supabase's pooler) renames `graphrag` to `graphrag_previous` and
   `graphrag_incoming` to `graphrag`, and moves CHAT's tables into the new
   `graphrag`. CHAT's rows are never copied or rewritten. The locks it needs are
   tried a few times with a short `lock_timeout`; if they cannot be had, the
   server is left as it was.

Roll back is the same switch backwards. When two copies do not fit, the user
can choose "replace in place": CHAT is paused, the old graph tables are dropped
(the backup is the way back) and the new ones loaded.

The server's address comes only from YEGI_SERVER_DATABASE_URL. It is passed to
the Postgres tools in their environment, never on a command line, and every
message is scrubbed of it.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import ssl
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import asyncpg

from backend.app.core.config import REPO_ROOT, get_settings
from backend.app.ingestion.control import IngestError

ENV = "YEGI_SERVER_DATABASE_URL"
SCHEMA, INCOMING, PREVIOUS, SWAP = "graphrag", "graphrag_incoming", "graphrag_previous", "graphrag_swapping"
LOCK = 2_041_127_019  # one publish or roll back at a time on a server
APP = "yegi-publish"

# Every table of the graph schema has a side. CHAT's tables stay on the server and
# are moved, never sent or replaced; everything else is the graph and is replaced.
CHAT_TABLES: dict[str, str] = {
    "conversations": "a conversation asked on that server; it belongs to the server's users",
    "conversation_turns": "the questions and answers of those conversations",
    "retrieval_runs": "how each of those answers was found",
    "retrieval_evidence": "the sources of each saved answer, with copies of their text (migration 0018), so they "
                          "survive a graph that no longer has them",
    "chat_settings": "CHAT settings changed in the UI on the server (migration 0019)",
    "chat_status": "whether CHAT on that server is paused for an update",
}
GRAPH_TABLES: dict[str, str] = {
    "alembic_version": "the graph's migration version; it must match on both sides",
    "graph_version_state": "the graph's version counter and its embedding model",
    "ontology_classes": "the ontology", "ontology_object_properties": "the ontology",
    "ontology_data_properties": "the ontology", "ontology_instances": "the ontology",
    "documents": "the documents in the graph", "chunks": "their passages and vectors",
    "entities": "what the documents name", "time_instances": "dates found in them",
    "graph_relationships": "the links between all of the above",
    "intelligence_artifacts": "summaries, claims, findings and table metadata",
    "artifact_sources": "where each artifact came from",
    "term_aliases": "other names of entities and classes", "term_alias_judgements": "decisions on those names",
    "deleted_documents": "documents deleted for good from THIS graph. It records removals from the graph, so it "
                         "travels with it; saved answers keep their own copies of the text",
}
DATA_TABLE_MARK = "yegi-structured-data:"  # comment on a loaded data table: graph side
EXTENSION_OBJECTS = re.compile(
    r"\bpublic\.(vector|halfvec|sparsevec|bit_\w+|vector_\w+_ops|halfvec_\w+_ops|sparsevec_\w+_ops|"
    r"gin_trgm_ops|gist_trgm_ops|similarity\w*|word_similarity\w*|l2_distance|cosine_distance|inner_product)\b")
_SECTIONS = ("pre-data", "data", "post-data")


# --- the address ----------------------------------------------------------------

@dataclass(frozen=True)
class Target:
    host: str
    port: int
    user: str
    password: str
    database: str
    tls: bool

    def secrets(self) -> list[str]:
        return [s for s in (self.password, self.host, self.user, self.user.split(".")[-1]) if s and len(s) > 2]

    def libpq_env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("PG")}
        env.update(PGHOST=self.host, PGPORT=str(self.port), PGUSER=self.user, PGPASSWORD=self.password,
                   PGDATABASE=self.database, PGAPPNAME=APP, PGSSLMODE="require" if self.tls else "prefer",
                   PGCONNECT_TIMEOUT="20")
        return env


def _local_host(host: str) -> bool:
    return host in ("localhost", "127.0.0.1", "::1", "postgres") or host.startswith("/")


def parse(url: str) -> Target:
    raw = url.strip()
    for prefix in ("postgresql+asyncpg://", "postgres://"):
        if raw.startswith(prefix):
            raw = "postgresql://" + raw[len(prefix):]
    if not raw.startswith("postgresql://"):
        raise IngestError(f"{ENV} must be a postgresql:// address.")
    parts = urlsplit(raw)
    query = dict(kv.split("=", 1) for kv in parts.query.split("&") if "=" in kv)
    host = parts.hostname or ""
    if not host or not parts.username:
        raise IngestError(f"{ENV} needs a host and a user.")
    tls = not _local_host(host) or query.get("sslmode") in ("require", "verify-ca", "verify-full")
    return Target(host=host, port=parts.port or 5432, user=unquote(parts.username), password=unquote(parts.password or ""),
                  database=(parts.path or "/postgres").lstrip("/") or "postgres", tls=tls)


def target() -> Target:
    secret = get_settings().yegi_server_database_url
    value = secret.get_secret_value() if secret else ""
    if not value.strip():
        raise IngestError(f"No server is set. Put the server's database address in .env as {ENV}, then run "
                          "`docker compose up -d` (the address is read when the container is created).")
    return parse(value)


def configured() -> bool:
    secret = get_settings().yegi_server_database_url
    return bool(secret and secret.get_secret_value().strip())


_URL = re.compile(r"postgres(?:ql)?(?:\+\w+)?://\S+")


def scrub(message: str, t: Target | None = None) -> str:
    """No address, host, user or password in anything shown or logged."""
    out = _URL.sub("<server address>", str(message))
    for s in sorted((t.secrets() if t else []), key=len, reverse=True):
        out = out.replace(s, "<server>")
    return out


async def connect(t: Target, *, timeout: float = 20) -> asyncpg.Connection:
    ctx: ssl.SSLContext | None = None
    if t.tls:
        # Supabase's chain is not in this image's trust store (the app's other
        # Supabase connections do the same); the connection is still TLS only.
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    try:
        return await asyncpg.connect(host=t.host, port=t.port, user=t.user, password=t.password, database=t.database,
                                     ssl=ctx if t.tls else False, timeout=timeout, statement_cache_size=0,
                                     server_settings={"application_name": APP})
    except Exception as exc:
        raise IngestError(f"The server could not be reached: {scrub(exc, t)}") from exc


def encrypted(con: asyncpg.Connection) -> bool:
    transport = getattr(con, "_transport", None)
    return bool(transport and transport.get_extra_info("sslcontext"))


def local_target() -> Target:
    dsn = get_settings().database_url.replace("postgresql+asyncpg://", "postgresql://")
    return parse(dsn)


# --- facts about a graph ----------------------------------------------------------

async def schema_tables(con: asyncpg.Connection, schema: str) -> dict[str, str | None]:
    rows = await con.fetch("SELECT c.relname, obj_description(c.oid, 'pg_class') AS d FROM pg_class c "
                           "WHERE c.relnamespace = to_regnamespace($1) AND c.relkind IN ('r', 'p') ORDER BY 1", schema)
    return {r["relname"]: r["d"] for r in rows}


def side_of(table: str, comment: str | None) -> tuple[str | None, str]:
    if table in CHAT_TABLES:
        return "chat", CHAT_TABLES[table]
    if table in GRAPH_TABLES:
        return "graph", GRAPH_TABLES[table]
    if (comment or "").startswith(DATA_TABLE_MARK):
        return "graph", "a data table loaded by a run"
    return None, "unknown: this version of YEGI does not know whose table it is"


async def graph_facts(con: asyncpg.Connection, schema: str = SCHEMA) -> dict[str, Any]:
    tables = await schema_tables(con, schema)
    sides = {t: side_of(t, c) for t, c in tables.items()}
    graph = sorted(t for t, (s, _) in sides.items() if s == "graph")
    q = schema
    counts = {t: await con.fetchval(f'SELECT count(*) FROM "{q}"."{t}"') for t in graph}
    size = await con.fetchval(
        "SELECT coalesce(sum(pg_total_relation_size(c.oid)), 0) FROM pg_class c "
        "WHERE c.relnamespace = to_regnamespace($1) AND c.relkind IN ('r', 'p') AND c.relname = ANY($2)", schema, graph)
    indexes = await con.fetchval("SELECT count(*) FROM pg_indexes WHERE schemaname = $1 AND tablename = ANY($2)",
                                 schema, graph)
    version = await con.fetchval(f'SELECT version_num FROM "{q}".alembic_version') if "alembic_version" in tables else None
    stamp = await con.fetchval(f'SELECT embedding_model FROM "{q}".graph_version_state WHERE id = 1') \
        if "graph_version_state" in tables else None
    dims = await con.fetchval(
        "SELECT format_type(a.atttypid, a.atttypmod) FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid "
        "WHERE c.relnamespace = to_regnamespace($1) AND c.relname = 'chunks' AND a.attname = 'embedding'", schema)
    vectors = bool(await con.fetchval(f'SELECT EXISTS (SELECT 1 FROM "{q}".chunks WHERE embedding IS NOT NULL)')) \
        if "chunks" in tables else False
    ocre = await con.fetchval(f"SELECT count(*) FROM \"{q}\".ontology_classes WHERE iri LIKE 'http://purl.org/net/OCRe%' "
                              "OR iri LIKE 'https://purl.org/net/OCRe%'") if "ontology_classes" in tables else 0
    chat = {t: await con.fetchval(f'SELECT count(*) FROM "{q}"."{t}"') for t, (s, _) in sides.items() if s == "chat"}
    return {"tables": sides, "graph_tables": graph, "counts": counts, "bytes": int(size or 0), "indexes": int(indexes or 0),
            "version": version, "embedding_model": stamp or ("text-embedding-3-small (from before stamps)" if vectors else None),
            "dimensions": dims, "ocre_classes": int(ocre or 0), "chat_rows": chat}


async def extension_schemas(con: asyncpg.Connection) -> dict[str, tuple[str, str]]:
    rows = await con.fetch("SELECT e.extname, n.nspname, e.extversion FROM pg_extension e "
                           "JOIN pg_namespace n ON n.oid = e.extnamespace WHERE e.extname IN ('vector', 'pg_trgm')")
    return {r["extname"]: (r["nspname"], r["extversion"]) for r in rows}


# --- the report a dry run shows -----------------------------------------------------

@dataclass
class Report:
    lines: list[str] = field(default_factory=list)
    refusals: list[str] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)

    def say(self, line: str) -> None:
        self.lines.append(line)

    def refuse(self, why: str) -> None:
        self.refusals.append(why)

    def text(self) -> str:
        out = list(self.lines)
        if self.refusals:
            out += ["", "Refused, nothing will be written to the server:"] + [f"  - {r}" for r in self.refusals]
        return "\n".join(out)


@dataclass
class Options:
    replace_in_place: bool = False
    private_confirmed: bool = False
    quota_mb: float = 500
    room_share: float = 0.2


def server_settings() -> dict[str, Any]:
    """config.yaml `server:` (Settings → Server changes it for runs started in the UI)."""
    return get_settings().app_config.get("server") or {}


def backups_dir() -> Path:
    return Path(os.environ.get("YEGI_BACKUPS_DIR") or REPO_ROOT / "backups")


def _mb(n: float) -> str:
    return f"{n / 1e6:,.1f} MB"


async def inspect(t: Target, opts: Options, *, local: Target | None = None) -> Report:
    """Every check, with nothing written. The same report for --dry-run and before a write."""
    r = Report()
    local = local or local_target()
    lc = await connect(local)
    try:
        mine = await graph_facts(lc)
        mine_ext = await extension_schemas(lc)
        local_major = int(await lc.fetchval("SHOW server_version_num")) // 10000
        code = await schema_code(lc, SCHEMA)
    finally:
        await lc.close()
    sc = await connect(t)
    try:
        if not t.tls and not _local_host(t.host):
            r.refuse("the connection to the server is not encrypted")
        is_tls = encrypted(sc)
        r.facts["encrypted"] = is_tls
        if t.tls and not is_tls:
            r.refuse("the server did not accept an encrypted connection")
        if (await _same_database(t, local)):
            r.refuse("the server's address leads to this computer's own graph database")
        version_num = int(await sc.fetchval("SHOW server_version_num"))
        has_schema = await sc.fetchval("SELECT to_regnamespace($1) IS NOT NULL", SCHEMA)
        theirs = await graph_facts(sc) if has_schema else None
        their_ext = await extension_schemas(sc)
        previous = await sc.fetchval("SELECT to_regnamespace($1) IS NOT NULL", PREVIOUS)
        prev_bytes = int(await sc.fetchval(
            "SELECT coalesce(sum(pg_total_relation_size(c.oid)), 0) FROM pg_class c WHERE c.relnamespace = "
            "to_regnamespace($1) AND c.relkind IN ('r', 'p')", PREVIOUS) or 0) if previous else 0
        prev_when = await sc.fetchval(
            "SELECT obj_description(to_regnamespace($1), 'pg_namespace')", PREVIOUS) if previous else None
        db_bytes = int(await sc.fetchval("SELECT pg_database_size(current_database())"))
        leftover = int(await sc.fetchval(
            "SELECT coalesce(sum(pg_total_relation_size(c.oid)), 0) FROM pg_class c WHERE c.relnamespace = "
            "to_regnamespace($1) AND c.relkind IN ('r', 'p')", INCOMING) or 0)
        busy = not await sc.fetchval("SELECT pg_try_advisory_lock($1)", LOCK)
        if not busy:
            await sc.execute("SELECT pg_advisory_unlock($1)", LOCK)
        pooled_tx = t.port == 6543
    finally:
        await sc.close()

    r.facts.update(local=mine, server=theirs, extensions={"local": mine_ext, "server": their_ext},
                   server_major=version_num // 10000, local_major=local_major, previous=previous,
                   previous_bytes=prev_bytes, database_bytes=db_bytes, leftover_bytes=leftover)
    r.say("Publish to the server: what would be sent")
    r.say(f"  From: this computer's graph ({len(mine['graph_tables'])} graph tables, {_mb(mine['bytes'])}, "
          f"migration {mine['version']}).")
    r.say("  " + ", ".join(f"{k}: {mine['counts'].get(k, 0):,}" for k in
                           ("documents", "chunks", "entities", "ontology_classes", "graph_relationships")
                           if k in mine["counts"]))
    r.say(f"  To: the server in {ENV} (Postgres {version_num // 10000}, "
          f"{'encrypted' if r.facts['encrypted'] else 'NOT encrypted'}).")

    # Every table on both sides has a side.
    for where, facts in (("this computer", mine), ("the server", theirs)):
        for table, (side, _) in (facts or {}).get("tables", {}).items() if facts else ():
            if side is None:
                r.refuse(f"{where} has a table graphrag.{table} whose side is unknown; update YEGI first")
    if code:
        r.refuse(f"this computer's graphrag schema has {', '.join(code)}: the load renames the schema in SQL, and "
                 "inside a function or trigger body that would leave it pointing at graphrag_incoming after the "
                 "switch. YEGI makes none there; move it to another schema or drop it first")
    if busy:
        r.refuse("another publish or roll back is running on the server")
    if pooled_tx:
        r.refuse("the address uses the transaction pooler (port 6543): use the session pooler (port 5432), "
                 "which keeps one connection for the whole publish")
    if mine["ocre_classes"] and not opts.private_confirmed:
        r.refuse(f"the graph has {mine['ocre_classes']} OCRe classes, which may not be redistributed. Publish only "
                 "to a private deployment: confirm that only you and people you trust with a private copy can use it, "
                 "and that its token is not shared publicly")

    # Versions.
    if theirs is None:
        r.refuse(f"the server has no {SCHEMA} schema: run its migrations first (`cli db-migrate` with its address)")
    else:
        if theirs["version"] != mine["version"]:
            r.refuse(f"migration versions differ: this computer {mine['version']}, the server {theirs['version']}. "
                     "Migrate the older side first")
        if theirs["embedding_model"] and mine["embedding_model"] and theirs["embedding_model"] != mine["embedding_model"]:
            r.refuse(f"embedding models differ: this graph {mine['embedding_model']}, the server's "
                     f"{theirs['embedding_model']}; CHAT there would search with the wrong model")
        if theirs["dimensions"] and mine["dimensions"] and theirs["dimensions"] != mine["dimensions"]:
            r.refuse(f"vector sizes differ: {mine['dimensions']} here, {theirs['dimensions']} on the server")
    if "vector" not in their_ext:
        r.refuse("the server has no pgvector extension: enable \"vector\" in its dashboard")
    if "pg_trgm" in mine_ext and "pg_trgm" not in their_ext:
        r.refuse("the server has no pg_trgm extension: enable it in its dashboard")
    if version_num // 10000 < local_major:
        r.say(f"  Note: the server runs Postgres {version_num // 10000}, this computer {local_major}; the copy is sent "
              "as SQL and checked there.")
    for ext, (schema, _) in their_ext.items():
        if ext in mine_ext and mine_ext[ext][0] != schema:
            r.say(f"  Extension {ext}: in schema {schema} on the server, {mine_ext[ext][0]} here; names are mapped.")
    for tool in ("pg_dump", "pg_restore", "psql"):
        if not shutil.which(tool):
            r.refuse(f"{tool} is not installed here (the ingestion container has it)")
    folder = backups_dir()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".yegi-write-test"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
    except OSError:
        r.refuse(f"the backups folder {folder} cannot be written here. On Linux the container's user (10001) needs "
                 "it: `docker compose run --rm --user root --entrypoint chown ingestion -R 10001 /backups`")

    # Space.
    quota = opts.quota_mb * 1e6
    room = opts.room_share * quota
    incoming = mine["bytes"]
    keep_old = not opts.replace_in_place
    after = db_bytes - prev_bytes - leftover + incoming
    r.facts.update(after_bytes=after, quota_bytes=quota)
    r.say("")
    r.say(f"  Space: the server's database is {_mb(db_bytes)} of {_mb(quota)}"
          + (f", of which the graph kept for Roll back is {_mb(prev_bytes)}" if previous else "") + ".")
    if keep_old:
        r.say(f"  With the new graph loaded beside the current one: about {_mb(after)} "
              f"(room kept: {_mb(room)}).")
        current = theirs["bytes"] if theirs else 0
        inplace = db_bytes - prev_bytes - leftover - current + incoming
        if after + room > quota and inplace + room > quota:
            r.refuse(f"the new graph does not fit, either beside the current one or in its place: in place it would "
                     f"still be about {_mb(inplace)} plus {_mb(room)} of room, above the {_mb(quota)} quota. Make the "
                     "graph smaller, or raise the quota (Settings -> Ingestion -> Server) if the server's plan allows")
        elif after + room > quota:
            r.refuse(f"two copies do not fit: about {_mb(after)} plus {_mb(room)} of room is above the {_mb(quota)} "
                     "quota. Choose \"replace in place\" (CHAT pauses, the current graph is dropped, Roll back is only "
                     "a restore of the backup), or make the graph smaller")
    else:
        current = theirs["bytes"] if theirs else 0
        inplace = db_bytes - prev_bytes - leftover - current + incoming
        r.facts["after_bytes"] = inplace
        r.say(f"  Replace in place: about {_mb(inplace)} after the current graph is dropped.")
        if inplace + room > quota:
            r.refuse(f"the new graph does not fit even in place: about {_mb(inplace)} plus {_mb(room)} of room is above "
                     f"the {_mb(quota)} quota")

    # What changes, and the way back.
    r.say("")
    r.say("  What happens:")
    r.say(f"  1. A backup of the server's whole {SCHEMA} schema is saved to {backups_dir()} on this computer "
          "(backups/ is not in git). It contains CHAT's conversations and saved answers from the server: "
          "personal data. Keep it private, delete it when you no longer need it.")
    step = iter(range(2, 10))
    if previous:
        r.say(f"  {next(step)}. The graph kept for Roll back ({prev_when or 'an earlier publish'}, "
              f"{_mb(prev_bytes)}) is deleted first. It is NOT in the backup of step 1 (that holds {SCHEMA} only), so "
              f"it is first saved to a file of its own in {backups_dir()} (server-{PREVIOUS}-<time>.dump). After "
              "that, Roll back gives back only the graph CHAT uses now; the older one is in that file "
              "(pg_restore puts it back as its own schema).")
    if keep_old:
        r.say(f"  {next(step)}. The graph tables are loaded beside the current graph and checked; CHAT keeps answering.")
        r.say(f"  {next(step)}. One short switch: the new graph is used, the current one is kept for Roll back. "
              "CHAT waits about a second (measured through Supabase's pooler); questions already running finish "
              "first.")
    else:
        r.say(f"  {next(step)}. CHAT on the server pauses (questions are told to retry), the current graph tables are "
              "dropped, the new ones loaded and checked, then CHAT resumes. Roll back is then only a restore of the "
              "backup.")
    if theirs:
        r.say(f"  Not sent, not replaced: the server's conversations and saved answers "
              f"({theirs['chat_rows'].get('conversations', 0):,} conversations, "
              f"{theirs['chat_rows'].get('retrieval_evidence', 0):,} saved sources) and its CHAT settings.")
    if not r.refusals:
        r.say("")
        r.say("All checks passed.")
    return r


async def _same_database(a: Target, b: Target) -> bool:
    if (a.host, a.port, a.database) == (b.host, b.port, b.database):
        return True
    with contextlib.suppress(Exception):
        one, two = await connect(a), await connect(b)
        try:
            key = 2_041_127_020
            tr = one.transaction()
            await tr.start()
            await one.execute("SELECT pg_advisory_xact_lock($1)", key)
            free = await two.fetchval("SELECT pg_try_advisory_xact_lock($1)", key)
            await tr.rollback()
            return not free
        finally:
            await one.close()
            await two.close()
    return False


# --- running the Postgres tools ---------------------------------------------------------

async def _tool(args: list[str], t: Target, *, stdin: Any = None) -> bytes:
    proc = await asyncio.create_subprocess_exec(*args, env=t.libpq_env(), stdin=stdin,
                                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await proc.communicate()
    if proc.returncode:
        raise IngestError(f"{args[0]} failed: {scrub(err.decode(errors='replace').strip()[-800:], t)}")
    return out


class Rewriter:
    """The SQL pg_restore writes, made to load beside the live graph: the schema
    renamed and extension objects pointed at the server's schema, in DDL only
    (COPY data rows are never touched); statements about CHAT's tables and
    settings an older server does not know are left out."""

    def __init__(self, *, from_schema: str, to_schema: str, ext_map: dict[str, str],
                 drop_prefixes: tuple[str, ...] = (), skip_tables: tuple[str, ...] = tuple(CHAT_TABLES)) -> None:
        self.from_schema, self.to_schema, self.ext_map, self.drop = from_schema, to_schema, ext_map, drop_prefixes
        self.skip = re.compile(rf'\b{re.escape(from_schema)}\."?({"|".join(map(re.escape, skip_tables))})"?(?!\w)') \
            if skip_tables else None
        self.buf: list[str] = []
        self.copy: str | None = None  # inside COPY data: "keep" or "skip"

    def _ddl(self, text: str) -> str:
        text = re.sub(rf'(?<![\w"]){re.escape(self.from_schema)}\.', f"{self.to_schema}.", text)
        text = re.sub(rf"\bSCHEMA {re.escape(self.from_schema)}\b", f"SCHEMA {self.to_schema}", text)
        if self.ext_map:
            text = EXTENSION_OBJECTS.sub(
                lambda m: f"{self.ext_map.get(_ext_of(m.group(1)), 'public')}.{m.group(1)}", text)
        return text

    def _skipped(self, text: str) -> bool:
        return bool(self.skip and self.skip.search(text))

    def feed(self, line: str) -> list[str]:
        if self.copy:
            keep = self.copy == "keep"
            if line in ("\\.\n", "\\."):
                self.copy = None
            return [line] if keep else []
        if not self.buf and line.startswith("COPY ") and "FROM stdin;" in line:
            self.copy = "skip" if self._skipped(line) else "keep"
            return [] if self.copy == "skip" else [self._ddl(line)]
        if not self.buf and (not line.strip() or line.startswith(("--", "\\"))):
            return [line]
        self.buf.append(line)
        if not line.rstrip().endswith(";"):
            return []
        stmt, self.buf = "".join(self.buf), []
        if stmt.startswith(self.drop) if self.drop else False:
            return []
        return [] if self._skipped(stmt) else [self._ddl(stmt)]

    def flush(self) -> list[str]:
        rest, self.buf = "".join(self.buf), []
        return [self._ddl(rest)] if rest.strip() else []


def _ext_of(name: str) -> str:
    return "pg_trgm" if "trgm" in name or "similarity" in name else "vector"


LOAD_APP = f"{APP}-load"
_READ = 1 << 20  # bytes per read; a line (a COPY row) may be any length


async def _lines(stream: asyncio.StreamReader) -> AsyncIterator[bytes]:
    """A tool's output line by line, however long a line is (asyncio's own line
    reader stops at 64 KiB, and one COPY row of a graph can be megabytes)."""
    pending = bytearray()
    while chunk := await stream.read(_READ):
        pending += chunk
        end = pending.rfind(b"\n")
        if end < 0:
            continue
        start = 0
        while (nl := pending.find(b"\n", start, end + 1)) >= 0:
            yield bytes(pending[start:nl + 1])
            start = nl + 1
        del pending[:end + 1]
    if pending:
        yield bytes(pending)


async def _stop(*procs: asyncio.subprocess.Process) -> None:
    """End the tools of a failed load, so their open transaction ends with them
    (its locks would otherwise hold up dropping what was loaded)."""
    for proc in procs:  # killed first: psql given end-of-input inside -1 would commit what it had
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
    for proc in procs:
        if proc.stdin and not proc.stdin.is_closing():
            proc.stdin.close()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), 30)


async def _restore(dump: Path, t: Target, *, from_schema: str, ext_map: dict[str, str], server_major: int,
                   settings: dict[str, Any], say: Callable[[str], None]) -> dict[str, float]:
    """pg_restore → rewritten SQL → psql, one section at a time, each in one
    transaction, timed. statement_timeout off: the vector index can take minutes."""
    preamble = ("SET statement_timeout = 0;\nSET lock_timeout = 0;\nSET idle_in_transaction_session_timeout = 0;\n"
                f"SET maintenance_work_mem = '{settings.get('maintenance_work_mem', '64MB')}';\n")
    drop = ("SET transaction_timeout",) if server_major < 17 else ()
    seconds: dict[str, float] = {}
    for section in _SECTIONS:
        began = time.monotonic()
        rewriter = Rewriter(from_schema=from_schema, to_schema=INCOMING, ext_map=ext_map, drop_prefixes=drop)
        restore = await asyncio.create_subprocess_exec(
            "pg_restore", "--no-owner", "--no-privileges", f"--section={section}", "-f", "-", str(dump),
            env=t.libpq_env(), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        # Named, so a failed publish can end this session on the server even when
        # its psql is gone and the connection is not (a pooler, a lost client).
        psql = await asyncio.create_subprocess_exec("psql", "-X", "-q", "-v", "ON_ERROR_STOP=1", "-1",
                                                    env=t.libpq_env() | {"PGAPPNAME": LOAD_APP},
                                                    stdin=asyncio.subprocess.PIPE,
                                                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
        assert restore.stdout and psql.stdin
        try:
            try:
                psql.stdin.write(preamble.encode())
                async for raw in _lines(restore.stdout):
                    for out in rewriter.feed(raw.decode()):
                        psql.stdin.write(out.encode())
                    await psql.stdin.drain()
                for out in rewriter.flush():
                    psql.stdin.write(out.encode())
                psql.stdin.close()
            except (BrokenPipeError, ConnectionResetError):
                pass
        except BaseException:
            await _stop(restore, psql)
            raise
        _, perr = await psql.communicate()
        rerr = await restore.stderr.read() if restore.stderr else b""
        await restore.wait()
        if restore.returncode or psql.returncode:
            text = (perr or rerr).decode(errors="replace").strip()[-800:]
            raise IngestError(f"Loading the graph on the server failed ({section}): {scrub(text, t)}")
        seconds[section] = round(time.monotonic() - began, 1)
        say(f"  loaded {section}: {seconds[section]} s")
    return seconds


# --- checks of what was loaded ---------------------------------------------------------

async def _check_incoming(con: asyncpg.Connection, mine: dict[str, Any], ext_schema: str) -> list[str]:
    problems: list[str] = []
    theirs = await graph_facts(con, INCOMING)
    for t, n in mine["counts"].items():
        if theirs["counts"].get(t) != n:
            problems.append(f"{t}: {theirs['counts'].get(t)} rows on the server, {n} here")
    if theirs["indexes"] != mine["indexes"]:
        problems.append(f"{theirs['indexes']} indexes on the server, {mine['indexes']} here")
    if theirs["version"] != mine["version"]:
        problems.append(f"migration {theirs['version']} on the server, {mine['version']} here")
    if mine["counts"].get("chunks"):
        try:
            got = await con.fetch(
                f'SELECT id FROM {INCOMING}.chunks WHERE embedding IS NOT NULL ORDER BY embedding '
                f'OPERATOR({ext_schema}.<=>) (SELECT embedding FROM {INCOMING}.chunks WHERE embedding IS NOT NULL '
                'LIMIT 1) LIMIT 3')
            if mine.get("embedding_model") and not got:
                problems.append("a vector search found nothing")
        except Exception as exc:
            problems.append(f"a vector search failed: {type(exc).__name__}")
    return problems


async def schema_code(con: asyncpg.Connection, schema: str) -> list[str]:
    """Functions, procedures and triggers in the schema (a trigger's function may
    live elsewhere; its definition names the table). Constraint triggers that
    Postgres makes for foreign keys are not counted."""
    routines = await con.fetch(
        "SELECT p.proname, p.prokind::text AS kind FROM pg_proc p WHERE p.pronamespace = to_regnamespace($1) "
        "ORDER BY 1", schema)
    triggers = await con.fetch(
        "SELECT t.tgname, c.relname FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid "
        "WHERE c.relnamespace = to_regnamespace($1) AND NOT t.tgisinternal ORDER BY 1", schema)
    kinds = {"f": "function", "p": "procedure", "a": "aggregate", "w": "window function"}
    return ([f"{kinds.get(r['kind'], 'function')} {r['proname']}" for r in routines]
            + [f"trigger {r['tgname']} on {r['relname']}" for r in triggers])


async def _privileges(con: asyncpg.Connection, schema: str) -> dict[str, Any]:
    """The owner and grants of a schema and its tables, to give to its replacement."""
    ns = await con.fetchrow("SELECT nspowner::regrole::text AS owner, nspacl::text[] AS acl FROM pg_namespace "
                            "WHERE nspname = $1", schema)
    tables = await con.fetch(
        "SELECT relname, relowner::regrole::text AS owner, relacl::text[] AS acl, relkind::text AS relkind FROM pg_class "
        "WHERE relnamespace = to_regnamespace($1) AND relkind IN ('r', 'p', 'S')", schema)
    defaults = await con.fetch(
        "SELECT defaclrole::regrole::text AS role, defaclobjtype AS kind, defaclacl::text[] AS acl FROM pg_default_acl "
        "WHERE defaclnamespace = to_regnamespace($1)", schema)
    return {"owner": ns["owner"] if ns else None, "acl": list(ns["acl"] or []) if ns else [],
            "tables": {r["relname"]: {"owner": r["owner"], "acl": list(r["acl"] or []), "kind": r["relkind"]}
                       for r in tables},
            "defaults": [dict(r) | {"acl": list(r["acl"] or [])} for r in defaults]}


_PRIV = {"r": "SELECT", "a": "INSERT", "w": "UPDATE", "d": "DELETE", "D": "TRUNCATE", "x": "REFERENCES",
         "t": "TRIGGER", "U": "USAGE", "C": "CREATE", "X": "EXECUTE", "m": "MAINTAIN"}
_DEFAULT_KIND = {"r": "TABLES", "S": "SEQUENCES", "f": "FUNCTIONS", "T": "TYPES", "n": "SCHEMAS"}


def _grants(acl: list[str], what: str) -> list[str]:
    """`grantee=privs/grantor` items as GRANT statements. Empty grantee: PUBLIC."""
    out = []
    for item in acl:
        grantee, _, rest = item.partition("=")
        privs = rest.split("/")[0]
        who = "PUBLIC" if not grantee else f'"{grantee.strip(chr(34))}"'
        names = [_PRIV[c] for c in privs.replace("*", "") if c in _PRIV]
        if names:
            out.append(f"GRANT {', '.join(names)} ON {what} TO {who}")
    return out


def _quote_role(role: str) -> str:
    return '"' + role.strip('"').replace('"', '""') + '"'


async def _apply_privileges(con: asyncpg.Connection, old: dict[str, Any], schema: str) -> None:
    if not old.get("owner"):
        return
    owner = _quote_role(old["owner"])
    await con.execute(f"ALTER SCHEMA {schema} OWNER TO {owner}")
    for stmt in _grants(old["acl"], f"SCHEMA {schema}"):
        await con.execute(stmt)
    common: list[str] = []
    graph_acls = [v["acl"] for k, v in old["tables"].items() if k not in CHAT_TABLES and v["kind"] != "S"]
    if graph_acls:
        common = max(graph_acls, key=graph_acls.count)
    for r in await con.fetch("SELECT relname, relkind::text AS relkind FROM pg_class WHERE relnamespace = to_regnamespace($1) "
                             "AND relkind IN ('r', 'p', 'S')", schema):
        name, kind = r["relname"], r["relkind"]
        before = old["tables"].get(name, {})
        what = f'{"SEQUENCE" if kind == "S" else "TABLE"} {schema}."{name}"'
        if kind != "S":
            await con.execute(f'ALTER TABLE {schema}."{name}" OWNER TO {_quote_role(before.get("owner") or old["owner"])}')
        for stmt in _grants(before.get("acl") or ([] if kind == "S" else common), what):
            await con.execute(stmt)
    for d in old["defaults"]:
        kind = _DEFAULT_KIND.get(d["kind"])
        if not kind:
            continue
        for stmt in _grants(d["acl"], kind):
            await con.execute(f"ALTER DEFAULT PRIVILEGES FOR ROLE {_quote_role(d['role'])} IN SCHEMA {schema} "
                              + stmt.replace(f" ON {kind}", f" ON {kind}"))


# --- the switch -----------------------------------------------------------------------------

async def _moves(con: asyncpg.Connection, source: str, dest: str) -> list[str]:
    tables = await schema_tables(con, source)
    return [f'ALTER TABLE {source}."{t}" SET SCHEMA {dest}' for t in tables if t in CHAT_TABLES]


async def switch(con: asyncpg.Connection, statements: Callable[[asyncpg.Connection], Any], *,
                 lock_timeout_s: float, attempts: int, pause_s: float, say: Callable[[str], None]) -> None:
    """One transaction, tried `attempts` times with a short lock_timeout, so a
    rename waiting behind a long query never holds up every new query. Gives up
    with nothing changed."""
    for attempt in range(1, attempts + 1):
        tr = con.transaction()
        await tr.start()
        try:
            await con.execute(f"SET LOCAL lock_timeout = '{int(lock_timeout_s * 1000)}ms'")
            for stmt in await statements(con):
                await con.execute(stmt)
        except asyncpg.exceptions.LockNotAvailableError:
            await tr.rollback()
            say(f"  the switch waited {lock_timeout_s:g} s for a query on the server (try {attempt} of {attempts})")
            if attempt < attempts:
                await asyncio.sleep(pause_s)
            continue
        except BaseException:
            await tr.rollback()
            raise
        await tr.commit()
        return
    raise IngestError(f"The switch could not get its locks in {attempts} tries: a query on the server kept CHAT's "
                      "tables busy. Nothing was changed; publish again later.")


def _swap_statements(*, drop_old: bool) -> Callable[[asyncpg.Connection], Any]:
    """graphrag → graphrag_previous, graphrag_incoming → graphrag, CHAT's tables into the new one."""
    async def build(con: asyncpg.Connection) -> list[str]:
        chat = [t for t in await schema_tables(con, SCHEMA) if t in CHAT_TABLES]
        out = [f"ALTER SCHEMA {SCHEMA} RENAME TO {PREVIOUS}", f"ALTER SCHEMA {INCOMING} RENAME TO {SCHEMA}"]
        out += [f'ALTER TABLE {PREVIOUS}."{t}" SET SCHEMA {SCHEMA}' for t in chat]
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        if drop_old:
            out.append(f"DROP SCHEMA {PREVIOUS} CASCADE")
        else:
            out.append(f"COMMENT ON SCHEMA {PREVIOUS} IS 'replaced by a publish on {stamp}'")
        out.append(f"COMMENT ON SCHEMA {SCHEMA} IS 'published on {stamp}'")
        return out
    return build


def _rollback_statements() -> Callable[[asyncpg.Connection], Any]:
    """The same switch backwards; CHAT's tables move along again."""
    async def build(con: asyncpg.Connection) -> list[str]:
        chat = [t for t in await schema_tables(con, SCHEMA) if t in CHAT_TABLES]
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        return [f"ALTER SCHEMA {SCHEMA} RENAME TO {SWAP}", f"ALTER SCHEMA {PREVIOUS} RENAME TO {SCHEMA}",
                *[f'ALTER TABLE {SWAP}."{t}" SET SCHEMA {SCHEMA}' for t in chat],
                f"ALTER SCHEMA {SWAP} RENAME TO {PREVIOUS}",
                f"COMMENT ON SCHEMA {PREVIOUS} IS 'given back by Roll back on {stamp}'",
                f"COMMENT ON SCHEMA {SCHEMA} IS 'in use again after Roll back on {stamp}'"]
    return build


# --- the whole publish ---------------------------------------------------------------------------

@contextlib.asynccontextmanager
async def _server_lock(t: Target) -> AsyncIterator[asyncpg.Connection]:
    """One publish or roll back at a time; the session holds the lock."""
    con = await connect(t)
    try:
        if not await con.fetchval("SELECT pg_try_advisory_lock($1)", LOCK):
            raise IngestError("Another publish or roll back is running on the server.")
        try:
            yield con
        finally:
            with contextlib.suppress(Exception):
                await con.execute("SELECT pg_advisory_unlock($1)", LOCK)
    finally:
        with contextlib.suppress(Exception):
            await con.close()


async def backup(t: Target, say: Callable[[str], None]) -> Path:
    """The server's whole graph schema, CHAT's tables included, checked readable."""
    folder = backups_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"server-graphrag-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.dump"
    began = time.monotonic()
    await _tool(["pg_dump", "-Fc", "-n", SCHEMA, "-f", str(path)], t)
    with contextlib.suppress(OSError):
        path.chmod(0o600)
    listed = await _tool(["pg_restore", "--list", str(path)], t)
    if b"TABLE DATA" not in listed and b"TABLE" not in listed:
        raise IngestError(f"The backup {path.name} could not be read back; nothing was changed on the server.")
    say(f"Backup of the server saved: {path} ({_mb(path.stat().st_size)}, {time.monotonic() - began:.0f} s). "
        "It holds the server's conversations: personal data.")
    return path


async def backup_previous(t: Target, say: Callable[[str], None]) -> Path:
    """The graph kept for Roll back (graphrag_previous), in a file of its own,
    before a publish deletes it: the backup of graphrag does not hold it."""
    folder = backups_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"server-{PREVIOUS}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.dump"
    began = time.monotonic()
    await _tool(["pg_dump", "-Fc", "-n", PREVIOUS, "-f", str(path)], t)
    with contextlib.suppress(OSError):
        path.chmod(0o600)
    listed = await _tool(["pg_restore", "--list", str(path)], t)
    if b"TABLE" not in listed:
        raise IngestError(f"The backup {path.name} of the graph kept for Roll back could not be read back; "
                          "nothing was changed on the server.")
    say(f"Backup of the graph kept for Roll back saved: {path} ({_mb(path.stat().st_size)}, "
        f"{time.monotonic() - began:.0f} s).")
    return path


async def _dump_local(local: Target, folder: Path) -> Path:
    path = folder / "graph.dump"
    args = ["pg_dump", "-Fc", "-n", SCHEMA, "-f", str(path)] + [f"--exclude-table={SCHEMA}.{t}" for t in CHAT_TABLES]
    await _tool(args, local)
    return path


async def _ensure_status_table(con: asyncpg.Connection) -> None:
    await con.execute(
        f"CREATE TABLE IF NOT EXISTS {SCHEMA}.chat_status (id integer PRIMARY KEY CHECK (id = 1), "
        "updating boolean NOT NULL DEFAULT false, reason text, retry_after_seconds integer NOT NULL DEFAULT 10, "
        "expires_at timestamptz, changed_at timestamptz NOT NULL DEFAULT now())")
    await con.execute(f"INSERT INTO {SCHEMA}.chat_status (id) VALUES (1) ON CONFLICT (id) DO NOTHING")


async def _pause(con: asyncpg.Connection, on: bool, minutes: int = 60) -> None:
    await _ensure_status_table(con)
    await con.execute(
        f"UPDATE {SCHEMA}.chat_status SET updating = $1, reason = $2, changed_at = now(), "
        "expires_at = CASE WHEN $1 THEN now() + make_interval(mins => $3) END WHERE id = 1",
        on, "The knowledge graph is being replaced." if on else None, minutes)


@dataclass
class Result:
    backup: Path | None
    seconds: dict[str, float]
    kept_previous: bool
    lines: list[str]


async def publish(opts: Options, *, say: Callable[[str], None], source: Path | None = None,
                  local: Target | None = None, server: Target | None = None) -> Result:
    """Checks, backup, load beside, check, switch. `source`: a backup to restore
    instead of this computer's graph (the way back after a replace in place)."""
    t = server or target()
    local = local or local_target()
    settings = server_settings()
    lines: list[str] = []

    def note(line: str) -> None:
        lines.append(scrub(line, t))
        say(scrub(line, t))

    report = await inspect(t, opts, local=local)
    if report.refusals:
        raise IngestError(scrub(report.text(), t))
    mine = report.facts["local"]
    ext_map = {k: v[0] for k, v in report.facts["extensions"]["server"].items()}
    ext_local = {k: v[0] for k, v in report.facts["extensions"]["local"].items()}
    ext_map = {k: v for k, v in ext_map.items() if ext_local.get(k) != v}
    vector_schema = report.facts["extensions"]["server"]["vector"][0]
    doing = "taking the server's lock"
    dropped_graph = False
    saved: Path | None = None
    try:
        async with _server_lock(t) as con:
            if await con.fetchval("SELECT to_regnamespace($1) IS NOT NULL", INCOMING):
                doing = "removing what an earlier failed publish left"
                await con.execute(f"DROP SCHEMA {INCOMING} CASCADE")
                note(f"Removed {INCOMING}, left on the server by an earlier publish that failed.")
            doing = "backing up the server's graph"
            saved = await backup(t, note)
            before = await _privileges(con, SCHEMA)
            with tempfile.TemporaryDirectory(prefix="yegi-publish-") as tmp:
                work = Path(tmp)
                doing = "exporting this computer's graph"
                dump = await _dump_local(local, work) if source is None else source
                note(f"Graph to send: {_mb(dump.stat().st_size)} compressed.")
                if report.facts["previous"]:
                    doing = "backing up the graph kept for Roll back"
                    await backup_previous(t, note)
                    await con.execute(f"DROP SCHEMA {PREVIOUS} CASCADE")
                    note("The graph kept for Roll back was deleted (its backup is above).")
                paused = False
                try:
                    if opts.replace_in_place:
                        await _pause(con, True)
                        paused = True
                        note("CHAT on the server is paused: questions are told to retry.")
                        graph = [t2 for t2, c in (await schema_tables(con, SCHEMA)).items() if side_of(t2, c)[0] == "graph"]

                        async def drops(_: asyncpg.Connection) -> list[str]:
                            return [f'DROP TABLE IF EXISTS {SCHEMA}."{g}" CASCADE' for g in graph]
                        doing = "dropping the server's current graph tables"
                        await switch(con, drops, lock_timeout_s=float(settings.get("lock_timeout_seconds", 3)),
                                     attempts=int(settings.get("lock_attempts", 5)), pause_s=2, say=note)
                        dropped_graph = True
                        note("The server's current graph tables were dropped (the backup has them).")
                    doing = "loading the graph on the server"
                    seconds = await _restore(dump, t, from_schema=SCHEMA, ext_map=ext_map,
                                             server_major=report.facts["server_major"], settings=settings, say=note)
                    doing = "checking the graph loaded on the server"
                    if source is None:
                        problems = await _check_incoming(con, mine, vector_schema)
                    else:
                        problems = []
                        if await con.fetchval(f"SELECT version_num FROM {INCOMING}.alembic_version") != mine["version"]:
                            problems.append("the backup's migration version differs from the server's")
                    if problems:
                        raise IngestError("The graph loaded on the server does not check out: " + "; ".join(problems))
                    note("Checked on the server: every table's rows, the indexes, the migration version, a vector search.")
                    doing = "giving the new graph the old owner and grants"
                    await _apply_privileges(con, before, INCOMING)
                    doing = "switching to the new graph"
                    switched = time.monotonic()
                    await switch(con, _swap_statements(drop_old=opts.replace_in_place),
                                 lock_timeout_s=float(settings.get("lock_timeout_seconds", 3)),
                                 attempts=int(settings.get("lock_attempts", 5)), pause_s=2, say=note)
                    seconds["switch"] = round(time.monotonic() - switched, 2)
                except BaseException:
                    if await _drop_incoming(con):
                        note(f"Nothing of the new graph was left on the server ({INCOMING} was removed).")
                    else:
                        note(f"{INCOMING} could not be removed now; the next publish removes it first.")
                    raise
                finally:
                    if paused:
                        with contextlib.suppress(Exception):
                            await _pause(con, False)
                            note("CHAT on the server answers again.")
    except IngestError as exc:
        raise IngestError(_failed(doing, str(exc), t, dropped_graph, saved)) from None
    except Exception as exc:
        raise IngestError(_failed(doing, plain_error(exc), t, dropped_graph, saved)) from exc
    note("Published. CHAT on the server uses the new graph"
         + ("." if opts.replace_in_place else "; the one it replaced is kept for Roll back."))
    return Result(saved, seconds, not opts.replace_in_place, lines)


async def _drop_incoming(con: asyncpg.Connection) -> bool:
    """After a failure: end the load's own session (its open transaction holds
    locks on what it loaded), then drop the incoming schema, waiting at most 10 s."""
    try:
        await con.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE application_name = $1 "
                          "AND datname = current_database() AND pid <> pg_backend_pid()", LOAD_APP)
    except Exception:  # not allowed to end it: the lock timeout below still bounds the wait
        pass
    for _ in range(3):
        try:
            async with con.transaction():
                await con.execute("SET LOCAL lock_timeout = '10s'")
                await con.execute(f"DROP SCHEMA IF EXISTS {INCOMING} CASCADE")
            return True
        except asyncpg.exceptions.LockNotAvailableError:
            await asyncio.sleep(1)
        except Exception:
            return False
    return False


def plain_error(exc: BaseException) -> str:
    """What failed, in plain words, for the error shown to the user."""
    text = str(exc)
    if isinstance(exc, (ValueError, asyncio.LimitOverrunError)) and ("limit" in text or "Separator" in text):
        return "a row of the graph was too long to read"
    if isinstance(exc, (OSError, asyncpg.exceptions.ConnectionDoesNotExistError, asyncpg.exceptions.InterfaceError)):
        return "the connection to the server was lost"
    if isinstance(exc, asyncpg.exceptions.QueryCanceledError):
        return "the server cancelled a statement that took too long"
    if isinstance(exc, asyncpg.exceptions.DiskFullError):
        return "the server ran out of space"
    if isinstance(exc, asyncpg.exceptions.InsufficientPrivilegeError):
        return "the server's role is not allowed to do this"
    return f"an unexpected error ({type(exc).__name__})"


def _failed(doing: str, why: str, t: Target, dropped_graph: bool, saved: Path | None) -> str:
    out = f"Publishing failed while {doing}: {scrub(why, t).rstrip('.')}."
    if dropped_graph:
        out += (" The server's old graph tables had already been dropped (replace in place), so CHAT has no graph "
                f"now: put it back with `ingest restore-server-backup {saved}`.")
    else:
        out += " The graph CHAT uses on the server was not changed."
    return out


async def roll_back(*, say: Callable[[str], None], server: Target | None = None) -> None:
    t = server or target()
    settings = server_settings()
    async with _server_lock(t) as con:
        if not await con.fetchval("SELECT to_regnamespace($1) IS NOT NULL", PREVIOUS):
            raise IngestError("The server has no earlier graph to go back to. After a replace in place, the way back "
                              "is `ingest restore-server-backup` with the backup's file.")
        await switch(con, _rollback_statements(), lock_timeout_s=float(settings.get("lock_timeout_seconds", 3)),
                     attempts=int(settings.get("lock_attempts", 5)), pause_s=2, say=lambda m: say(scrub(m, t)))
    say("Rolled back: CHAT on the server uses the earlier graph; the newer one is kept, so Roll back again returns to it.")


async def status() -> dict[str, Any]:
    """For the UI: whether a server is set, and what it holds. Never the address."""
    if not configured():
        return {"configured": False}
    t = target()
    con = await connect(t)
    try:
        prev = await con.fetchval("SELECT obj_description(to_regnamespace($1), 'pg_namespace')", PREVIOUS)
        has_prev = await con.fetchval("SELECT to_regnamespace($1) IS NOT NULL", PREVIOUS)
        docs = await con.fetchval(f"SELECT count(*) FROM {SCHEMA}.documents") \
            if await con.fetchval("SELECT to_regclass($1) IS NOT NULL", f"{SCHEMA}.documents") else None
        return {"configured": True, "documents": docs, "previous": bool(has_prev), "previous_note": prev}
    finally:
        await con.close()


# --- setting the server up (Settings -> Ingestion -> Server) -------------------------------

SUPABASE_ADDRESS = ("In Supabase: your project -> Connect (top of the page) -> Session pooler (port 5432) -> copy the "
                    "URI, put your database password in place of [YOUR-PASSWORD], and set it in .env as "
                    f"{ENV}=... Then run `docker compose up -d` (the address is read when the container is "
                    "created) and press Check again.")
EXTENSIONS_HOW = ("In Supabase: Database -> Extensions, search for each one and turn it on (Supabase puts them in "
                  "the schema `extensions`; that is fine). Then press Check again.")
FIX = {
    "no_address": "No server is set. " + SUPABASE_ADDRESS,
    "bad_address": "The address in .env is not a Postgres address. " + SUPABASE_ADDRESS,
    "transaction_pooler": ("The address uses Supabase's transaction pooler (port 6543), which cannot hold a publish's "
                           "lock. Copy the Session pooler address instead (port 5432). " + SUPABASE_ADDRESS),
    "cannot_connect": ("The server did not answer. Check the address (host and port 5432) and that the Supabase "
                       "project is not paused (a free project pauses after a week without use: Restore it from the "
                       "dashboard). " + SUPABASE_ADDRESS),
    "password_refused": ("The server refused the user or password. On the Session pooler the user is "
                         "postgres.<project-ref>, not postgres. To set a new password: Project Settings -> Database "
                         "-> Reset database password. Edit .env, run `docker compose up -d`, then press Check again. "
                         "If you changed .env and it is still refused, the container may still have the old value: "
                         "run `docker compose up -d` again."),
    "not_encrypted": "The server did not accept an encrypted connection. Add ?sslmode=require to the address in .env.",
    "missing_extensions": "The server needs the extensions {missing}. " + EXTENSIONS_HOW,
    "not_migrated": ("The server has no YEGI tables yet. Press Prepare the server: it creates them (YEGI's "
                     "migrations, about a minute). Nothing else on the server is changed."),
    "older": ("The server's tables are at migration {theirs}; this YEGI is at {ours}. Press Prepare the server: it "
              "backs the server's graph up first (into backups/; it holds CHAT's conversations), then migrates."),
    "newer": ("The server's tables are at migration {theirs}, newer than this YEGI ({ours}). Update YEGI here "
              "(git pull, docker compose up -d --build), then Check again. Do not prepare the server from here."),
    "ok": "Ready: a finished run can be published to this server from its page.",
}


def _head() -> str | None:
    known = _revisions()
    return known[-1] if known else None


async def check_server() -> dict[str, Any]:
    """The server's state and exactly what to do. Never the address."""
    out: dict[str, Any] = {"checked_at": datetime.now(UTC).isoformat()}

    def done(state: str, **extra: Any) -> dict[str, Any]:
        fmt = {k: (", ".join(v) if isinstance(v, list) else v) for k, v in extra.items()}
        return out | extra | {"state": state, "fix": FIX[state].format(**fmt) if fmt else FIX[state]}

    if not configured():
        return done("no_address")
    try:
        t = target()
    except IngestError:
        return done("bad_address")
    if t.port == 6543:
        return done("transaction_pooler")
    try:
        con = await connect(t, timeout=15)
    except IngestError as exc:
        cause = exc.__cause__
        refused = (asyncpg.exceptions.InvalidPasswordError, asyncpg.exceptions.InvalidAuthorizationSpecificationError)
        if isinstance(cause, refused) or "tenant or user not found" in str(cause).lower():
            return done("password_refused")
        if isinstance(cause, ConnectionError) and "ssl" in str(cause).lower():
            return done("not_encrypted")
        return done("cannot_connect", detail=plain_error(cause) if cause else "")
    try:
        if t.tls is False and not _local_host(t.host):
            return done("not_encrypted")
        ext = await extension_schemas(con)
        missing = [e for e in ("vector", "pg_trgm") if e not in ext]
        if missing:
            return done("missing_extensions", missing=missing)
        out["extensions"] = {k: v[0] for k, v in ext.items()}
        theirs = None
        if await con.fetchval("SELECT to_regclass($1) IS NOT NULL", f"{SCHEMA}.alembic_version"):
            theirs = await con.fetchval(f"SELECT version_num FROM {SCHEMA}.alembic_version")
        ours = _head()
        out["migration"] = {"server": theirs, "yegi": ours}
        if not theirs:
            return done("not_migrated")
        if ours and theirs != ours:
            known = _revisions()
            if theirs in known and ours in known and known.index(theirs) < known.index(ours):
                return done("older", theirs=theirs, ours=ours)
            return done("newer", theirs=theirs, ours=ours)
        if await con.fetchval("SELECT to_regclass($1) IS NOT NULL", f"{SCHEMA}.documents"):
            out["documents"] = await con.fetchval(f"SELECT count(*) FROM {SCHEMA}.documents")
        return done("ok")
    finally:
        await con.close()


def _revisions() -> list[str]:
    from backend.app.services.schema_check import _revisions as walk

    return walk()


async def prepare_server(*, say: Callable[[str], None]) -> dict[str, Any]:
    """Creates or migrates YEGI's tables on the server, after the user's yes.
    An older server's graph schema is backed up first."""
    state = await check_server()
    if state["state"] not in ("not_migrated", "older"):
        raise IngestError("Nothing to prepare: " + state["fix"])
    t = target()
    if state["state"] == "older":
        await backup(t, lambda line: say(scrub(line, t)))
    say("Migrating the server's tables (YEGI's migrations)...")
    env = {k: v for k, v in os.environ.items() if k != "CONVERSATIONS_DATABASE_URL"}
    env |= {"DATABASE_URL": get_settings().yegi_server_database_url.get_secret_value(),  # type: ignore[union-attr]
            "PYTHONUTF8": "1"}
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "backend.app.cli", "db-migrate", cwd=REPO_ROOT, env=env,
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out, _ = await proc.communicate()
    if proc.returncode:
        tail = scrub(out.decode(errors="replace").strip()[-800:], t)
        raise IngestError(f"Preparing the server failed: the migrations stopped. Nothing else was changed.\n{tail}")
    after = await check_server()
    say("The server is ready." if after["state"] == "ok" else after["fix"])
    return after


def options_for(plan: dict[str, Any] | None, config: dict[str, Any] | None = None, **told: Any) -> Options:
    """The run's step-11 limits first, then Settings (config.yaml `server:`)."""
    s = (config or {}).get("server") or server_settings()
    quota = ((plan or {}).get("server") or {}).get("quota_mb") or s.get("quota_mb") or 500
    return Options(quota_mb=float(quota), room_share=float(s.get("room_share", 0.2)), **told)


def to_json(r: Report) -> str:
    return json.dumps({"text": r.text(), "refusals": r.refusals}, default=str)
