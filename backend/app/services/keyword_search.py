"""Keyword (BM25) search over chunk text.

Vector search ranks a chunk by what it is ABOUT; a fact in one line of a chunk
about something else (a footer, a table note) is invisible to it, and no entity
may have been extracted from it either. Its words are still there.

* Scored at query time from `chunks.keywords` (migration 0016). Postgres
  drops stop words and folds most word forms (English).
* Rarity and average length are measured per chunk kind, so summary and
  full-text chunks are each judged against their own kind.
* OTHER NAMES (the identity layer). When the query names an entity, the
  entity's other recorded names count as the name's own words, and mined aliases
  (`term_aliases`) count half. They join the word's GROUP, which counts as one
  word however many names match. Names come only from the query's own words:
  an alias is never looked up again, so nothing chains. A name that could mean
  two entities is not used. relatedTo and other edges are never identity.
* A word in more than `COMMON` of the chunks still scores, but does not by
  itself make a chunk a hit, unless every query word is that common.

No LLM, no embedding call, nothing about a dataset.
"""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass

from sqlalchemy import text as sql_text
from sqlalchemy.ext.asyncio import AsyncSession

K1, B = 1.2, 0.75
COMMON = 0.2
ALIAS_WEIGHT = 0.5
_CFG = "pg_catalog.english"


@dataclass(frozen=True)
class Name:
    """Another name for `term`, a name written in the query."""
    term: str
    other: str
    weight: float


@dataclass(frozen=True)
class Member:
    """What counts towards one query word: its own lexeme, or another name
    (all `lexemes`, next to each other: the tsquery `match`)."""
    group: int
    match: str
    lexemes: tuple[str, ...]
    weight: float


async def available(session: AsyncSession) -> bool:
    """False on a database migration 0016 has not reached."""
    return bool((await session.execute(sql_text(
        "SELECT 1 FROM information_schema.columns WHERE table_schema = 'graphrag' "
        "AND table_name = 'chunks' AND column_name = 'keywords'"))).scalar())


async def entity_names(session: AsyncSession, terms: list[str]) -> list[Name]:
    """The other names of the entities `terms` name, exactly (ignoring case).

    An entity's own name wins; a recorded alias identifies an entity only when
    no other entity has it as a name or alias. Likewise another name is used
    only when it belongs to that entity alone."""
    terms = [t for t in dict.fromkeys(x.strip() for x in terms or [] if x) if t]
    if not terms:
        return []
    rows = (await session.execute(sql_text("""
        WITH names AS (
            SELECT e.id, e.name, true AS own FROM graphrag.entities e WHERE e.status = 'ACTIVE'
            UNION
            SELECT e.id, a, false FROM graphrag.entities e
             CROSS JOIN LATERAL jsonb_array_elements_text(
                   CASE WHEN jsonb_typeof(e.extra_metadata -> 'aliases') = 'array'
                        THEN e.extra_metadata -> 'aliases' ELSE '[]'::jsonb END) AS a
             WHERE e.status = 'ACTIVE'),
        hit AS (SELECT DISTINCT t, n.id, n.own FROM unnest(CAST(:t AS text[])) AS t
                  JOIN names n ON lower(n.name) = lower(t)),
        one AS (
            SELECT t, (array_agg(id))[1] AS id FROM hit h
             WHERE own OR NOT EXISTS (SELECT 1 FROM hit o WHERE o.t = h.t AND o.own)
             GROUP BY t HAVING count(DISTINCT id) = 1)
        SELECT DISTINCT one.t, n.name FROM one JOIN names n ON n.id = one.id
         WHERE lower(n.name) <> lower(one.t)
           AND NOT EXISTS (SELECT 1 FROM names o WHERE lower(o.name) = lower(n.name) AND o.id <> one.id)
        """), {"t": terms})).all()
    return [Name(t, n, 1.0) for t, n in sorted(rows)]


async def query_members(session: AsyncSession, query: str, names: list[Name]) -> list[Member]:
    """The query's words, each with the other names that stand for it."""
    flat = [query, *(x for n in names for x in (n.term, n.other))]
    rows = (await session.execute(sql_text(
        f"SELECT array(SELECT lexeme FROM unnest(to_tsvector('{_CFG}', t)) ORDER BY positions[1]), "
        f"       CAST(phraseto_tsquery('{_CFG}', t) AS text), "
        f"       to_tsvector('{_CFG}', :q) @@ phraseto_tsquery('{_CFG}', t) "
        "FROM unnest(CAST(:t AS text[])) WITH ORDINALITY AS x(t, ord) ORDER BY ord"),
        {"t": flat, "q": query})).all()
    words = list(dict.fromkeys(rows[0][0]))
    group = {w: i for i, w in enumerate(words)}
    quoted = {w: f"'{w.replace(chr(39), chr(39) * 2)}'" for w in words}
    out = [Member(i, quoted[w], (w,), 1.0) for w, i in group.items()]
    best: dict[tuple[int, str], Member] = {}
    for k, n in enumerate(names):
        (term, _, written), (other, match, already) = rows[1 + 2 * k], rows[2 + 2 * k]
        if not written or not term or not other or already:
            continue                            # the query does not write the name, or writes both
        for w in term:
            if w in other:
                continue                        # the other name already holds the word
            m = Member(group[w], match, tuple(other), n.weight)
            old = best.get((m.group, m.match))
            if old is None or old.weight < m.weight:
                best[(m.group, m.match)] = m
    return out + list(best.values())


def idf(n: int, df: int) -> float:
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


async def search(session: AsyncSession, query: str, *, names: list[Name] | None = None,
                 limit: int = 30) -> list[tuple[uuid.UUID, float]]:
    """Active chunks best matching the query's words: [(chunk id, score)], best first."""
    members = await query_members(session, query, names or [])
    if not members:
        return []
    groups = sorted({m.group for m in members})
    stats = {k: (int(n), float(a or 1)) for k, n, a in (await session.execute(sql_text(
        "SELECT kind, count(*), avg(token_count) FROM graphrag.chunks "
        "WHERE status = 'ACTIVE' AND NOT is_deleted GROUP BY kind"))).all()}
    if not stats:
        return []
    gs, ms = [m.group for m in members], [m.match for m in members]
    df: dict[tuple[int, str], int] = {
        (g, kind): int(n) for g, kind, n in (await session.execute(sql_text(
            "SELECT q.g, c.kind, count(*) FROM (SELECT g, string_agg('(' || m || ')', ' | ')::tsquery AS tq "
            "  FROM unnest(CAST(:g AS int[]), CAST(:m AS text[])) AS x(g, m) GROUP BY g) q "
            "JOIN graphrag.chunks c ON c.keywords @@ q.tq "
            "WHERE c.status = 'ACTIVE' AND NOT c.is_deleted GROUP BY 1, 2"), {"g": gs, "m": ms})).all()}
    total = sum(n for n, _ in stats.values())
    used = {g: sum(df.get((g, k), 0) for k in stats) for g in groups}
    rare = {g for g in groups if 0 < used[g] <= COMMON * total}
    pick = [m.match for m in members if m.group in rare] or [m.match for m in members if used[m.group]]
    if not pick:
        return []
    ks = [(g, k) for g in groups for k in stats]
    # A name's frequency is that of its rarest word, where the words do stand together.
    rows = await session.execute(sql_text("""
        WITH hits AS MATERIALIZED (
            SELECT c.id, c.kind, c.token_count, c.keywords
              FROM graphrag.chunks c
             WHERE c.keywords @@ (SELECT string_agg('(' || p || ')', ' | ')::tsquery
                                    FROM unnest(CAST(:pick AS text[])) AS p)
               AND c.status = 'ACTIVE' AND NOT c.is_deleted),
        mem AS MATERIALIZED (
            SELECT i, g, m::tsquery AS tq, w,
                   ARRAY(SELECT lx FROM unnest(CAST(:li AS int[]), CAST(:lx AS text[])) AS y(li, lx)
                          WHERE y.li = x.i) AS words
              FROM unnest(CAST(:i AS int[]), CAST(:g AS int[]), CAST(:m AS text[]), CAST(:w AS float8[]))
                   AS x(i, g, m, w)),
        counts AS (
            SELECT h.id, t.lexeme, coalesce(array_length(t.positions, 1), 1) AS n
              FROM hits h CROSS JOIN LATERAL unnest(h.keywords) AS t(lexeme, positions, weights)
             WHERE t.lexeme = ANY(CAST(:lx AS text[]))),
        one AS (
            SELECT h.id, h.kind, h.token_count, mem.g, mem.w * min(counts.n) AS f
              FROM hits h JOIN mem ON h.keywords @@ mem.tq
              JOIN counts ON counts.id = h.id AND counts.lexeme = ANY(mem.words)
             GROUP BY h.id, h.kind, h.token_count, mem.i, mem.g, mem.w),
        tf AS (SELECT id, kind, token_count, g, sum(f) AS f FROM one GROUP BY 1, 2, 3, 4)
        SELECT tf.id, sum(s.idf * tf.f * (CAST(:k1 AS float8) + 1)
                          / (tf.f + CAST(:k1 AS float8) * (1 - CAST(:b AS float8)
                             + CAST(:b AS float8) * tf.token_count / s.avg))) AS score
          FROM tf
          JOIN unnest(CAST(:sg AS int[]), CAST(:sk AS text[]), CAST(:si AS float8[]), CAST(:sa AS float8[]))
               AS s(g, kind, idf, avg) ON s.g = tf.g AND s.kind = tf.kind
         GROUP BY tf.id
         ORDER BY score DESC, tf.id
         LIMIT :limit
        """), {
        "pick": pick, "limit": limit, "k1": K1, "b": B,
        "i": list(range(len(members))), "g": gs, "m": ms, "w": [m.weight for m in members],
        "li": [i for i, m in enumerate(members) for _ in m.lexemes],
        "lx": [x for m in members for x in m.lexemes],
        "sg": [g for g, _ in ks], "sk": [k for _, k in ks],
        "si": [idf(stats[k][0], df.get((g, k), 0)) for g, k in ks],
        "sa": [max(stats[k][1], 1.0) for _, k in ks]})
    return [(cid, float(x)) for cid, x in rows.all()]
