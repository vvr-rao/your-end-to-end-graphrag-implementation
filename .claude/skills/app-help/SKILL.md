---
name: app-help
description: >
  Answer general questions about this GraphRAG app — what it does, its pipeline
  stages, the CLI subcommands, the REST/MCP surface, costs, and constraints.
  Use when the user asks how something works or what's supported, rather than
  asking to build or run a step.
---

# App help — what this project is and how to use it

Building and changing the graph goes through the INGESTION engine (`ingest ...`,
the **run-ingestion** and **manage-documents** skills); the stage commands described
below are what the engine runs. Answer from this overview and, when needed, by reading the code (the CLI parser
`backend/app/cli/main.py` and `README.md` are the best sources). Prefer showing
the real subcommand/flag over describing it.

## What it is
An end-to-end GraphRAG platform: ingest PDF/PPTX/DOCX/TXT, merge/curate an OWL
ontology, expand it via LLM analysis of the documents, persist everything in
Postgres + pgvector, and serve ontology-aware hybrid retrieval QA over REST, an
MCP server, and a React UI (deployable to Render). Postgres can be a hosted
instance (e.g. Supabase) or a local docker-compose database.

## Supported domains
Out of the box the app targets three domains, each with a domain ontology, plus a
generic path:
- **Pharma / clinical research** → OCRe (not bundled: no stated license; the user confirms
  they may use it, then a free BioPortal key or their own file)
- **Finance** → FIBO (real live download from EDM Council; also bundled)
- **Manufacturing supply chain** → OntoCAPE (NOT bundled — GPL + RWTH form-gated;
  user supplies the zip when prompted)
- **Anything else** → core ontologies only (no domain ontology; still works)
Domain ontologies are fetched by `source_ontologies/fetch_ontology.py`; a fixed
set of 8 **core** ontologies (VIAO, FOAF, ORG, geography, geography features,
time, SKOS, domain_concepts) is ALWAYS merged in as well.

## The pipeline (order)
1. **Choose LLM mode** — OpenAI-only (default) / Groq+OpenAI / Anthropic+OpenAI
   (embeddings on OpenAI) / **DeepInfra** (Qwen3.8-27B on a rented dedicated GPU
   for building; serverless DeepSeek-V4.1-Flash for relationships and Q&A;
   Qwen3-Embedding-4B embeddings; no OpenAI key; ~10x cheaper Q&A; its own
   database). DeepInfra GPUs are sized with `deepinfra_sizing.py` (preferred
   4x B200 → 4x H200, each as two 2-GPU instances, then 2x B200 → 2x H200 →
   2x H100; concurrency from the GPUs' memory and the local machine's), not
   `tpm_check.py`; `gpu_provision.py up` rents the GPU and, when DeepInfra
   refuses new deployments, hosts the same 27B on Modal (2x H200, vLLM) for the
   ingestion tasks only. DeepSeek always runs serverless. Both sizing tools also check
   that THIS machine's RAM fits the build's projected peak.
2. **Database** — Supabase (prod) or local docker Postgres; `db-init` migrates.
3. **Merge** ontologies (VIAO + 7 more core + a domain ontology) — deterministic, no LLM.
3b. **Short class descriptions** — prune-expand / expand-only / expand / build
   shorten long class descriptions themselves before Stage 2 (78% fewer description
   tokens, prune-expand $1.79 → $1.44 in testing). Saved per class and model; the
   input folder is not changed. `--no-summarize-descriptions` skips it. Edits a user
   makes to `merged.owl` are found automatically; `apply-ontology-edits` writes a new
   folder with them.
4. **prune-expand** — the paid, multi-hour ontology-building step (summarize →
   classify → propose → dedup → prune/extend). Caches summaries + tables on disk.
   Optionally (`--select-subset`) builds the ontology from a REPRESENTATIVE
   SUBSET rather than the whole corpus — see below.
   **`expand-only`** is the same step with the same flags but WITHOUT the prune:
   every source class is kept (unused ones too), new classes are still added and
   deduped. Bigger ontology → more class embeddings at `db-init`. `build
   --expand-only` chains merge + expand-only. Recommended for (1) a very small
   corpus, (2) a source ontology the user trusts and wants retained, (3) an
   ontology built from a `--select-subset` sample (the full corpus is ingested
   later, so pruning on the sample loses classes the rest needs).
   **Source-class equivalence (default ON in prune-expand / expand-only / build):**
   classes from DIFFERENT source ontologies with the same name or close embeddings
   are judged (`source_class_relation_judge`): equivalent → `owl:equivalentClass`,
   both kept, one PRIMARY (veerla-ramrao.ai > core ontology in
   `ontology.core_ontology_priority` order > domain); narrower → `rdfs:subClassOf`;
   siblings / related / unrelated → left alone, with the reason. Extraction types entities only under
   primaries; retrieval's class walks cross equivalence. Writes
   `source_class_relations.json`; `--source-class-relations-report` previews and
   stops; `--no-source-class-relations` skips. Needs migration `0015_class_primary`.
5. **db-init --input** — load the resulting ontology into the DB.
6. **register-documents** — chunk + embed the corpus.
7. **extract-entities** — mint entities + relationships per chunk (no new classes).
8. **enrich-time** — temporal enrichment (Year/Quarter/Month/Day).
9. **generate-artifacts** — Claims / Findings / Observations / Insights /
   Recommendations / Summaries (backed by VIAO).
10. **query / conversation** — 2 retrieval modes: `simple_qa` (tight factoid) and
    `deep_research` (structured 7-section answer). Full traceability answer →
    artifact → chunk → document.
**All of it in one run:** `uv run python -m backend.app.cli ingest start ...` runs
steps 3-9 with checks, approvals, a spending limit and resuming, and CHAT stays on
the old graph until the new one is complete. `ingest status | approve | resume | resolve |
pause | cancel | rollback` manage a run. Needs `CONVERSATIONS_DATABASE_URL` and
`conversation setup`. Details: README, "The whole pipeline in one run". The plan shows
an estimated cost (free: `--dry-run`). In DeepInfra mode the run rents the GPU itself,
only after the user approves that one rental (`ingest approve`, `--gpu-hours`); its
most possible cost is reserved from the limit, and it is released after the last step
that needs it, on any stop and at its deadline. DeepInfra GPUs need the watchdog
(`scripts/modal_watchdog.py deploy`) or `--unprotected`. Never approve a GPU for the user.
Before starting, the plan's Readiness lines check memory (the container's limit when
there is one) and disk space; a run that does not fit does not start. Only .pdf and
.txt are read; links leading outside the documents folder (or `ingestion.source_roots`)
are never followed; an unplugged drive pauses the run; at 90% memory a step stops
and the run pauses (`ingestion.memory_pressure`).
Only `cli ingest` enforces a spending limit for the whole run. The older commands
have only the cap of their own step (`--max-cost-usd`, where it exists), which is
checked after money is spent, and do not count GPU time.
11. **Deploy** — `render-init` / `render-deploy --wait` / `render-status`.
12. **Containers (optional)** — `docker compose up -d` runs ui (8080), chat (8000),
    ingestion (8100) and Postgres 17 on 127.0.0.1; `docker compose up -d chat ui`
    runs CHAT alone. `docker compose run --rm ingestion diagnose` checks the setup
    (read-only; key names only). Backup / restore: `docker compose --profile tools
    run --rm backup` / `... -e YEGI_RESTORE=<folder> restore`. A database from
    before Postgres 17 is copied once with `docker compose --profile upgrade run
    --rm pg-upgrade` (after `docker compose down`). README "Running in Docker".

## Handling a large corpus: representative-subset selection
`prune-expand --select-subset` builds the ontology from a chosen sample instead
of every document. It exists because Stage 2 (`class_proposal`) and Stage 3
(`match_dedup`) are **~95% of prune-expand's cost** and ~66% of its wall time,
and both scale with chunk count, hence with document count. Measured on a
30-doc run: $15.77 of $23.06 was Stage 2 alone. Since 2026-11-26 Stage 2 runs on
4,000-token chunks (`expansion.proposal_chunk_tokens`, separate from the 1,200-
token pieces stored for retrieval): about 60% fewer calls for the same documents,
at a measured 1.5-point checklist cost. 4,000 is the default in OpenAI and
Anthropic modes; a smaller value (1,200–2,000) gives a more granular class list
at a higher cost (measured on 17 docs: ~1/3 more classes, same entities, concepts
and answer score; `proposal_chunk_tokens` in the models file).

How the subset is chosen:
1. Every document is summarized, compressed to ~6000 tokens, type-labelled by a
   cheap LLM call, and embedded.
2. k-means over the embeddings; **k** comes from the inertia elbow with a
   silhouette tiebreak. The document nearest each centroid is kept.
3. **Every document type is guaranteed at least one document** — US vs EU
   filings, drug labels by country, papers by area are each their own type.
4. **Every outlier is kept**, measured by distance to the nearest already-
   selected document (not to a centroid — a true outlier forms its own cluster,
   where it IS the centroid and would score zero).

Points users regularly get wrong:
- **Ingestion is unaffected.** `register-documents` still loads every document.
  Only the ontology comes from the subset.
- **Summarization is not wasted.** It writes the shared `eval_summaries/` cache
  that the later full ingest reads.
- **It previews by default.** Without `--yes` it writes `selection.json`, prints
  the subset, and stops before the $20+ ontology build.
- **The preview is not free on a cold corpus.** Clustering needs an embedding of
  every document, so the preview summarizes the WHOLE corpus first. With a warm
  `eval_summaries/` cache that is cents (measured $0.01 on 10 docs); cold, it is
  full summarization — roughly $0.03 per 12k-token window, so ~$14 for a 5M-token
  corpus. That spend carries over to `register-documents`, but it is real money
  up front and on a big cold corpus it dwarfs the selection itself.
- **What it can lose**: a concept appearing in exactly one ordinary (non-outlier)
  document. Tune with `--selection-k-max` (more clusters) and `--outlier-sigma`
  (lower keeps more outliers).
- Re-running selection is free — per-document vectors and labels are cached in
  `~/.cache/.../corpus_profiles/`, keyed on the document text.

One thing subsetting does NOT speed up: `stage4-apply` (~20% of wall time) is
pure CPU and scales with ONTOLOGY size, not document count.

## Keyword (BM25) search -- ON by default

Two keyword routes sit beside the graph walk and the vector search. Both are
plain SQL (no model calls) and need migration `0016_chunk_keywords`; on a
database without it they are skipped silently (`db-migrate` adds it, filling the
keyword column for existing chunks: no re-ingest).

- **Corpus-wide search** (`qa.keyword_search`): for every probe (the question
  and its sub-questions), BM25 over every chunk's words. Hits join the
  candidates and each probe's keyword list is one more vote in the RRF fusion.
  Finds a fact stated in one line of a chunk about something else.
- **Summary -> full-text source bridge** (`qa.keyword_bridge`): each summary
  chunk in the final evidence brings the full-text passage it was written from
  (the passage of its document sharing its rarest words: names, numbers,
  codes), placed right after it. At most `keyword_bridge_max_added` (8) extra
  items.
- **Identity layer:** an entity's other names (brand / generic names, aliases)
  count as the same word, so a question saying "Ozempic" matches a passage
  saying "semaglutide".
- **Measured (2026-12-05, ~1M-token text corpus, 72 questions, two runs):** every
  gold document found 52/52 vs 42/40 with both off; answers ranked higher
  (answer MRR 0.81 vs 0.70); correct answers 60.0/59.2 vs 57.6/55.0.
- **Cost:** no money; about 0-3 s per question on a single question, more when
  many questions share a small database server (the scoring is CPU work).
- Turn either off in `config/config.yaml` under `qa:` if a corpus shows a loss.

## Retrieval precision: the `--rerank` flag

`query --rerank` re-sorts the fused chunk pool by distance to the **question**
embedding before truncating to `--top-k`.

Why it helps: step 9 vector-reranks per PROBE, then step 10 fuses those
rankings with RRF -- and RRF combines rank ORDER only, discarding the distances
(`_trim_by_distance` drops them explicitly). So a chunk that merely placed well
across several probes can outrank one that is genuinely closer to what was
asked. The flag restores that discarded signal as a final pass.

It reranks a pool WIDER than `top_k` (`qa.rerank_pool_multiplier`, default 3x)
and truncates afterwards, so it can pull a better chunk INTO the evidence set
rather than only reordering the ones RRF already chose.

- **Costs no extra LLM call** -- the question is already embedded for step 9.
  One additional SQL query.
- **Off by default** (`qa.rerank_after_fusion: false`). It changes which
  evidence a query returns, so it is opt-in until measured on your corpus.
- **Caveat worth knowing:** on a reranked run `retrieval_evidence.score` stays
  the RRF score, so it is NOT monotonic with rank -- sorting evidence rows by
  score does not reproduce the delivered order. The run records
  `retrieval_runs.retrieval_plan.rerank` to say so.

Reach for it when answers cite loosely-related passages, or when the corpus is
large and topically mixed so the candidate pool is broad.

## Graph relationships in the answer

Every query now carries a THIRD kind of evidence beside chunks and artifacts:
`entity -> entity` triples, rendered as a sentence plus the verbatim quote
extraction verified. They appear in citations as `[viao:Relationship_NNNN]`.

Why they are appended rather than fused: RRF ranks ONE flat id space (chunk
UUIDs), so a triple has no representation in it. Entities are projected down to
chunks at step 8 and the relationship was dropped there -- which is why a graph
holding 14 `defeated` edges once answered "which teams defeated which other
teams" with "no information". Triples now bypass fusion entirely.

- **Both modes get them.** `simple_qa` and `deep_research` alike; the count is
  `qa.max_relationship_evidence` (default 25) and does not vary by mode.
- `qa.relationship_scope` (default `either`) decides how strictly a triple must
  sit inside the BFS neighbourhood. `both` requires both endpoints to have been
  reached -- safe but lossy: on one question it admitted 44 of 132 edges and
  excluded every relevant one. `either` is safe only because triples are RANKED
  against the question before the cap applies.
- **They are ranked lexically**, predicate weighted 3x the endpoint names, so a
  question saying "signed with" promotes a `signedWith` edge. A question with
  no vocabulary overlap falls back to support-count order.
- **A triple's quote is trimmed** to the span that asserts the claim. Without
  that, a correct edge (`Windfield Holdings subsidiaryOf Albemarle`) whose quote
  also carried Windfield's Perth address made the answer report Perth as
  ALBEMARLE's headquarters. A prompt rule alone did NOT fix this.

If a relationship question returns "no information", check the verbose line
`graph relationships added: N of M edge(s) among the K entities BFS reached`.
`M` small means BFS never reached the right part of the graph (a seeding
problem); `N of M` with M large means ranking put the wrong triples first.

## Multi-hop questions need `--mode deep_research`

A question like "which clubs did X play against", where X's club must be
resolved first, needs the round-2 bridge: a planner runs a cheap round 1 to
discover entities, then rewrites round 2 with them substituted.

**That planner is `deep_research`-only.** `simple_qa` ignores `multi_round`
entirely -- passing it changes nothing. In `simple_qa` a 2-hop question only
works when a single chunk happens to resolve the second hop.

Cost measured on the same questions: **deep_research is 25-30x simple_qa**
($0.0012-0.0021 vs $0.035-0.061 per question) and 1.2-2x the wall time, because
it synthesised with gpt-4.1 at the time (now `answer_deep_research`: gpt-6.1-terra / Sonnet 5.5) at 4x the token ceiling over 50% more evidence, and
pays an extra retrieval round when the bridge fires. Both are cheap in absolute
terms; the ratio only matters at volume.

## Probe filtering

Query decomposition makes several probes; each votes into RRF. A probe that
matched nothing still votes -- and it votes for whatever is topically nearest,
manufacturing the consensus RRF trusts. `qa.probe_rel_band` (default 0.10)
drops a probe only if its best hit is worse than the BEST PROBE IN THIS QUERY
plus that band.

It replaced an absolute `probe_dist_floor`, which could not tell "matched
nothing" from "question phrased abstractly": five probes for one question
spanned 1.0222-1.0973 and the fixed 1.05 discarded four of them.
`qa.probe_dist_ceiling` (1.25) remains as a backstop for when every probe is
hopeless.

## Class matching

`qa.class_descend_depth` / `class_lexical_per_term` control how a question's
category words reach the classes entities actually carry. Matching is now
vector + lexical + **head-noun** (`player` -> `BaseballPlayer`, `NFLPlayer`) +
taxonomy descent.

The head-noun rule does most of the work, and deliberately ignores the
hierarchy -- generated ontologies get it locally wrong. Measured: one ontology
put `Player` under `Organization` while `BaseballPlayer` sat under `Person`, so
no downward walk could connect them.

## Tuning retrieval: which knobs actually move results

All of these live under `qa:` in `config.yaml`, each documented there with the
measurement behind its default. Point people at the few that matter and say
plainly which do not.

**Worth changing.**
- `max_fulltext_chunks_per_document` (50) -- the hard ceiling on how much of ONE
  long document can reach an answer. A 476-chunk annual report contributes 50
  chunks however relevant the rest. Raise it for corpora of long filings; it costs
  vector-rerank time, not LLM spend.
- `document_arm` (`conditional`) -- runs the document arm only where the graph
  cannot answer. Measured: running it on every query cost precision (41% vs 46%)
  and bought no gold documents. `always` restores the old behaviour.
- `relationship_similarity` (0.55) -- the cosine floor for an edge to count as
  matching a question's relation. Lower fires the relation-matched hop more often
  on weaker matches; at 0.55 it fires on roughly 10% of questions and the rest
  fall back to the broad walk.
- `k_chunks` / `document_arm_fraction` -- the ordinary breadth dials.

**Documented but measured NEUTRAL -- do not suggest these as fixes.**
- `graph_score_weighting` (false) and `rrf_weight_graph_walk` (1.0). Both weight
  the graph's contribution to RANKING more heavily. On a 182-question gold set,
  raising the RRF weight degraded every metric monotonically (MRR 0.799 -> 0.774
  -> 0.744) and score weighting made no difference outside run-to-run noise. The
  finding is that the graph's value is RECALL, not ranking: its chunk ordering is
  entity-mention count, a weak signal, and the vector probes rank better.

**A measurement caution to pass on.** Gold-set MRR on a 40-document corpus varies
by ~0.015 between identical runs, because `question_parse` and `query_decompose`
are LLM calls. Any retrieval change claiming less than ~0.02 MRR needs repeats
before it is believable -- a single run showed one of the above as +2.0% and it
vanished on repeat.

## Reaching content deep inside a long document

Worth knowing when someone asks why a fact in the back half of a filing is not
found.

**Entity edges only ever point at SUMMARY chunks** -- `extract-entities` defaults
to `kind='summary'` -- so the graph cannot reach a full-text chunk directly.
Every route to verbatim text is document-mediated, and there are exactly two:

    graph -> summary chunks -> their documents -> full-text chunks   (full-text bridge)
    query embedding -> nearest documents -> full-text chunks         (document arm)

Both cap each document's contribution at `qa.max_fulltext_chunks_per_document`
(50). Until 2026-09-26 both also chose WHICH chunks by `chunk_index`, i.e. the
front of the file -- so a 476-chunk annual report could only ever offer its first
50, and 426 chunks (89%) were unreachable by any path. Measured on that corpus,
asking for BHP's FY2025 carbon price assumptions (chunk 299) and its shareholder
register (chunk 449) returned "the retrieved evidence contains no ..." while the
text sat in the database. Both now rank by embedding distance to the question, and
both answer.

Two consequences to pass on:
- **A document longer than ~50 chunks still only contributes 50.** Relevance now
  picks which, but a question needing broad coverage of one long document may want
  `qa.max_fulltext_chunks_per_document` raised.
- **`--from-fulltext` at extraction is the other lever.** It gives the graph direct
  entity edges into verbatim text, bypassing both bridges. It is **OFF by default**
  (`extraction.from_fulltext: false`) because it is the most expensive switch in
  the pipeline — measured on the 42-doc `mixed-regression` corpus, 282 summary
  chunks cost **$8.75** while its 1,222 full-text chunks project to **~$38**
  (~4.3x; ~18x on corpora of long reports). Two traps: `--max-cost-usd` defaults
  to 5.0 so it trips almost at once, and extraction writes only at the end, so a
  cap trip loses the whole run. Recommend it for **entity recall inside long
  documents**, never for citation quality — the full-text bridge already gives
  verbatim citations without it.

### Resumable extraction (`--batch-size`)

`extract-entities` defaults to a single all-or-nothing pass: every LLM call
first, one write at the end. `--batch-size N` (or `extraction.batch_size`)
commits each batch instead, so a kill or a cost-cap trip keeps what was already
paid for, and re-running resumes automatically — chunk selection skips chunks
that already have entity edges, so no checkpoint file is needed. Cost of
batching: variant-spelling collapse and the class plurality vote see one batch,
not the whole run. Default 0 = single-shot.

### Full-text defaults, by stage (changed 2026-09-27)

| stage | default | knob |
|---|---|---|
| `register-documents` | **full-text ON** (both kinds stored) | `chunking.full_text_chunks`, `--no-full-text-chunks` |
| `extract-entities` | **summary** (opt in) | `extraction.from_fulltext`, `--from-fulltext` |
| `enrich-time` | **follows the corpus** | auto; `--from-fulltext` / `--no-from-fulltext` |
| `generate-artifacts` | **follows EXTRACTION** (the kind carrying entity edges) | auto; `--from-fulltext` / `--no-from-fulltext` |
| `prune-expand --select-subset` | **OFF** (uses every document) | `--select-subset` |

"Follows the corpus" (enrich-time) = checks whether `kind='fulltext'` chunks exist
and uses them if so, else summary — correct there because it only needs text.
"Follows extraction" (generate-artifacts) = uses whichever kind carries
`viao:assertsAbout` edges, because artifacts are entity-grounded; a kind with no
entity edges yields artifacts no entity can reach (measured 2026-09-27: 0.9% vs
25.3% entity-linked). Older transcripts saying `--from-fulltext` is
"REQUIRED if fulltext=yes" are out of date.

## What gets dropped, and how to read it

Two numbers decide whether the ontology fits a corpus. `extract-entities` prints
both as absolute counts; always give the user the **percentage alongside the
absolute**, because the percentage says how well the ontology fits and the
absolute says how much was lost.

**Entities with no fitting class are DROPPED, not mis-typed.** `entities.class_id`
is `NOT NULL`, so an untyped entity cannot be stored. The model returns
`NONE_OF_THESE` with the type it wanted; if that class exists but simply missed
the chunk's top-50 menu it is RECOVERED (searching the nearest 400), otherwise
the mention is discarded and counted as `abstained` with a sample of names.
```
abstained % = abstained / (minted + abstained) * 100
```
Reference: a 66-doc corpus with a corpus-FITTED 2,160-class ontology still
abstained on **12.5% (459 of 3,680)**, while recovering 295 off-menu ones. So
double digits is normal, and a fitted ontology does not drive it to zero. Above
~15% is a real coverage problem. Read it with care, because three different
causes look identical in the total:
- high `recovered ... proposed_type` alongside it -> the MENU is too narrow, not
  the ontology (`--candidate-classes`, `extraction.pinned_class_labels`)
- examples the ontology plainly covers (an organisation while `Organization` is
  pinned) -> neither; unexplained, do not recommend prune-expand
- genuinely novel kinds -> an ontology gap, prune-expand would help

**Relationships with no fitting predicate are KEPT, not dropped.** They become
`graphrag:relatedTo` carrying the passage's own verb phrase, which is what gets
embedded — so they stay traversable and vector-searchable.
```
relatedTo % = relatedTo / edges written * 100
```
Reference: the same run routed **15.2% (178 of 1,173)** to relatedTo, topped by
`has capacity` x24, `ranked above` x12, `ranked below` x11. The run histograms
these phrases; they are a concrete shopping list of predicates the ontology
lacks. Present this as a vocabulary gap, never as a failure.

## Entity-to-entity relationships

`extract-entities` mints typed `entity -> entity` edges. It runs as **TWO LLM
calls per chunk**: pass 1 extracts entities (unchanged), pass 2 asks for
relationships between the entities pass 1 just found.

Why two calls rather than one: the candidate-predicate menu can only be
narrowed to the entities' ACTUAL classes once those entities exist. Deriving it
from the chunk's top-50 candidate CLASSES instead offered a median of 12
predicates against 4-5 entities, most inapplicable -- measured 669 of 1,140
proposals rejected on domain/range alone.

**Measured on 442 chunks (2026-08-29), same corpus, same models:**

| | one call | **two passes** |
|---|---:|---:|
| edges written | 84 | **305** |
| invented predicate IRIs | 45 | **0** |
| acceptance rate | 7.4% | **42%** |
| cost | $0.32 | **$0.31** |

It is not more expensive: the entity prompt shrank (no predicate list) and the
second call is skipped whenever a chunk has fewer than two entities or no
predicate fits their classes.

**Every edge carries a verified evidence quote.** The model must quote the span
asserting the relationship, and the span is checked to really occur in the
chunk before the edge is written. This replaces protection lost by narrowing
the menu (offer and check now share a basis, so the type check is weaker).

**Quality is good, not perfect -- say so when asked.** Spot-checked sample:
- Sound: `COVID-19 lockdown measures -prevents-> COVID-19`
- Wrong: `MECP2 Duplication Syndrome -associatedWith-> S.pneumoniae`, whose
  quote is real and in the chunk but never mentions MECP2. The check verifies
  the quote EXISTS, not that it supports the claim.
- Over-broad: generic `foaf:`/`org:` predicates fit almost anything and get
  over-selected, e.g. `Ozempic -foaf:...-> acute pancreatitis`.

Other things worth knowing:
- `--no-relationships` reproduces the older entity-only behaviour.
- An existing graph gets none until `extract-entities` is re-run.
- Needs the `relationship_extract` task in `models.yaml`. On an older config
  the step says so once and continues with entities only.
- If a run reports 0 relationships, the usual cause is that the ontology
  declares no object property whose domain AND range both match this corpus's
  classes -- not that the documents assert nothing.

## Structured data (data files as SQL tables) — OPTIONAL
Data files (CSV/TSV/JSON/JSONL/Parquet) can sit beside the documents. This is
entirely optional: without `--structured-data` every command behaves as before.
Once a folder is used, the later steps take matching flags (all listed below):
1. `prune-expand --structured-data <DIR>` — an LLM writes each table's metadata
   (descriptions, metrics, filters, queries, cross-table lookups) and adds the
   concepts as ontology classes. Each query is stored as a JSON query spec with
   its parameters listed separately; a deterministic compiler builds the SQL
   (the LLM never writes SQL). Cached by file content.
   Flags: `--structured-data <DIR> [--structured-limit N]
   [--table-profile-concurrency N] [--refresh-table-metadata]` (also on `build`).
2. `extract-entities --structured-data <DIR>` (or `--structured-only`) — loads
   the tables into the `graphrag` schema and links each table's metadata node to
   classes and to EXISTING entities found in key and place columns (it never
   creates an entity; unknown places and unmatched class proposals are
   reported). Reads the cache: no new LLM calls when prune-expand already
   profiled the files. Every stored query is compiled and tested on the data.
   Then `table-metadata-refine` runs on the loaded tables: measures the
   structure, defines measures, tests every stored query on the data, and
   VERIFIES independently (task `table_verify`): column metadata vs the measured
   data, then each query's SQL vs its label/description (ok / re-describe / fix
   and re-test / drop; a measure only ok / re-describe / drop). Items without a
   verdict stay pending for the next run. `--no-verify` skips it, `--reverify`
   repeats it, `--relink` re-tests everything with no LLM (and migrates older
   catalogs). Only queries whose exact SQL passed (status passed, not failed or
   not_exercised) are offered to retrieval.
   Wide tables are profiled in column batches and refined by candidate id,
   checkpointed and resumable, with call/token budgets (`continuation:` in
   models.yaml); unfinished work is labelled, never dropped silently. Measures
   carry an ordered version rule (precedence vs tie-break; unresolved ties keep
   a measure unavailable), a population (applied to SQL, parameter values and
   tests) and subject / uniqueness / dimension columns measured on the data.
   Each table gets a coverage ledger (`coverage_ledger`: dedicated_measure,
   generic_query, partial, unexercised, verifier_drop, unsupported,
   unfinished, gap) and an entity-match report (`entity_matches`: raw value,
   matched label/id, target type, method, decision).
   Flags: `--structured-data <DIR> [--structured-only] [--structured-limit N]
   [--structured-table NAME ...] [--table-profile-concurrency N]
   [--refresh-table-metadata]`. Re-runnable: an unchanged file is not
   reloaded; a changed file is reloaded and its old metadata node marked STALE.
   Optional afterwards: `table-ontology-update --input <PE_DIR>` adds the class
   proposals the final catalogs could not match to a NEW ontology version and
   imports it (verify catalog = DB = OWL).
3. `query --use-structured-data` (simple_qa / deep_research; also the
   `use_structured_data` field of `POST /qa` and conversation turns) — tables
   reached through the graph walk are offered to one selection call that picks
   STORED queries and fills their parameters, or reports no_match; inline SQL
   or query specs are refused. The stored, tested SQL runs with its parameters
   validated and bound by the driver; zero rows is an answer, and a retry may
   not broaden the question. Every statement runs read-only, with a timeout, and at most
   `qa.structured_max_rows` (50) rows reach the prompt — aggregates still run
   over the whole table; the cap only bounds what the model reads, and a capped
   result says "N of M rows". Results are cited as `viao:SqlResult_…`. Off by
   default (`qa.use_structured_data: false`); without it answers are unchanged.
   The same flag exists on `conversation turn`, `evaluate-queries` and
   `eval-questions` (a test set with `"use_structured_data": true` turns it on
   by itself). The deployed app reads `config/config.example.yaml`, so it uses
   tables only if `qa.use_structured_data: true` is set there or the request
   sets `use_structured_data`.
   Models: selection is `table_query_select` (gpt-6.1-terra; Claude Sonnet 5.5
   at medium effort in Anthropic mode, Haiku 5.5 as the budget option);
   profiling/refining gpt-6.2-sol (Sonnet 5.5 high); verify, lookups and
   concept map gpt-6.1-terra (Haiku 5.5). DeepInfra mode: selection on
   serverless DeepSeek-V4.1-Flash; profile/refine/verify/lookups/concept map on
   the dedicated Qwen3.8-27B GPU (DeepInfra, or Modal when DeepInfra refuses
   deployments) -- ingestion only, no GPU at question time.
4. Review: `table-metadata-export -o <MD_DIR>`, edit, then
   `table-metadata-import <MD_DIR> [--dry-run]` (edit the ```json query specs;
   compiles them, validates with EXPLAIN, shows a diff, rebuilds the table's
   graph edges, keeps the edit in the cache).
5. `table-query <TABLE> --query-id <ID> --param name=value [--sql-only]` (or
   `--spec FILE.json`) builds and runs one table query with no LLM.

## CLI (single entrypoint)
`uv run python -m backend.app.cli <subcommand>`. Discover everything with
`uv run python -m backend.app.cli --help`. Groups: ontology (`merge`, `prune`,
`expand`, `prune-expand`, `expand-only`, `build`), DB (`db-migrate`, `db-status`, `db-size`, `graph-stats`,
`enrich-geo`, `embed-relationships`, `relink-artifact-entities`, `classify-concepts`,
`db-init`, `clear-corpus`), evaluation (`eval-corpus`, `eval-typing` and `eval-ontology` (LLM-as-judge yes/no on entity typing and class definitions), `eval-questions`, `eval-dataset`; Recall@K/Precision@K/MRR on `eval_questions/testsets/`; optional LangSmith upload (needs `LANGSMITH_API_KEY` + `langsmith.user`, only to save runs there) and optional Hugging Face test-set storage (`HF_TOKEN`, only to download/store datasets); test set template `eval_questions/testset.example.json`; see README "Evaluations" and `backend/app/evals/README.md`), corpus (`register-documents`, `list-documents`,
`update-document`, `delete-document`), enrichment (`extract-entities`,
`enrich-time`, `generate-artifacts`), structured data (`table-metadata-export`,
`table-metadata-import`, `table-metadata-refine`, `table-ontology-update`,
`table-query`), retrieval (`query`, `evaluate-queries`,
`conversation start|turn|show`), deploy (`render-*`).

## Serving surfaces
- **REST** — FastAPI at `/`; `POST /qa`, `/conversations`, `/retrieval_runs/{id}`,
  browse routes. Bearer-token auth (`.env`).
- **MCP** — the same routes auto-exposed as MCP tools at `/mcp` (Streamable HTTP)
  via fastapi-mcp. Tool names come from each route's `operation_id`.
- **UI** — React + Vite, deployed alongside on Render.

## Costs & constraints (be upfront)
- The app uses a cheapest-viable-model-per-task configuration to keep costs down.
  prune-expand and the corpus steps on a real corpus can run **hours** and cost
  tens of dollars — smoke-test with `--limit` first, check the result, then scale.
- Keep an eye on database size with `db-size` / `db-status`; free-tier Postgres
  plans often cap around 500 MB, so watch headroom as the corpus grows.
- Long steps run **detached** (`scripts/run_detached.py`) so they survive a
  killed session; monitor with `scripts/job_status.py`. The harness is pure
  Python, so it works on **Linux, macOS and Windows** (it detaches with each
  OS's own process-session mechanism; no WSL needed).
- Some steps have known caveats worth mentioning: garbled/unreadable PDFs are
  flagged by a preflight check before paid work; structured-table extraction is
  opt-in (`--tables`).
- **Tables have TWO separate opt-ins.** `--tables` extracts them (JSON-LD
  payloads, retrievable in Phase 2). `--table-mining` additionally mints
  ONTOLOGY CLASSES from their row/column labels, and is only appropriate for
  FINANCIAL corpora -- the six anchor buckets in `domain_concepts.owl`
  (`FinancialTable`, `Measure`, `Metric`, `Dimension`, `TimePeriod`,
  `FinancialObservation`) are financial by definition. The classifier judges
  each table individually and skips non-financial ones, so a mixed corpus is
  safe. Retrieval never needs `--table-mining`.
- **If the user asks why a run is slow:** for a run of `cli ingest` or the web
  app, concurrency is automatic: the plan (and `ingest status`, which shows each
  step's wall time) lists every value and what limited it, and the run page
  shows the number allowed now, measured request times and any 429s. Only the
  account's limits (aimed at 70%) and this machine decide it; there is no
  setting to raise. For commands run by hand,
  run `uv run python scripts/tpm_check.py`
  first, then recommend raising concurrency. It reads each provider's rate-limit
  headers (OpenAI, Anthropic, Groq) and suggests a value per stage, bound by the
  tightest model among the tasks that stage runs, naming that task. It writes
  the agreed values with `--apply` / `--set stage=N` (only after the user
  agrees). LLM stages -- including `extract-entities` and `generate-artifacts`
  -- follow the rate limits; the database bounds only the connection pool and
  `evaluate-queries`. Measured on a tier-4 account at concurrency 32:
  ~0.5% sustained TPM and ZERO burst pressure, so on tier 3+ the provider limit
  is almost never the constraint -- the config is.
  - **Always say that concurrency buys SPEED, not savings.** Users assume a
    tuning knob lowers the bill; this one does not (~2% more, from a lower
    prompt-cache hit rate). Wall time scales close to linearly: a 1.6M-token
    corpus took ~4h to summarize at 4 and ~25 min at 32.
  - Settings live under `concurrency:` in `config/config.yaml`
    (`summarization`, `chunk_classification`, `class_proposal`, `dedup`,
    `table_mining`, `table_profile`, `entity_extraction`, `artifact_generation`,
    `evaluation`).
    Use the tool's per-stage numbers rather than a rule of thumb.
  - The tool sizes each stage on its tasks' TYPICAL reply (measured), not the
    `max_tokens` ceiling (Claude 5.5 tasks carry 64,000 because thinking counts
    against it). `class_proposal` / `dedup` / `table_profile` replies run to
    ~10k+ tokens, so the tool caps those stages at 16: many large calls at once
    throttle even with TPM to spare. `evaluation` is sized on the table
    selector's ~100k-token prompt when structured data is in use.
  - Flags: most commands take `--concurrency N`; `prune-expand` and `build` take
    three (`--summarization-concurrency`, `--table-mining-concurrency`,
    `--expansion-concurrency`) since they drive three stages on different models.
  - **Batch size caps concurrency.** `chunking.streaming_batch_size` (default 8)
    is how many DOCUMENTS are summarized at once, and batches are a barrier, so
    `effective concurrency = min(concurrency, ~2.5 x batch_size)`. At batch 8
    that is ~20 -- a concurrency above that is idle. Pass the corpus to
    `tpm_check.py <docs-dir>` and it will size both.
  - **Slow table extraction (`--tables`)** is memory-bound, not rate-bound:
    `concurrency.table_extraction` = PDFs in parallel, `concurrency.table_page_vision`
    = whole-page vision calls in flight inside one PDF (serverless Qwen3-VL-235B:
    ~60-250 s per page, 3-12 min on a slow day). In DeepInfra mode the
    recommended route is a HOSTED Qwen3-VL deployment (~6-7x faster, same
    output), Qwen3-VL-235B on 2x B200 ($7.38/h), falling back to 4x H200 then 4x H100 (never 2x H200, where it fails), run
    before the 27B deployment; never the weaker 30B. `tpm_check.py` (and `deepinfra_sizing.py`) size both
    from free RAM — workers x (200 + 5 x pages) MB within free minus 600 MB.
  - See the README's "Tuning throughput" section.

## How to help
- "What does X do / cost / support?" → answer here or from `--help`/README.
- "Set it up / choose a preset / fix a key" → hand off to **setup**.
- "Build it / run step X / where is my run" → hand off to **run-ingestion** (every build goes through the
  INGESTION engine's `ingest` commands, never a stage command run by hand).
- "Add / update / delete a document" (after the build) → hand off to **manage-documents**.
- Keep credentials out of chat; never read `.env`.
