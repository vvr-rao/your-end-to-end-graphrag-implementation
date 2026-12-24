---
name: manage-documents
description: >
  Add, list, update, or delete documents in an already-built knowledge graph
  (after the initial ingest). Handles soft vs hard delete, the STALE-artifact
  fallout of updates/deletes, and re-running extraction for new or changed docs.
  Use when the corpus changes — new documents to add, or ones to remove/replace.
---

# Manage documents (add / list / update / delete)

Once the graph is built (see **ingest-corpus**), the corpus can change. This skill
drives the document lifecycle. Every command is `uv run python -m backend.app.cli
<cmd>` (cross-platform). Requires the DB set up + the ontology loaded (`db-init`).

**Destructive actions need explicit confirmation** — deletes and updates have
knock-on effects on chunks and intelligence artifacts. Confirm before running them.

## Find a document's IRI first
Update/delete key off the document IRI. List to find it:
```bash
uv run python -m backend.app.cli list-documents                  # all
uv run python -m backend.app.cli list-documents --status ACTIVE  # or STALE / DELETED
```

## Add documents to an existing graph
`register-documents` **skips every document that is already complete (matched by
sha256)**, so pointing it at a folder with new files adds only the new ones. Two more
cases it handles: a document left without its chunks by a killed run is completed, and
a document that was soft-deleted is **restored** with its chunks, at no cost, unless a
newer version of it is active (then it stays deleted and is reported). If it ends with exit
code 3, the documents are stored but the synonym refresh failed: run `mine-aliases`. Smoke-test a big batch with `--limit` first, then launch detached (single-line
command; choose a fresh `RUN_ID`, e.g. `add_docs_<date+time>`):
```
uv run python scripts/run_detached.py <RUN_ID> uv run python -m backend.app.cli register-documents --input "<folder-with-new-docs>" [--tables] [--no-full-text-chunks]
uv run python scripts/job_status.py <RUN_ID> 40
```
**Match the corpus's full-text setting.** Full-text chunks are now **ON by
default** (`chunking.full_text_chunks: true`). If the existing corpus was ingested
summary-only (check the tracker: `register-documents … fulltext=no`), pass
`--no-full-text-chunks` here so the new docs match the rest rather than silently
becoming the only full-text documents in the graph.

**Then fold them into the graph.** New docs create chunks but NOT yet entities or
artifacts. Re-run the extraction steps — each is idempotent and processes only the
new, unprocessed chunks: `extract-entities`, `enrich-time`, `enrich-geo` +
`embed-relationships`, `generate-artifacts` (see **ingest-corpus** Steps 3–5,
including Step 4b). **`embed-relationships` matters most here**: new documents
bring new edges, and an unembedded edge is invisible to the relation-matched
walk -- silently, with no error. `extract-entities` embeds the edges it writes,
but `enrich-geo`'s are new, so run it after.

**DeepInfra mode: adding or updating documents rents a GPU.** Registering,
extracting and generating artifacts call the dedicated Qwen3.8-27B deployment,
which is normally deleted after a build. Size and create one as in the
**choose-llm-mode** skill, "DeepInfra mode" (preferred 4x B200 → 4x H200 →
2x B200 → 2x H200 → 2x H100, concurrency sized from the GPUs and this machine's
memory; spin-up is billed, so batch several documents into one window), set
`DEEPINFRA_FLASH_MODEL`, run the steps, then delete it. Deleting documents
needs no GPU.

**Size it first if the batch is large.** Before the paid steps on more than a
handful of documents, run `uv run python scripts/tpm_check.py` (OpenAI /
Anthropic / Groq modes) and show the
per-stage table (see **build-app** step 2b). If the tracker has a `sizing` step
and the LLM mode has not changed since, the config is already right -- just
confirm. Otherwise propose values and write the agreed ones with `--apply` /
`--set stage=N`. `extract-entities` and `generate-artifacts` follow the RATE
LIMITS, not the DB pool. Adding PDFs with `--tables`? The same run sizes
`table_extraction` + `table_page_vision` from this machine's free memory — read
those out too (a long filing is mostly page-vision time). Tables are cached per
PDF AND vision model: after a table-vision model switch, re-registered PDFs are
extracted again once (in DeepInfra mode ~$0.04–0.13 per audited filing). A PDF whose vision failed on some pages is loaded PARTIAL with a warning naming them; re-registering retries only those pages (see ingest-corpus). For a large add, pass `--batch-size` to both so each
batch commits and a killed run resumes.

**Chunk kind: `enrich-time` follows the corpus, `generate-artifacts` follows
EXTRACTION** (the chunk kind that carries `extract-entities`' edges) -- no flag
needed (the old "run all three with `--from-fulltext`" rule is obsolete).
`extract-entities` stays **opt-in** and
defaults to summary chunks, because full-text extraction costs ~4.3x (~$38 vs
$8.75 on the 42-doc reference corpus) and `--max-cost-usd` defaults to 5.0. Match
whatever the initial ingest used, so the graph is not half summary-derived and
half full-text-derived.

**Report the two coverage percentages for the NEW documents** exactly as
**ingest-corpus** Step 3 specifies — abstained entities as a % of mentions, and
`relatedTo` edges as a % of edges written, each with the absolute numbers. These
matter more on an incremental add than on the first ingest: the ontology was
fitted to the ORIGINAL corpus, so new documents on a new topic are where
coverage degrades first. A jump against the initial ingest's figures is the
earliest signal that the added documents need an ontology the current one does
not cover — compare them and say whether they moved.

**Report the graph counts** after the add, and after every follow-up step
(`extract-entities`, `enrich-time`, `generate-artifacts`):
```
uv run python -m backend.app.cli graph-stats
```
Then the corpus evaluation, so coverage is compared before and after (free;
`extract-entities` and `enrich-geo` also print it themselves):
```
uv run python -m backend.app.cli eval-corpus
uv run python -m backend.app.cli eval-typing      # LLM judge, ~1 cheap call per 20 entities
```
Both upload to LangSmith by themselves when `LANGSMITH_API_KEY` and
`langsmith.user` are set -- optional, only if the user wants them saved there
(see ingest-corpus); otherwise they print locally only. Report the typing Yes / judged and Yes / all with the rest.
Report all six with their change since the last report: entities created,
entity-to-entity edges created, concept classes, concept entities created,
ontology classes, ontology instances. Do the same after an update or a delete --
a hard delete should show negative deltas.

Record it:
```
uv run python scripts/build_state.py record add-documents docs=<n> fulltext=<yes|no>
```

**Synonyms refresh automatically.** `register-documents` ends by re-running
`mine-aliases`, so brand/generic pairs and acronym expansions in the new documents
become searchable straight away. Only pass `--no-mine-aliases` on a `--limit`
smoke test — on the real add, skipping it leaves the new documents
vocabulary-blind (a question asking "tirzepatide" won't reach a chunk that only
says "MOUNJARO") with no signal at query time.

## Update (replace) a document
Replaces a document's content. **No-op if the new file's sha256 matches the old.**
```bash
uv run python -m backend.app.cli update-document --iri "<doc-iri>" --path "<new-file>"
```
Only that one file is read. The new version is stored and the old one retired in one
step, so a failure leaves the old version in use. The old document → `DELETED`, and
artifacts whose **ALL** sources were in it → **STALE** (mixed-source artifacts stay
`ACTIVE`). Going back to an earlier version works too: give its file, and the stored
version is restored without paying again. A document that was already replaced, or a
file without text, is refused. Follow up with `extract-entities` (covers the new
chunks) and **`regenerate-stale-artifacts`** (regenerates artifacts for the new
version + retires the stale rows) — see below. Exit code 3 means the change is stored
but the synonym refresh failed: run `mine-aliases`.
Corpus synonyms refresh automatically (this routes through the same ingest path).

## Repair: artifacts linked to the wrong entities
`relink-artifact-entities` re-links intelligence artifacts to entities by ALIAS as
well as canonical name. It exists because the original linker required the full
canonical name, so an artifact about "FTX" missed the entity stored as
"FTX Trading Ltd." -- measured, only 3 of 59 FTX artifacts were linked, and the
repair added 1,150 edges on one corpus. No LLM calls, additive, safe to re-run.
```
uv run python -m backend.app.cli relink-artifact-entities [--dry-run]
```
Run it after a bulk add if artifact-grounded answers seem to be missing entities
they should mention. `--dry-run` reports how many edges WOULD be added.

## Delete a document
```bash
# Soft delete (DEFAULT) — status -> DELETED; rows kept so existing citations resolve
uv run python -m backend.app.cli delete-document --iri "<doc-iri>"

# Hard delete — removes the document row and CASCADES to its chunks (IRREVERSIBLE)
uv run python -m backend.app.cli delete-document --iri "<doc-iri>" --hard
```
- **Soft (default)** is the safe choice: the document is flagged `DELETED` but its
  rows remain. Artifacts whose ALL sources were in it → **STALE**; mixed-source
  artifacts stay `ACTIVE`. Retrieval excludes DELETED/STALE rows immediately.
- **`--hard`** is irreversible — the row and its chunks are removed via cascade.
  It also runs the same STALE sweep (fully-dependent artifacts → STALE) so nothing
  is left pointing at deleted evidence, and removes the entities and entity
  relationships only that document supported. An entity stays when it is named in
  another document in use, used by another document's artifacts, linked from a data
  table, an ontology instance, or the end of a relationship other evidence keeps.
  Soft delete keeps every entity and relationship. **Get explicit user confirmation first.**

Record the action, e.g. `uv run python scripts/build_state.py record delete-document iri=<iri> mode=<soft|hard>`.

## Corpus synonyms (`term_aliases`) — automatic on every path
`mine-aliases` extracts brand/generic pairs, acronym expansions and alias phrases
straight out of the corpus text ("MOUNJARO (tirzepatide) injection", "Securities
and Exchange Commission (SEC)"). Retrieval expands query terms with them, so a
question asking "tirzepatide" still reaches chunks that only ever say "MOUNJARO".

**Every command on this page refreshes it automatically** — `register-documents`,
`update-document` (it routes through the same ingest path) and `delete-document`
(when it affected chunks). It costs little -- an LLM judge (`alias_judge` task:
gpt-6.1-terra / claude-sonnet-5-5 / Qwen3.8-27B by mode) checks only NEW pairs, about
$0.17-0.26 per 600; verdicts are cached --
and it is idempotent: a full scan
replaces the table, so pairs whose supporting text is gone are pruned.

You only need to think about it in three cases:
- **`--limit` smoke tests:** pass `--no-mine-aliases` to skip the full rescan.
  Remember to drop the flag for the real run.
- **A WARNING in the output** (e.g. migration `0006_term_aliases` not applied,
  or `[ingest] alias refresh failed (...)`): the document operation still
  succeeded and the command still exits 0 — so look for it every time. Fix the
  cause (`db-migrate` first), then run `mine-aliases` by hand.
- **Finish every add/update/delete with a real `mine-aliases`** (not
  `--dry-run`, which counts pairs found in the text, not pairs stored). It is
  cheap, idempotent, and exits non-zero if the write fails or the judge left
  pairs unjudged (then the table is unchanged -- just re-run it).
- **DeepInfra mode:** the judge runs on the dedicated Qwen deployment while
  one is up (do the add/update and its `mine-aliases` inside the same GPU
  window) and falls back to serverless 27B by itself when none is. After a
  DELETE (no GPU needed) or when many pairs are new, follow **ingest-corpus**,
  "Alias judge": offer the single-GPU deployment
  (`config/deepinfra_1gpu.sizing.example.json`), and if no GPU has capacity
  (exit 3) run `mine-aliases` on serverless anyway.
- **Review what the judge did** on every real run -- rejected / written /
  pruned counts, model and route, a sample of rejected and kept pairs -- as in
  **ingest-corpus**, "Verify the judge's output" (also how to correct a wrong
  verdict). A graph built before migration 0013 needs a one-off `db-migrate` +
  real `mine-aliases` first (**ingest-corpus**, "Upgrading a graph built before
  the judge").
- **You skipped it earlier:** the staleness is invisible at query time, so check
  with `mine-aliases --dry-run --show 20` if you're unsure.

## Structured data tables — add, change, or remove (optional)
Only for a build that loaded data files with `--structured-data` (check
`uv run python scripts/build_state.py show` for a `structured-data` record);
otherwise skip this section. Tables are not documents: `register-documents`
and `delete-document` do not touch them.
- **Add or change data files:** put them in the same folder and re-run the
  load. An unchanged file (same sha256) is skipped; a new file is profiled
  (paid) and loaded; a changed file is reloaded and its old metadata node
  marked STALE. Each loaded table is then refined and verified again (paid).
  Smoke a new file with `--structured-table <NAME>` first:
  ```
  uv run python -m backend.app.cli extract-entities --structured-only --structured-data "<DATA_DIR>" [--structured-table <NAME>]
  uv run python -m backend.app.cli db-size
  uv run python scripts/build_state.py record structured-tables tables=<n> rows=<n>
  ```
  The new table's concepts map only to EXISTING classes; to add unmatched ones
  to the ontology, see `table-ontology-update` in **ingest-corpus** Step 3b.
- **Remove a table:** there is no per-table delete command yet. Removing the
  file from the folder does NOT drop the loaded table; only `clear-corpus`
  (which wipes the whole corpus) drops data tables. Tell the user rather than
  dropping tables by hand.
- After any change, answer with `--use-structured-data` (see **ingest-corpus**
  Step 6) to confirm the tables still answer.

## Stale artifacts (the follow-on)
After an update or soft-delete, artifacts that depended **entirely** on the
affected document are set `status='STALE'` (mixed-source ones stay `ACTIVE`).
Retrieval **skips STALE rows**, so answers won't cite them — but the rows persist
as tombstones. Two distinct cases:

- **Added a NEW document** → re-run `generate-artifacts` (ingest-corpus Step 5): it
  processes the new ACTIVE chunks and creates fresh artifacts for them. It does NOT
  touch STALE rows (it skips chunks that already have an artifact of that type, and
  only reads ACTIVE chunks) — that's fine, a brand-new doc has no stale rows.
- **Updated an existing document** → run **`regenerate-stale-artifacts`** (below).
  Re-running `generate-artifacts` alone would leave the old STALE rows behind.

## Regenerate stale artifacts (after updates)
```bash
uv run python -m backend.app.cli regenerate-stale-artifacts --dry-run        # preview, no writes
uv run python -m backend.app.cli regenerate-stale-artifacts [--max-cost-usd <cap>]
```
It traces each STALE artifact to its origin document, finds the ACTIVE version that
**superseded** it, regenerates artifacts scoped to that new version (idempotent —
reuses the normal generators), and then **retires** the stale rows (`status ->
DELETED`). STALE artifacts from a plain delete (no successor version) have nothing
to regenerate from — they are simply retired. Run `--dry-run` first to see how many
stale artifacts and updated documents it will act on.

## Notes
- `list-documents --status STALE` and `--status DELETED` show what a change left
  behind.
- Deletes/updates change retrieval results immediately (DELETED/STALE excluded);
  artifact coverage catches up only when you regenerate.
- All long adds run detached (survive a killed session); short ops run directly.
