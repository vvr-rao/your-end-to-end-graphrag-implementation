---
name: ingest-corpus
description: >
  Load the prune-expand ontology into the database, then ingest the document
  corpus — chunk + embed, extract entities/relationships, enrich time, and
  generate intelligence artifacts. The paid, multi-hour steps run DETACHED so
  they survive a killed session, with --limit smoke-tests and a DB-size guardrail.
  Use after run-prune-expand, when building the knowledge graph from documents.
---

# Ingest the corpus into the knowledge graph

This is the corpus half of the build, symmetric with **run-prune-expand** (which
builds the ontology). It loads the ontology into Postgres, then runs the
document-ingestion pipeline. Several steps are **paid and multi-hour**, so they run
**detached** via the harness (`scripts/run_detached.py` + `scripts/job_status.py`)
and you monitor them — you never hold the process.

All commands use `uv run python …`, which works on Linux, macOS, and Windows.

## Preconditions
- `config/models.yaml` exists with keys present (**choose-llm-mode**).
- The database is set up and migrated (**setup-database**).
- A completed prune-expand version folder exists (**run-prune-expand**).

## Golden rules for the paid steps
- **Report the graph counts after EVERY step** (db-init, register-documents,
  extract-entities, enrich-time, enrich-geo, generate-artifacts, mine-aliases),
  smoke tests included. Run
  `uv run python -m backend.app.cli graph-stats`
  and report all six, each with its change since the previous report (printed in
  brackets): **entities created, entity-to-entity edges created (and how many
  touch a concept), concept classes, concept entities created, ontology classes,
  ontology instances.** A step that should have added entities or edges but shows
  `+0` is a failure to surface, not a clean finish.
- **Smoke-test first.** Run with `--limit 5` (or a small corpus), check the result
  and cost with the user, THEN scale to the full corpus. Never launch a full paid
  run without explicit go-ahead.
- **Watch DB size.** Before and after big steps: `uv run python -m backend.app.cli
  db-size`. Free-tier Postgres often caps around 500 MB — flag headroom as it grows.
- **Record each step** so the cross-session tracker can resume after a restart.
- **Full-text handling — know the three different defaults.** Changed
  2026-09-27; older transcripts describe the previous behaviour.

  | stage | shipped default | knob |
  |---|---|---|
  | Step 2 `register-documents` | **full-text ON** — stores BOTH summary and verbatim chunks | `chunking.full_text_chunks: true`, or `--no-full-text-chunks` |
  | Step 3 `extract-entities` | **summary** (opt in per run) | `extraction.from_fulltext: false`, or `--from-fulltext` |
  | Step 4 `enrich-time` | **follows the corpus** | auto; force with `--from-fulltext` / `--no-from-fulltext` |
  | Step 5 `generate-artifacts` | **follows EXTRACTION** (Step 3) | auto; force with `--from-fulltext` / `--no-from-fulltext` |

  `enrich-time` **follows the corpus**: it checks whether `kind='fulltext'`
  chunks exist and uses them if so, falling back to summary. It only needs text,
  so that is the right rule for it.

  `generate-artifacts` **follows EXTRACTION** instead — whichever chunk kind
  carries `viao:assertsAbout` edges. Corrected 2026-09-27 after a measured
  failure: a corpus ingested with full-text chunks but extracted from summary
  chunks sent artifacts at the 583 full-text chunks, which reported
  `0/583 chunks have >=1 entity` and wrote 7,384 artifacts of which **0.9%**
  were entity-linked. Re-running over the 218 summary chunks took that to
  **25.3%**. Artifacts no entity can reach are invisible to the graph arm of
  retrieval, so following the corpus was wrong for this stage.

  Either way you no longer pass `--from-fulltext` by hand, and the old
  instruction that it was "REQUIRED if fulltext=yes" is obsolete.

  **`extract-entities` is deliberately NOT driven by ingestion, because it is
  the most expensive switch in the pipeline.** Measured 2026-09-26 on the
  42-doc `mixed-regression` corpus (40 news articles + 2 long PDFs):

  | | chunks | cost | wall |
  |---|---|---|---|
  | summary (default) | 282 | **$8.75** | 17 min @ concurrency 12 |
  | full-text | 1,222 | **~$38** (extrapolated at $0.031/chunk) | ~70 min |

  That is ~4.3x on a mixed corpus and ~18x on corpora of long reports, where
  summaries compress hardest. Two traps before you pass `--from-fulltext`:
  - **`--max-cost-usd` defaults to 5.0**, so a full-text run trips the cap
    almost immediately. Raise it explicitly and say the number to the user.
  - **Extraction is all-or-nothing** — it writes everything at the end, so a
    cap trip or a kill loses the whole run's spend.

  **What you actually give up by leaving it OFF is narrower than it sounds.**
  Retrieval reaches the full-text chunks regardless, through the
  document-mediated full-text bridge — citations still quote verbatim text.
  What you lose is *direct entity edges into* verbatim text, i.e. entity recall
  for facts that appear only deep inside a long document and never reach its
  summary. Turn it on for that recall, never for citation quality. Do NOT
  describe the default as leaving full-text chunks "never mined" — they are
  embedded and retrieved; only extraction skips them.

  Step 2 still records the choice in the tracker as `fulltext=yes|no`; it is
  now what Steps 4 and 5 detect automatically.
- **Check rate-limit headroom and RECOMMEND raising concurrency. Do this before
  every long paid step.** Run:
  ```
  uv run python scripts/tpm_check.py "<DOCS>"
  ```

  > **DeepInfra mode with `cli ingest`:** the run rents the GPU itself. When it stops
  > with a GPU approval, read the terms it shows to the user (provider, GPU, rate,
  > longest time, most it can cost, shutdown) and run `ingest approve` ONLY after the
  > user approves that rental -- never for them, also not under CHOOSE FOR ME. It is
  > released by the run; `ingest status` shows it. A DeepInfra GPU needs the watchdog
  > (`uv run --with "modal>=1.0" python scripts/modal_watchdog.py deploy`, with the
  > user's OK: it copies DEEPINFRA_API_KEY, or DEEPINFRA_WATCHDOG_API_KEY, from .env
  > to the Modal secret `yegi-deepinfra` itself, without showing it -- never read,
  > print or ask for the key).
  > The steps below are for running the stages one by one.
  >
  > **DeepInfra mode, stage by stage:** a dedicated deployment has no TPM/RPM, so `tpm_check.py`
  > does not size it. If a deployment is still running from prune-expand, reuse
  > it (its concurrency is already written). Otherwise run `uv run python
  > scripts/deepinfra_sizing.py "<DOCS>"`, show the preferred configurations —
  > **4x B200, 4x H200 (each as two 2-GPU instances), then 2x B200, 2x H200,
  > 2x H100** — and with approval of their rates (Modal 2x H200 ~$9.98/h is the
  > fallback) run `uv run --with "modal>=1.0" python scripts/gpu_provision.py up
  > --from-sizing .build/sizing.json --apply-concurrency --yes` (takes the first
  > DeepInfra option with capacity, or Modal when DeepInfra refuses deployments, writes that configuration's concurrency, sized from
  > its GPU memory and THIS machine's memory — the sizing's `Local memory` line;
  > if it reports a value "capped by local memory", say so; it also writes
  > `table_extraction` + `table_page_vision`, sized from this machine's free
  > memory -- read both out). DeepSeek-V4.1-Flash
  > (relationships) stays serverless. register-documents, extract-entities, enrich-time,
  > **enrich-geo** (its `geographic_containment` task is on the dedicated model) and
  > generate-artifacts all call the GPU: run them back to back -- Step 4b included,
  > and the final real **`mine-aliases`** (its `alias_judge` uses the deployment
  > while it runs) -- then **stop the GPU** (`gpu_provision.py down`, either backend). If the
  > deployment is already gone when Step 4b runs, point `geographic_containment` at
  > serverless `Qwen/Qwen3.8-27B` (same weights, ~19 tok/s: 19 calls took ~25 min on
  > a 66-document corpus) rather than skipping the step. Measured on 2x B200:
  > 11 documents took ~10 min of GPU time for extract + artifacts. Full order:
  > **choose-llm-mode** skill, "DeepInfra mode".

  It reads each provider's own rate-limit headers (OpenAI / Groq
  `x-ratelimit-limit-tokens` + `-requests`; Anthropic's separate input/output
  token limits + requests) for every model `config/models.yaml` routes to, and
  prints one row per concurrency knob: **now**, **suggest**, and the **binding
  task**. A stage is sized by the TIGHTEST model among the tasks it runs --
  `entity_extraction` covers seven tasks, one of them
  (`relationship_orphan_check`) on the big model (gpt-6.1-terra; Haiku 5.5 in
  Anthropic mode) and `entity_validate` on Sonnet 5.5 in Anthropic mode;
  `artifact_generation` also drives Insight / rollup on gpt-6.1-terra and
  gpt-5.4 (Sonnet 5.5). Calls are sized on each task's typical reply, not the
  `max_tokens` ceiling. Passing the corpus also sizes
  `chunking.streaming_batch_size`. If the build has a structured-data folder
  (`build_state.py show` lists a `structured-data` record), add `--structured`
  so `evaluation` accounts for the table selector's ~100k-token prompts.
  Costs ~nothing (one tiny probe per model).

  If **build-app** step 2b already sized the run (tracker step `sizing`), show
  the table again so the user sees current numbers, but only re-propose changes
  if the mode or tier changed. When the user agrees to values, WRITE them --
  the tool edits only the `concurrency:` block and keeps every comment:
  `--apply` takes every suggestion (including the memory-sized
  `table_extraction` + `table_page_vision`), `--set stage=N` (repeatable) sets
  their own. Never `--apply` without their go-ahead.

  **This machine's memory:** read out the `Machine memory` / `Local memory`
  lines — they are measured on the machine the skills run on, and size the
  memory-bound knobs (`table_extraction` workers, `table_page_vision` pages in
  flight per worker, `streaming_batch_size`, and in
  DeepInfra mode every in-flight request). The `Build memory` verdict is about
  prune-expand's peak; if it says DOES NOT FIT here, prune-expand on this corpus
  was already at risk on this machine — say so before ingesting.

  **Platform:** the rate-limit probe is a plain HTTPS call and behaves the same
  on Linux, macOS and Windows. Only the *memory* half is OS-specific
  (`/proc/meminfo`, `vm_stat`+`sysctl`, `GlobalMemoryStatusEx` -- all built in).
  If it prints "skipping memory-based advice", it is memory detection that
  failed, not the limits: keep the printed TPM/RPM numbers and get RAM from the
  OS's own command (see **run-prune-expand** Step 2c for the per-OS table and
  the macOS "Pages free" trap).

  **It now reports THREE limits, not two.** The third is the DATABASE connection
  pool, and it is the one that has actually broken a run. The pool cannot
  outgrow what the server accepts: Supabase free tier in SESSION mode caps the
  whole PROJECT at 15 client connections. Measured 2026-09-26:
  `extract-entities --concurrency 32` lost 62 of its first 71 chunks to
  `(EMAXCONNSESSION) max clients reached in session mode` -- because the POOL was
  grown to 32 connections. Keep `database.pool_size` + `max_overflow` at or
  under 15 on Supabase; that is what prevents it.

  | limit | bounds | set by |
  |---|---|---|
  | **TPM / RPM** | every LLM stage | the provider, read from response headers |
  | **Memory** | `table_extraction`, `table_page_vision`, `streaming_batch_size` | this machine |
  | **DB pool** | `evaluation` (worker concurrency); every stage (pool size vs the server's client cap) | `database.pool_size` + `max_overflow` |

  So the rate-limit suggestion is an UPPER BOUND, not an instruction: a
  pool-capped stage runs at `min(suggestion, pool ceiling)` however high you set
  it, and the CLI prints the reduction when it applies. `summarization`,
  `entity_extraction` and `artifact_generation` are NOT capped -- their workers
  hold no DB session while waiting on the LLM (checked by a unit test that scans
  for awaits inside `session_scope()`), so 64 workers share a 12-connection pool
  in millisecond slices. Every `prune-expand` stage is exempt too, because it
  never touches the database. Raise `database.pool_size` only if the SERVER
  allows it.

  **Explain BOTH knobs, because batch size usually wins.** `streaming_batch_size`
  (default 8) is how many DOCUMENTS are summarized at a time, and batches are a
  hard barrier -- only the current batch's work exists. So
  `effective concurrency = min(concurrency, windows in this batch)`, roughly
  `batch_size x 2.5`. At batch 8 that caps you near 20 parallel calls, and a
  concurrency above that is simply idle. Raising concurrency alone does nothing
  until the batch size moves.

  Keep 8 / 32 as the shipped defaults -- safe on small-RAM boxes and low tiers.
  RECOMMEND changes, do not apply them unprompted.

  **The tool also reads this machine's free memory** and suggests
  `concurrency.table_extraction` (default 1, MEMORY-bound: one subprocess per
  PDF, ~152 MB each). With `--tables` on a PDF-heavy corpus that serial
  extraction is often the single biggest time cost -- 18 PDFs at 1 is ~100
  minutes. Report free RAM, note if there is NO SWAP (an over-commit is then a
  hard kill), and suggest closing other apps if under ~1.2 GB free. It also
  suggests `concurrency.table_page_vision` (default 1): whole-page vision calls
  in flight inside one PDF, ~5 MB each, sized TOGETHER with `table_extraction`
  from the same budget. A statement-heavy filing sends dozens of pages at
  40-150 s each, so this is what shortens a single long PDF; results are
  identical at any value. Apply with `--set table_page_vision=N`.

  Then **tell the user what you found and propose a number**, e.g.
  > *"Your gpt-6-luna limit is 180M TPM and we're set to 32 — that's using well
  > under 1% of it. I can raise it to 64-125 and cut the wall time roughly
  > proportionally. **This won't reduce cost at all** — the same tokens get sent
  > either way; it only makes the run finish sooner. Want me to?"*

  **Present it as a CHOICE, not a number.** Give conservative / recommended /
  aggressive options with what each buys AND costs, then ask which they want,
  and make clear they can name their own value or keep the defaults. See
  **run-prune-expand** Step 2c for the option table and the four effects to
  state (speed-not-savings, ~2% more spend from cache dilution, 429 risk on the
  large-reply stages, HARD KILL risk on `table_extraction` / `table_page_vision`).

  **If their TIER is what caps the number** -- not memory, not corpus size --
  say so explicitly and point them at platform.openai.com → Settings → Limits
  to request an increase. A constraint nobody names is one the user cannot act
  on.

  Be explicit every time that **concurrency buys SPEED, not savings.** Users
  reasonably assume a tuning knob saves money; this one does not. If anything it
  costs ~2% more, because a higher value slightly lowers the prompt-cache hit
  rate (measured 69% → 49% going 4 → 32).

- **The numbers.** Steps 2, 3 and 5 read
  `concurrency.{summarization,entity_extraction,artifact_generation}` from
  `config/config.yaml`; each also takes `--concurrency N` for a single run. Wall
  time scales close to linearly: a 1.6M-token corpus took ~4 hours at 4 and is
  ~25 minutes at 32. Measured utilisation at 32 was **~0.5% sustained** on a 10M
  TPM tier, with **zero** burst pressure on the token bucket — so on tier 3+ the
  limit is not the constraint, our setting is.
  - `config.example.yaml` ships a conservative **8** for unknown tiers.
  - **Lower to 4-8 on tier 1-2**, where several large concurrent calls throttle.
  - Do NOT raise `expansion.max_concurrent_llm_calls` to match. It drives
    `class_proposal`, whose replies run to ~10-15k tokens on the big model
    (measured safe range 4-8 on gpt-4.1 at a ~2M TPM tier).
  - Each command prints its resolved value on startup
    (`[extract-entities] concurrency = 32`) — quote it back when reporting.

## Step 1 — Load the ontology into the DB
First get the prune-expand folder path (the helper prints it):
```
uv run python scripts/latest_run_dir.py prune-expand
```
Then, substituting that printed path for `<PE_DIR>`, load it and record the step
(db-init is an idempotent upsert):
```
uv run python -m backend.app.cli db-init --input "<PE_DIR>"
uv run python -m backend.app.cli db-status
uv run python scripts/build_state.py record db-init path="<PE_DIR>"
```
If `merged.owl` was edited, db-init stops and names `apply-ontology-edits`; see
run-prune-expand Step 1c.

**Loading a changed ontology over an existing graph:** db-init changes what changed,
adds what is new and removes what is gone, all in one step that either completes or
leaves the database as it was. If a removed class is still used by entities or tables,
it stops and lists the choices per class: `--removed-class "<address>=keep"` (the class
returns to the ontology, in a new folder), `=parent` (its entities move to its only
parent) or `=<address of a parent>`. Read the list to the user and let them choose.

## Step 2 — register-documents (chunk + embed; long, paid)
Confirm the corpus path (reuse the one from run-prune-expand if it's the same;
otherwise ask — never scan+pick). Discuss the options with the user:
- `--tables` — also extract structured tables from PDFs (retrievable rows/columns).
- `--full-text-chunks` — **ON by default** (`chunking.full_text_chunks: true`); pass
  `--no-full-text-chunks` for summary-only. Additionally stores verbatim full-text chunks (better recall
  + exact citations) at the cost of DB size. **If you use it, Steps 3 and 5 must run
  with `--from-fulltext`** (see the full-text-consistency rule above) — decide this
  once, here.

Documents are loaded in batches of `chunking.register_batch_text_mb` of text (64), and
PDFs are read page by page, so a corpus larger than memory loads; lower the value only
if a run is killed for memory. With `cli ingest`, the plan's **Readiness** lines say
whether memory and disk suffice before anything starts (a container's own memory
limit counts); report a BLOCKED line to the user as it is, and never add
`--start-anyway` for them. Links in the documents folder are followed only into it or
into `ingestion.source_roots`; tell the user which files are listed as "outside the
approved folders" rather than adding a root yourself.

**Smoke-test** with `--limit 5`, review, then scale. Add `--no-mine-aliases` to the
smoke test only (see the alias note below). Launch detached (single-line command;
choose a fresh `RUN_ID`, e.g. `register_docs_<date+time>`):
```
uv run python scripts/run_detached.py <RUN_ID> uv run python -m backend.app.cli register-documents --input "<DOCS>" [--tables] [--no-full-text-chunks]
uv run python scripts/job_status.py <RUN_ID> 40
```
On completion, check `db-size`, then record — **including whether full-text was used**
(`fulltext=yes` unless you passed `--no-full-text-chunks`). Steps 4 and 5 now
detect this from the corpus themselves; the record is for humans and for
`extract-entities`, which stays opt-in:
```
uv run python scripts/build_state.py record register-documents docs=<n> chunks=<n> fulltext=<yes|no> tables=<n>
```

**Tables with failed vision pages (`[ingest][tables] WARNING ... vision failed on page(s) [...]`).** A whole-page vision request that times out twice (DeepInfra preset: 750 s, 1 retry) no longer costs the PDF its tables: the result is cached as PARTIAL, every table that was extracted is loaded, and the warning names the missing pages. Re-running `register-documents --tables` (or prune-expand `--tables`) retries ONLY those pages -- the other pages' vision answers are replayed from the cache. Report the failed pages to the user; a page that fails every time usually has a very long answer for the model's current speed. In DeepInfra mode, retry such pages BEFORE creating a GPU deployment, or the deployment idles while they run.

**Corpus synonyms refresh automatically here.** A successful (non-dry-run) ingest
ends by re-running `mine-aliases`, which extracts brand/generic pairs, acronym
expansions and alias phrases straight out of the text — "MOUNJARO (tirzepatide)
injection", "Securities and Exchange Commission (SEC)". Retrieval uses these so a
question asking "tirzepatide" still reaches chunks that only ever say "MOUNJARO".
Each mined pair is then checked by an LLM judge (`alias_judge` task; see "Alias
judge" below) and only true synonyms are stored. Verdicts are cached, so a refresh
pays only for NEW pairs (~$0.17-0.26 per 600 on OpenAI / Anthropic). It always
rescans the whole corpus, so:
- **Pass `--no-mine-aliases` on `--limit` smoke tests** — a full rescan there is
  wasted work.
- **Never pass it on the real run.** Skipping it leaves the alias table stale for
  exactly the documents you just added, and nothing at query time says so.
- **A failed refresh does NOT fail the command.** register-documents prints
  `[ingest] alias refresh failed (...)` and still exits 0, so check the log for
  that line on every real run -- and if it is there, apply migrations
  (`db-migrate`) and run `mine-aliases` by hand before moving on. (2026-10-19:
  one pair the database ordered differently from Python rolled back the whole
  refresh -- fixed in migration 0012 -- and the web-search graph shipped with an
  empty alias table; the exit code was 0.)
  Read the log's tail (Claude reads it directly; shell-neutral):
  ```
  uv run python scripts/job_status.py <RUN_ID> 400
  ```
  and look for a line containing `alias refresh failed`.
- Look at the pair count it prints. Zero pairs on a real corpus means the guards
  are rejecting everything; run `mine-aliases --dry-run --show 40` to inspect.
- `[ingest] alias refresh failed (AliasJudgeIncompleteError ...)` means the judge
  left pairs without a verdict; `term_aliases` is unchanged. Re-run `mine-aliases`
  -- verdicts already made are cached, so it only asks for the rest.

### Alias judge -- which model, and the GPU in DeepInfra mode
The judge follows the LLM mode: `gpt-6.1-terra` (OpenAI, Groq+OpenAI),
`claude-sonnet-5-5` (Anthropic), Qwen3.8-27B (DeepInfra). Not a small model:
gpt-4.1-mini kept ~85 wrong pairs of 264 on the web-search corpus, while
gpt-4.1, claude-sonnet-4-6 and the 27B kept ~5 each (2026-10-22). In DeepInfra mode it
uses the **dedicated deployment while one is running** and otherwise falls back
to serverless `Qwen/Qwen3.8-27B` on its own (it checks the deployment's status
first; the report's `judge (...)` line names the route). Serverless 27B decodes ~20 tok/s, so:
- **During a build:** run the final `mine-aliases` (Step 6) BEFORE deleting the
  deployment -- it is the cheapest moment, the GPU is already paid for.
- **Stand-alone refresh with many new pairs** (`mine-aliases --dry-run` shows the
  count as `unjudged`; more than ~200): offer a **single-GPU** deployment. Qwen3.8-27B
  FP8 is 30.9 GB, so one GPU is enough. Show the rates, and on approval:
  ```
  cp config/deepinfra_1gpu.sizing.example.json .build/sizing_1gpu.json
  uv run python scripts/deepinfra_deploy.py create --from-sizing .build/sizing_1gpu.json --name qwen27b-alias --yes
  ```
  It tries 1x H100 ($2.20/h) -> 1x H200 ($2.69/h) -> 1x B200 ($3.69/h) and loads in
  ~5-8 min. If DeepInfra refuses deployments (exit 3/4), use Modal instead:
  `uv run --with "modal>=1.0" python scripts/gpu_provision.py up --backend modal --from-sizing .build/sizing_1gpu.json --modal-num-gpus 1 --modal-gpu H100 --yes`
  (no model id to copy: it writes `DEDICATED_BACKEND=modal` and re-renders models.yaml; stop with `gpu_provision.py down`). Ask the user to put the printed model id in `.env` as
  `DEEPINFRA_FLASH_MODEL` (an identifier, not a secret -- they edit `.env`, you
  never read it), then activate it and run the refresh:
  ```
  uv run python scripts/select_llm_mode.py deepinfra
  uv run python -m backend.app.cli mine-aliases --show 15
  ```
  Delete the deployment as soon as it finishes. **If `create` exits 3 (no GPU had
  capacity), just run `mine-aliases` normally** -- it falls back to serverless by
  itself; it is slower, not wrong.
- A handful of new pairs: skip the GPU, serverless is fine.

### Upgrading a graph built before the judge (migration 0013)
A database populated before 0013 (e.g. the Supabase graph behind a Render
deploy) still holds UNJUDGED pairs, and retrieval uses every one of them. Fix it
once, after pulling the code:
```
uv run python -m backend.app.cli db-migrate          # applies 0013_term_alias_judgements
uv run python -m backend.app.cli mine-aliases --dry-run --show 5   # "unjudged N" = pairs to judge
uv run python -m backend.app.cli mine-aliases --show 15            # judges all, prunes the false ones
```
The first real run judges every pair (DeepInfra: offer the single GPU above if N
is large), writes only the true ones and prunes the rest (`pairs pruned:` in the
report). Production DB: confirm with the user before running it -- it rewrites
the live alias table. Switching LLM mode later re-judges with the new mode's
model on the next refresh (verdicts are cached per model), at the cost above.

### Verify the judge's output -- every real run
Report from the `mine-aliases` output: **pairs mined, rejected, written,
pruned**, and the `judge (<model>, <dedicated|serverless>): ...` line -- model,
route (DeepInfra only) and cost. Then show the user ~10 of the
"rejected by the judge" lines it prints and ~10 kept pairs (`--show`), and flag
anything that looks wrong. What to expect (web-search corpus, 2026-10-22): about
70% rejected, almost all "facility (owner)", "company (country)", acronym vs a
fragment of its name (`Energy <-> DoE`) and page text; each strong judge lost ~5
true acronyms and kept ~5 doubtful pairs. A rejection rate far from the corpus's
usual, or rejected pairs that are obviously true synonyms, is a finding -- say so.

Inspect verdicts with their source passage (read-only):
```
SELECT surface_a, surface_b, same, left(context, 160)
  FROM graphrag.term_alias_judgements
 WHERE judge_model = '<model or verdict_key, e.g. Qwen/Qwen3.8-27B>'
 ORDER BY same, surface_a LIMIT 50;
```
**Correcting a verdict** (only with the user's OK -- it changes what retrieval
expands): flip it, then re-run so `term_aliases` follows. The verdict cache is
per model, so the fix holds until the mode changes; for a pair that must always
exist, add a `manual` row instead (README "Identity Layer"; manual rows are
never judged or pruned).
```
UPDATE graphrag.term_alias_judgements SET same = <true|false>
 WHERE judge_model = '<model>' AND term_a = '<normalized a>' AND term_b = '<normalized b>';
-- then: uv run python -m backend.app.cli mine-aliases
```

## Step 3 — extract-entities (entities + relationships; long, paid)
Mints entities/relationships per chunk — **no new ontology classes**. **If Step 2
recorded `fulltext=yes` (check `uv run python scripts/build_state.py show`), you MUST
**Use `--batch-size` on any run you would mind losing.** Without it the run is
all-or-nothing: every LLM call happens first and everything is written once at
the end, so a kill, a crash or a `--max-cost-usd` trip at 90% discards the whole
spend (measured: 282 chunks, $8.75, 17 minutes, nothing durable until the final
second). With `--batch-size N` each batch commits, and a re-run resumes by
itself — chunk selection already skips chunks that have entity edges, so the
graph is the progress marker and there is no checkpoint file. Prefer the
LARGEST batch you can afford to lose (100-200 on a multi-thousand-chunk run):
variant-spelling collapse and the class plurality vote see one batch rather than
the whole run, so a spelling split across batches may not merge. Default is 0
(single-shot) via `extraction.batch_size`.

Chunks that yield NO entities never get an edge and so can never be marked done;
the streaming loop attempts each once, then steps past it, and reports the count
at the end as an ontology-fit signal.

`--from-fulltext` is OPT-IN and costs ~4.3x (~$38 vs $8.75 on the 42-doc
reference corpus) — see the full-text table at the top. If you pass it, also raise
`--max-cost-usd` (default 5.0 trips almost immediately). Default takes entities from the summary
ones. Single-line launch:
```
uv run python scripts/run_detached.py <RUN_ID> uv run python -m backend.app.cli extract-entities [--limit 5] [--batch-size 100] [--from-fulltext (OPT-IN: ~4.3x cost, raise --max-cost-usd)] [--max-cost-usd <cap>] [--structured-data "<DATA_DIR>" (only with a structured-data folder; see Step 3b)]
uv run python scripts/job_status.py <RUN_ID> 40
uv run python scripts/build_state.py record extract-entities entities=<n>
```

**Entity-to-entity relationships (TWO LLM calls per chunk).** This step now
also mints typed `entity -> entity` edges. Pass 1 extracts entities as before;
pass 2 asks for relationships between them, using a predicate menu narrowed to
those entities' actual classes. The run prints a line to report back:
```
[extract-entities] entity->entity relationships: N written, M dropped
    (unresolved=.., bad_predicate=.., domain_range=.., no_evidence=..)
```

### ALWAYS report two coverage percentages, not just the raw counts
The run prints absolute numbers; a count alone does not tell the user whether
the ontology fits their corpus. Compute both and report **percentage AND
absolute**, because each answers a different question -- the percentage says how
well the ontology fits, the absolute says how much was actually lost.

**1. Entities dropped for want of a class.** From the `entity drops:` line and
the `DONE: entities (minted=N` line:
```
abstained % = abstained / (minted + abstained) * 100
```
Report as: `"X% of entity mentions were dropped (N of M) because no ontology
class fit them"`, and name 3-5 of the examples the run prints. Then say which
of the two causes it is -- they need different fixes and the log's own wording
picks the wrong one often enough to check:
- If the `recovered ... abstention(s) whose proposed_type named a class that
  EXISTS` count is **also high**, the menu is too narrow, NOT the ontology. A
  prune-expand run would not help; `--candidate-classes` or
  `extraction.pinned_class_labels` would.
- If the abstained examples are things the ontology plainly *should* cover
  (an organisation when `Organization` is pinned), it is neither -- flag it as
  unexplained rather than recommending a prune-expand run.
Anything **over ~15%** is worth calling out explicitly as a coverage problem.
Measured reference: a 66-doc corpus with a corpus-fitted 2,160-class ontology
still abstained on **12.5% (459 of 3,680)**, so double digits is normal and a
fitted ontology does not drive it to zero.

**2. Relationships that fell back to the generic predicate.** From the
`relatedTo (no ontology predicate fitted)` line:
```
relatedTo % = relatedTo / total edges written * 100
```
Report as: `"Y% of relationships (N of M) had no matching ontology predicate and
were recorded as graphrag:relatedTo, keeping the passage's own phrase"`. These
edges are NOT lost -- they are traversable and vector-searchable on that phrase
-- so present this as a vocabulary gap, not a failure. The run also histograms
the most common phrases; quote the top few, because they are a concrete
shopping list of predicates the ontology is missing. Measured reference: the
same 66-doc run routed **15.2% (178 of 1,173)** to relatedTo, with
`has capacity` x24 and `ranked above` x12 at the top.

**Before launching, confirm all THREE relationship tasks are in
`config/models.yaml`.** They are NEW tasks; a config predating them makes the
step print a one-line notice and quietly do less -- easy to miss in a long log,
because the run still looks successful:
```
uv run python -c "import yaml;t=yaml.safe_load(open('config/models.yaml'))['tasks'];print({k:(k in t) for k in ('relationship_extract','relationship_verify','relationship_repair')})"
```
Any False: run **choose-llm-mode** to refresh the preset, or copy the missing
blocks from `config/models.example.yaml`. What each one costs you if absent:
- `relationship_extract` missing -> **no entity->entity edges at all**.
- `relationship_verify` missing -> edges are written **without the
  support check**, so quotes that contradict their own claim get through.
- `relationship_repair` missing -> only matters with `--rescue-relationships`,
  which is off by default.

What to tell the user afterwards:
- **It is not more expensive.** Measured on 442 chunks: 305 edges at $0.31 as
  two passes, versus 84 edges at $0.32 as one call. The entity prompt shrank
  and the second call is skipped when a chunk has under two entities or no
  fitting predicate.
- **Every edge carries a verified evidence quote**, stored on the edge, so an
  edge can be audited without re-reading the chunk.
- **0 written is a real signal, not necessarily a bug** -- usually the ontology
  declares no object property whose domain AND range both match this corpus's
  classes. The run says so explicitly; surface it rather than calling it done.
- **Quality is good, not perfect.** Three gates now stand between a proposal
  and an edge: the quote must occur in the chunk, must NAME BOTH ends, and a
  third LLM pass judges whether it actually supports the claim in that
  direction. Hand-checked precision rose from ~50% to ~85% across three
  corpora. It is not 100% -- do not present the edges as clean.
- **Acceptance is deliberately low.** Roughly 15-22% of proposals become edges.
  The largest rejection bucket is `domain_range`: the ontology offers no
  predicate whose declared domain AND range fit that pair. That is usually a
  vocabulary gap, not a bad extraction.
- `--orphan-batch-size N` (default 8) -- orphans per `relationship_orphan_check`
  call. The check is what rescues entities both relationship passes missed, and
  its recall collapses on a long list: measured, a 31-orphan call proposed 2
  rescues where the same model asked about ONE found the edge at 0.95 confidence.
  Batching at 8 moved edges 192 -> 226 (+18%) and still-unlinked 1066 -> 926 on a
  30-document corpus, for +48% on this step's cost ($2.09 -> $3.10). Raise it to
  cut cost at the price of recall; lower it to spend more for more edges.
- `--no-relationships` reproduces the older entity-only behaviour.
- `--no-verify-relationships` skips the third pass. Only for reproducing
  pre-verification behaviour; it lets contradicting quotes through.
- `--rescue-relationships` (**off by default, it measured WORSE**) re-asks for
  type-rejected claims using a wider either-end predicate menu. It rescued 74
  claims on one corpus and precision fell ~75% -> ~45%, because the wider menu
  admits predicates whose OTHER end is nonsense. Do not enable it casually.
- `--entity-identity name|name-class`. Default `name` gives ONE node per name,
  primary class by majority vote, other observed classes kept as extra
  `rdf:type` edges. `name-class` restores the old behaviour, which split one
  entity into a node per class -- measured 18 separate "Google" nodes on a
  30-doc corpus, which breaks multi-hop traversal. Use `name-class` only if
  your corpus has genuine homonyms that must stay distinct.
- **Watch the identity line in the log.** `name-level identity: N name(s) seen
  with more than one class collapsed to a single node` tells you how much
  fragmentation was repaired. Zero on a large corpus is suspicious.
- An EXISTING graph has none of these edges until extract-entities re-runs.

## Step 3b — Load structured tables (optional; only with `--structured-data`)
**Skip this step entirely unless the build has a structured-data folder.**
Check `uv run python scripts/build_state.py show` for a `structured-data`
record (written by run-prune-expand), or ask the user whether they have data
files they want answerable with SQL; it is optional and nothing else depends on
it. If prune-expand was run with `--structured-data <DIR>`, load the same folder now.
A folder that prune-expand never saw also works: the tables are profiled now
(paid; their concepts are only mapped to EXISTING classes, see
`table-ontology-update` below).
This creates one Postgres table per data file in the `graphrag` schema (named
after the file; a source-folder prefix on clashes such as `fred_observations`),
one `TableMetadata` node per table, and edges from that node to ontology
classes (columns/metrics/filters) and to EXISTING entities whose names appear
in key columns. No new entities are created.

It reads the metadata cache written by prune-expand, so it should make **zero**
profiling calls — confirm the line `metadata: N from cache, 0 profiled now`.
Anything profiled now means the cache was missed (different files, or a
different machine); say so before continuing on a large folder.

Smoke-test, then the full folder (ask before the full run). Either run it with
extract-entities (add `--structured-data "<DIR>"` to the Step 3 launch), or on
its own after it. A large folder runs detached like the other paid steps:
```
uv run python -m backend.app.cli extract-entities --structured-only --structured-data "<DIR>" --structured-limit 2
uv run python scripts/run_detached.py <RUN_ID> uv run python -m backend.app.cli extract-entities --structured-only --structured-data "<DIR>" [--table-profile-concurrency <N>]
uv run python scripts/job_status.py <RUN_ID> 40
uv run python -m backend.app.cli db-size
uv run python scripts/build_state.py record structured-tables tables=<n> rows=<n>
```
Other flags: `--structured-table <NAME>` (repeatable) loads just those tables
(names as printed at start); `--refresh-table-metadata` re-profiles even when
cached (hand edits are kept).
Report: tables loaded / unchanged / failed, rows, class edges, entity edges,
and the `db-size` delta (data tables count toward the database size).
Re-running is safe: an unchanged file is not reloaded; a changed file is
reloaded and its old metadata node marked STALE.

After loading, each table is refined (`table_refine`: gpt-6.2-sol; Sonnet 5.5
high in Anthropic mode) and then VERIFIED (paid, `table_verify`: gpt-6.1-terra;
Haiku 5.5 in Anthropic mode — one call for the columns plus one per 8 stored
queries). In DeepInfra mode table_profile / table_refine / table_verify /
table_lookups / table_concept_map all run on the dedicated 27B (DeepInfra or its
Modal fallback), so keep the GPU up until the structured load in extract-entities
finishes; `table_query_select` at question time is serverless DeepSeek-V4.1-Flash. The
verification is an independent check: column descriptions/roles/units against
the measured data, and every stored query's SQL against its label and
description (ok / re-described / query fixed and re-tested / dropped). Report
the `verified --` line per table, the `stored queries: N selectable, N failed,
N not exercised` line, any dropped queries, measures unresolved after repair,
and `review` notes. Also report places "not in the graph (not created)" and
class proposals that match no existing class (structured data never creates
entities or classes here). Retrieval only runs queries whose exact SQL passed.
Also report per table the coverage ledger counts (`coverage_ledger` categories:
dedicated_measure / generic_query / partial / unexercised / verifier_drop /
unsupported / unfinished / gap) and any entity match left `unresolved` (type
mismatch or ambiguity). A table whose profiling stopped early says
`profiling INCOMPLETE ... a re-run resumes from the checkpoint`: re-run the same
command (only unfinished work is redone) or raise `continuation.max_calls`.
A table loaded before the verified catalog existed is migrated with no LLM by
`table-metadata-refine --relink --table <NAME>`. To verify tables that were
refined before this step existed, or to repeat it:
```
uv run python -m backend.app.cli table-metadata-refine
uv run python -m backend.app.cli table-metadata-refine --reverify --table <NAME>
```

**Unmatched class proposals (optional follow-up).** Loading never creates
classes. If the run reports class proposals that match no existing class and
the user wants them in the ontology, `table-ontology-update` writes a NEW
ontology version with them, imports it and re-links the catalogs (ask first —
it changes the ontology):
```
uv run python -m backend.app.cli table-ontology-update --input "<PE_DIR>" [--no-import]
```

Review loop (optional): `table-metadata-export -o <MD_DIR>` writes one
Markdown file per table; edit the ```json query specs (the ```sql blocks are
compiled from them and read-only). `table-metadata-import <MD_DIR> --dry-run`
compiles every spec, validates it (guard + EXPLAIN) and shows the diff, then
`table-metadata-import <MD_DIR>` applies it (node, embedding, edges, cache).
In the app, a GUIDED `ingest` run does this as a review step
(`review-table-metadata`): the files are in the run folder's `table-metadata`,
and approving with `--apply-edits` checks the changed files (a dry run) before
applying them. A table and its metadata can be deleted on the INGESTION tab's
Data tables page; the file itself is never touched.

## Step 4 — enrich-time (short)
Temporal enrichment (Year/Quarter/Month/Day, parent creation + gap-fill). Fast and
cheap — run in the foreground. Chunk kind is automatic (follows the corpus); the
old rule below is obsolete. **Formerly: add `--from-fulltext` if Step 2 recorded
`fulltext=yes`** (scan the full-text chunks for dates, consistent with Steps 3 & 5):
```
uv run python -m backend.app.cli enrich-time            # chunk kind follows the corpus automatically
uv run python scripts/build_state.py record enrich-time instances=<n>
```

## Step 4b — enrich-geo + embed-relationships (short, ~cents) — ALWAYS RUN
Two small steps that the relationship-aware retrieval depends on. **Run both on
every build, right after Step 4, without waiting to be asked** -- the user does
not have to know they exist. They are cheap and fast; run them in the foreground.
(2026-10-19: a benchmark build that skipped them gave a graph with 1,764 entity
edges and no place containment; enrich-geo then added 664 edges for $0.05.)

**`enrich-geo`** builds the place hierarchy that retrieval expands down, as
`enrich-time` does for periods, so a question about Europe reaches Germany. Prose
never states containment, so extraction never finds it: a 40-document news corpus
had exactly ONE `locatedin` edge. First, with no model, places matching a geography
class follow its `partOfClass` chain, and the containers on it become entities
(`Japan -> East Asia -> Asia`). Then a cheap model links cities and other names
between existing entities (`Bangalore -> Republic of India`); it never adds a node.
The edges are marked `evidence_kind: world_knowledge`, so an answer may use them but
they are labelled rather than presented as something a document said. On a graph
that already ran it, `--ontology-only` adds the hierarchy without the model step.
```
uv run python -m backend.app.cli enrich-geo [--dry-run] [--limit N] [--ontology-only]
```
Report `containers`, `created` and `rejected_by_level`. A high `unresolved` count
means the model named containers that are not entities -- expected, not a fault. If
`places=` is near zero on a corpus full of places, the ontology's place classes
are named something this pass does not recognise; set
`geo_enrichment.class_labels`.

**`embed-relationships`** vectorises each extracted edge as
`<source> <relation> <target>`, which is what the relationship-aware walk matches
a question against. `extract-entities` runs it automatically for the edges IT
writes, so you only need it explicitly:
- after `enrich-geo` (its edges are new and unembedded), and
- on any graph built before migration 0008 (idempotent -- embeds only NULLs).
```
uv run python -m backend.app.cli embed-relationships [--dry-run]
uv run python scripts/build_state.py record enrich-geo edges=<n>
```
Costs embeddings only: a few cents per 100k edges.

**Both are required for the graph to be walkable by relation.** Skip them and
retrieval still works, but it falls back to the broad neighbourhood walk and
loses the relation-matched hop -- silently, with no error. So a build is not
finished until both have run: Step 6 checks it.

## Step 5 — generate-artifacts (Claims/Findings/… ; long, paid)
Per-chunk `Claim`/`Finding`/`Observation`/`Event` + per-doc `Summary`. Opt-in
cross-cluster `Insight`/`Recommendation` via `--type` (gpt-6.1-terra / Sonnet 5.5 — more expensive),
and `--rollup` for hierarchical consolidation. Chunk kind is automatic (follows the
corpus). **Formerly: add `--from-fulltext` if Step 2
recorded `fulltext=yes`** (consistent with Steps 3 & 4). Single-line launch:
```
uv run python scripts/run_detached.py <RUN_ID> uv run python -m backend.app.cli generate-artifacts [--limit 5] [--type Insight --type Recommendation] [--rollup] [--max-cost-usd <cap>]   # chunk kind follows the corpus
uv run python scripts/job_status.py <RUN_ID> 40
uv run python -m backend.app.cli db-size
uv run python scripts/build_state.py record generate-artifacts artifacts=<n>
```

## Step 6 — Report + hand back
Report what's now queryable (documents, entities, artifacts), the final `db-size`,
total cost, and the final graph counts from
`uv run python -m backend.app.cli graph-stats`
(entities, entity-to-entity edges, concept classes, concept entities, ontology
classes and instances). `extract-entities` ends by marking named things filed
under concept classes (`BMW iX3`, `SUSTAIN 6`) so retrieval stops treating them as
concepts; `graph-stats` shows them on their own line and leaves them out of the
concept count. For a graph built before this existed, backfill with
`uv run python -m backend.app.cli classify-concepts` (~1 cheap call per 25
entities; try `--limit 25 --dry-run` first). The corpus is now a knowledge graph — the user can `query` /
`conversation`, or proceed to the **deploy** skill (which needs a **cloud** DB).

**Corpus evaluation (always report it).** `extract-entities` prints a CORPUS
EVALUATION block at its end; after the later steps run it again so the numbers
match the finished graph, and include them in the hand-back:
`uv run python -m backend.app.cli eval-corpus [--label <build name>]`
(entities and concepts per chunk, chunks with 0/1/2/3/4/5/>5 of them, chunks with none, relationships by type,
entities per class and classes with >50, entities and concepts by relationship
count; free, saved under `.build/evals/`). Definitions:
`backend/app/evals/README.md`.

**Typing evaluation (always run it after the corpus evaluation, then report
it).** An LLM judge (task `eval_typing_judge`: `gpt-6-luna` in the OpenAI
presets, `claude-haiku-5-5` in Anthropic mode, DeepSeek-V4.1-Flash serverless in
DeepInfra mode) says yes/no for every entity's
class and every concept's concept class, reading the class definition, its
parents and a passage where the entity is mentioned. ~1 call per 20 entities
(~1,200 entities cost about $0.05); smoke-test with `--limit 60` first:
```
uv run python -m backend.app.cli eval-typing [--label <build name>]
```
It prints Yes / judged and Yes / all for all, entities, concepts and places, and
saves every verdict and reason to `.build/evals/<database>/typing-<time>.jsonl`
(gitignored) for the user to review.

**LangSmith (optional).** LangSmith is only needed if the user wants the
evaluations saved there; every evaluation runs and prints locally without it.
When `LANGSMITH_API_KEY` is in `.env` and `langsmith.user` is set in
`config/config.yaml`, both reports upload by themselves to the
`graphrag-corpus-evals` tracing project (each output ends with a
`[langsmith] project ...` line). Check without reading `.env`:
`uv run python scripts/check_env.py --optional LANGSMITH_API_KEY --config langsmith.user`
(prints present / not set, never the key). If not set, do not block: say
"LangSmith: not configured, nothing uploaded" in the hand-back, and if the user
wants it, tell them to add the key to `.env` themselves (never in the chat; see
build-app step 1b).
Pass the same `--label <build name>` to `eval-corpus` and `eval-typing` so the
runs line up.

**Question evaluation.** If the user has questions, run `eval-questions`. A
plain question file (one per line) gives only the coverage metrics (what the
questions tie to, what the walk finds). A **test set** adds scores: copy the
template `eval_questions/testset.example.json` to
`eval_questions/testsets/<name>.json` and fill in `gold_documents` (file names)
for Recall@K / Precision@K / MRR@K, and `answer_strings` for the answer scores
(format and metrics: README "Evaluations"). Retrieval only costs the question
parse; `--answer` adds a paid answer call per question (needed for
`answer_in_reply`) -- give the user the question count and ask before adding it:
```
uv run python -m backend.app.cli eval-questions eval_questions/testsets/<name>.json
uv run python -m backend.app.cli eval-questions eval_questions/testsets/<name>.json --answer
```
Questions run several at once: `concurrency.evaluation` in config.yaml (the
same knob as `evaluate-queries`; `--concurrency N` overrides it for one run).
Never pick a number yourself -- it depends on the user's own key. If the
sizing step has not run this session, run `uv run python scripts/tpm_check.py`
(add `--structured` when tables are in use): it reads the key's TPM/RPM and
suggests `evaluation` per WHOLE question, and it is capped to the database
pool at run time. Show the user the suggestion and ask before writing it with
`--set evaluation=N`. A higher value cuts wall time, not cost.

Report recall@K, precision@K, mrr@K and the answer scores with the coverage
numbers. With LangSmith configured, the run is uploaded as an experiment on the
dataset `graphrag-<name>` (no chunk text is sent).

**If structured tables were loaded (Step 3b),** every answer command needs the
flag, or the tables are never read (`qa.use_structured_data` is off by default):
```
uv run python -m backend.app.cli query --mode simple_qa --use-structured-data "<question>"
uv run python -m backend.app.cli eval-questions <file> --use-structured-data [--answer]
uv run python -m backend.app.cli evaluate-queries --questions <file> --use-structured-data
```
(`conversation turn` takes the same flag; a test set with
`"use_structured_data": true` turns it on by itself.) Try one question the
tables answer and report whether a `viao:SqlResult_…` citation came back. To
make it the default for this machine set `qa.use_structured_data: true` in
`config/config.yaml`; for the deployed app see the **deploy** skill.

Before handing back, confirm Step 4b ran -- both commands are silent when
skipped. `build_state.py` must show an `enrich-geo` record for this build, and
every entity-to-entity edge must be embedded:
```
uv run python scripts/build_state.py show            # expect: enrich-geo edges=<n>
uv run python -m backend.app.cli embed-relationships --dry-run   # expect: 0 to embed
```
If either is missing, run Step 4b now, then report.

**Always finish by running `mine-aliases` for real** -- not `--dry-run`. Step 2
normally does it, but a skipped or failed refresh is invisible until a query
silently under-retrieves, and `--dry-run` reports the pairs FOUND in the text,
not the pairs STORED: on the 2026-10-19 build it printed 624 while the table
held 0. The real run costs cents (the judge pays only for new pairs), takes
seconds to minutes, is idempotent, and exits non-zero if the write fails or the
judge left pairs unjudged. **DeepInfra mode: run it before deleting the GPU**
(see "Alias judge" above):
```
uv run python -m backend.app.cli mine-aliases --show 15
uv run python scripts/build_state.py record mine-aliases pairs=<written> rejected=<n> judge=<model>
```
Then review the output as in "Verify the judge's output" above. If it fails,
or the pair count is 0 on a real corpus, say so rather than reporting a clean
finish.

## Keyword (BM25) search on an existing graph (migration 0016)
Retrieval's two keyword routes (corpus-wide BM25 and the summary -> full-text
source bridge, both using entity aliases; `qa.keyword_search` /
`qa.keyword_bridge`, ON by default) read a keyword column that migration
`0016_chunk_keywords` adds. A new build gets it from `db-migrate` in the setup
steps. A graph built before it (e.g. the Supabase graph behind a Render deploy)
answers without keyword search until migrated -- no error, just the routes
skipped. Fix it once, with the user's OK on a production database:
```
uv run python -m backend.app.cli db-migrate
```
It fills the column for every existing chunk itself: no re-ingest, no model
calls, a few seconds per thousand chunks.

## Notes
- **Scale ceiling:** at very large corpora both `extract-entities` and
  `generate-artifacts` currently fire all chunk LLM calls before committing, so
  memory grows with corpus size and a kill loses in-flight work. For a first build
  this is fine; for ~10M-token corpora it needs a batched/resumable driver.
- All long steps are detached, so a closed session never kills them; re-attach with
  `job_status.py` and the tracker tells you where you left off.
