---
name: build-app
description: >
  Guide a user through building the whole GraphRAG app end-to-end after a git
  clone — pick LLM mode, set up the database, merge ontologies, run prune-expand,
  load the ontology, ingest documents, and deploy. Orchestrates the
  other skills and the durable-run harness. Use when a user wants to "build",
  "set up", or "get started with" this app.
---

# Build the app, end to end

You are guiding a user who just cloned this repo to a working GraphRAG app,
running every step for them and monitoring the long ones. Be a calm operator:
do one step, confirm it worked, then move on. Never start a paid step until its
preconditions pass.

## Ground rules (always)
- **Credentials never touch the chat.** All API keys and the DB connection string
  go in `.env`, edited by the user. Never read `.env`, never ask for a secret in
  chat, only presence-check keys (see the choose-llm-mode skill).
- **Never auto-discover the ontology or the corpus.** When the user asks to build
  an ontology, SUGGEST a domain ontology (e.g. OCRe for pharma) and let them
  confirm — do not silently pick one. And ASK for the corpus folder path — never
  scan their existing folders/corpuses and choose one yourself. There is no
  default documents path.
- **Long steps run detached** via `scripts/run_detached.py` and are monitored via
  `scripts/job_status.py`, so a killed session never kills the work.
- **Bulk/paid runs are opt-in.** Smoke-test with `--limit` first where available,
  report cost, and get explicit go-ahead before a full corpus run.
- **Report the build counts after every run**: prune-expand prints the ontology
  counts (classes and instances created, concept classes created); every database
  step is followed by `uv run python -m backend.app.cli graph-stats` (entities,
  entity-to-entity edges, concept classes, concept entities, ontology classes and
  instances, each with its change since the last report).
- Watch database size (`db-size` / `db-status`) as data grows — free-tier Postgres
  plans often cap around 500 MB, so keep an eye on headroom.
- **Progress is tracked across sessions** in `.build/state.jsonl` (via
  `scripts/build_state.py`); each step records itself as it completes, and a
  SessionStart hook resurfaces it after a restart. If the user asks "what's the
  status / what did we do last / where were we", use the **build-status** skill.

## Starting from zero ("where do I start?" / "what do I do first?")
Assume the user knows nothing about this app. Don't dump the whole pipeline on
them. Orient in 2–3 sentences, then tell them the natural starting point:

> This tool turns a folder of your documents into a queryable knowledge graph. The
> best place to start is building the **ontology** — a MERGE — and then we run
> **prune-expand** against your documents to grow it. Let's start with the merge:
> where should the ontology come from?

Offer the four ontology sources (the **run-prune-expand** skill drives this — hand
off to it). Suggest based on what they tell you, and confirm; never pick silently:
- **A supported domain** — Pharma → OCRe (no stated license: the user confirms
  they may use it, then downloads it with a free BioPortal key or supplies a file), Finance → FIBO (downloaded
  live), Manufacturing/supply chain → OntoCAPE (not bundled; you'll be told how to
  supply it).
- **Another domain** → no domain ontology; merge the core ontologies only.
- **Their own ontology** → we accept `.owl` / `.rdf` (and `.ttl`/`.xml`/`.zip`);
  ask for a path and warn that very large ontologies are slow/memory-heavy.
- **Modify a previously generated ontology** → ask for the prior version folder
  (edits to its `merged.owl` are found automatically; the skill explains how they are applied).

After the merge, give them the output location and ask them to verify `merged.owl`
in a third-party tool (Protégé) before the paid prune-expand. Class descriptions are
shortened by prune-expand itself; there is no separate step for it. THEN ask for the
corpus, mention the `--tables` option (plus `--table-mining` if the corpus is
financial) and ask their preference, ask whether they also have DATA FILES
(CSV / TSV / JSON / Parquet) to load as SQL tables — `--structured-data`,
optional, see "Structured data" below — and run prune-expand. Walk it one step at a time; never race ahead to a paid step.

## Structured data (optional) — carry the folder through every later step
Data files beside the documents (CSV / TSV / JSON / JSONL / Parquet, or a folder
made by `source_documents/structured_download.py` / `supplementary_download.py`)
can be loaded as Postgres tables in the same database as the graph, with a
verified catalog of parameterized queries per table that questions can run.
**It is optional:** ask once (step 3); if the user has no data files, skip every
item below — no command changes. Never look through their folders for data
files yourself; ask for the path.

When they give a folder, record it right away so later steps (and a restarted
session) know to add the flags:
`uv run python scripts/build_state.py record structured-data dir="<DATA_DIR>"`.
From then on:

| Step | Change |
|---|---|
| 2b sizing | `tpm_check.py "<DOCS>" --structured` (sizes `table_profile` and the selector's ~100k-token prompts in `evaluation`) |
| 3 prune-expand | `--structured-data "<DATA_DIR>"` (+ `--table-profile-concurrency <N>`); smoke with `--structured-limit 2` |
| 4 ingest-corpus | Step 3b: `extract-entities --structured-data "<DATA_DIR>"` (or `--structured-only`) loads, refines and verifies the tables |
| 4 queries + evals | `--use-structured-data` on `query`, `conversation turn`, `eval-questions`, `evaluate-queries` |
| 5 deploy | `qa.use_structured_data: true` in `config/config.example.yaml`, or the deployed app never reads the tables |

The run-prune-expand and ingest-corpus skills carry the details (cost, cache,
review loop, `table-ontology-update`).

## The sequence

### 1. LLM mode + keys  →  invoke skill **choose-llm-mode**
Present all FOUR modes — OpenAI-only (default) / Groq+OpenAI / Anthropic+OpenAI /
**DeepInfra (Qwen + DeepSeek)** — activate the preset, confirm the required keys
are present in `.env`. Every mode except DeepInfra needs `OPENAI_API_KEY`
(embeddings); DeepInfra needs only `DEEPINFRA_API_KEY` (+ the non-secret
`DEEPINFRA_FLASH_MODEL` once a GPU deployment exists). The mode decides the rest
of the build: DeepInfra builds on rented GPUs (step 2b) and needs its own
database (step 2).

### 1b. Optional: LangSmith + Hugging Face (ask once, never required)
Both are **optional**. The build, the evaluations and every answer work without
them. Mention them once here, and skip if the user is not interested:

- `LANGSMITH_API_KEY` (in `.env`) + `langsmith.user` (in `config/config.yaml`,
  a name, not a secret) -- **only** needed if the user wants evaluation runs and
  traces saved to LangSmith. Without them the evaluations still run and print
  locally; nothing is uploaded.
- `HF_TOKEN` (in `.env`; "read" to download, "write" to upload) -- **only**
  needed if the user wants to download datasets (corpora, structured data, test
  sets) from Hugging Face, or store their own in a private repo
  (`source_documents/hf_dataset.py`, needs `uv sync --extra hf`).

Check presence only (prints present / not set, never a value; always exits 0
for optional keys):
```
uv run python scripts/check_env.py --optional LANGSMITH_API_KEY HF_TOKEN --config langsmith.user
```
If one is not set and the user wants that feature, tell them which line to add
**themselves**: open `.env` in their editor and set `LANGSMITH_API_KEY=` or
`HF_TOKEN=`, and set `langsmith.user:` in `config/config.yaml`. **Never** ask
for a key in the chat, never read `.env`, and re-run the check above to confirm.
If the user declines, carry on: report "LangSmith: not configured, nothing
uploaded" with each evaluation.

### 2. Database  →  invoke skill **setup-database**
Ask "have a Postgres DSN, or make a local one?" — warn that a local DB isn't
deploy-ready. Bring up docker Postgres if needed, then migrate + verify. Can run
concurrently with step 3 (prune-expand doesn't need the DB). **DeepInfra mode
embeds with Qwen3-Embedding-4B**, whose vectors cannot mix with OpenAI's: use an
empty or dedicated database — a guard refuses a database already embedded by
another model.

### 2b. Size the run ONCE, up front — rate limits + database → `concurrency:`
> **A run of `cli ingest` (or the web app) sizes itself.** Its plan probes each
> model's rate limits, reads this machine and the database, and writes the values
> into the run's own config, then raises them while the provider shows room
> (there is no concurrency setting for a run). Skip this step for such runs. What follows is for the commands this
> skill runs by hand, which read `config/config.yaml` as it is.
> **DeepInfra mode — size GPUs, not rate limits.** A dedicated deployment has no
> TPM/RPM, so `tpm_check.py` does not size it. Follow the **choose-llm-mode**
> skill, "DeepInfra mode": `deepinfra_sizing.py "<DOCS>"` (free) prints the GPU
> options in the preferred order — **4x B200, 4x H200 (each as two 2-GPU
> instances), then 2x B200, 2x H200, 2x H100** — with each one's hourly rate,
> estimated hours/cost and its own concurrency, sized from that GPU's memory AND
> this machine's memory. With the user's approval of the rates (Modal 2x H200
> ~$9.98/h included), `gpu_provision.py up --apply-concurrency` takes the first
> DeepInfra option that has capacity -- or, if DeepInfra refuses deployments,
> hosts the same model on Modal -- and writes THAT configuration's concurrency. Qwen3.8-27B runs on those
> GPUs; DeepSeek-V4.1-Flash always stays serverless. Plan steps 3–4 to run back
> to back inside ONE GPU window (spin-up is billed every time), and stop the
> GPU (`gpu_provision.py down`) the moment the last creation step finishes. The rest of this step
> (tpm_check) does not apply.
>
> The same sizing also sets the memory-bound table knobs from THIS machine:
> `table_extraction` (PDF workers) and `table_page_vision` (whole-page vision
> calls in flight per PDF), split from one budget (free RAM minus 600 MB; each
> worker 200 MB + 5 MB per page in flight). They are listed with the GPU
> concurrency and written by `--apply` / `--apply-concurrency`. Read both out:
> pages in flight are what shortens a long filing. In DeepInfra mode **host
> the table-vision model** (recommended; serverless Qwen3-VL ran ~60-250 s per
> page, 3-12 min on a slow day, vs ~6-7x faster hosted; the 235B runs on 2x B200, falling back to 4x H200 then 4x H100;
> never 2x H200, where it does not start) — see choose-llm-mode,
> "Table vision: HOST it", for the separate deployment and the cache-key rule.
>
> **Verify this machine's memory first** (the one these skills and the detached
> run use): the sizing prints `Local memory` and `Build memory ... FITS / TIGHT /
> DOES NOT FIT` — the projected peak of Stage 4 + the OWL export for this corpus
> against available RAM (Linux, macOS, Windows). On TIGHT tell the user to close
> other apps; on DOES NOT FIT **stop and ask**: a bigger machine (it prints the
> GB needed), or a subset (`--select-subset` / `--limit`). Never start the paid
> run on DOES NOT FIT — a swapless box hard-kills the run mid-way.

Do this after steps 1 and 2 (it reads the active `models.yaml` and the DB
settings) and before any paid step:
```
uv run python scripts/tpm_check.py "<DOCS>"                 # add --structured with a structured-data folder
```
Each call is sized on the task's typical reply (measured on GPT-6 and Claude
5.5), not the `max_tokens` ceiling — the Claude 5.5 preset sets 64,000 on every
chat task because thinking counts against it.

**Read the `Build memory` line out in every mode.** It projects the peak memory
of prune-expand's Stage 4 + OWL export for THIS corpus and checks it against
the RAM of the machine the skills run on: FITS / TIGHT (close other apps) /
DOES NOT FIT (**stop and ask**: a machine with the printed GB free, or a subset
via `--select-subset` / `--limit`). Do not start a paid run on DOES NOT FIT.
Costs ~nothing (one tiny probe per model, per provider — OpenAI, Anthropic
and Groq alike). It prints a table of every concurrency knob with **now**,
**suggest**, and the **binding task** — each stage is sized by the tightest
model among the tasks it runs, so e.g. `entity_extraction` is bounded by
whichever of its seven tasks has the least headroom. Two rules to tell the user:

- **LLM-driven stages follow the RATE LIMITS** — `summarization`,
  `chunk_classification`, `class_proposal`, `dedup`, `table_mining`,
  `entity_extraction`, `artifact_generation`. `extract-entities` and
  `generate-artifacts` touch the DB but hold no connection while waiting on the
  LLM, so the DB does not bound their worker count.
- **The DATABASE bounds the POOL** — `database.pool_size` + `max_overflow`
  (Supabase session mode: 15 clients for the whole project; set by
  **setup-database**) — and only `evaluation`'s worker count.

Present conservative / recommended / aggressive options (the table and the
four effects to state are in **run-prune-expand** Step 2c: speed not savings,
~2% more spend from cache dilution, 429 risk on the large-reply stages
(`class_proposal`, `dedup`, `table_profile`),
hard-kill risk on `table_extraction` / `table_page_vision`). Besides the rate-limit
stages, the memory-bound table knobs come from the same run: `table_extraction` (PDF
workers) and `table_page_vision` (whole-page vision calls in flight per PDF),
split from one budget — free RAM minus a 600 MB reserve, each worker costing
200 MB + 5 MB per page in flight (`table_concurrency_for_budget`). Read both
out from the `Machine memory` section.
When the user picks, WRITE it — the tool
edits only the `concurrency:` block and keeps every comment:
```
uv run python scripts/tpm_check.py --apply                          # every suggestion, incl. the memory-sized table knobs
uv run python scripts/tpm_check.py --set entity_extraction=32 --set dedup=8   # or their own values
```
Never pass `--apply` without their go-ahead. Record it:
`uv run python scripts/build_state.py record sizing applied=<yes|custom|kept>`.
Later steps re-run the check only if the LLM mode (step 1) or the account's
tier changes; run-prune-expand Step 2c and ingest-corpus still show it before
their paid runs so the user sees current numbers.

### 3. Merge + prune-expand  →  invoke skill **run-prune-expand**
Pick the ontology source (supported domain / other→core-only / their own .owl-.rdf
/ modify an existing folder), merge with the 8 core ontologies, then **report the
output and have them verify `merged.owl` in Protégé**. Next **ask** for the corpus
path, **ask whether to build the ontology from the FULL corpus or from a
representative subset** (`--select-subset` — clusters the corpus and keeps one
document per cluster, one per document type, and every outlier; several-fold
cheaper, and ingestion still uses every document), **ask prune-expand or
expand-only** (expand-only keeps every source-ontology class; recommend it for a
very small corpus, when the user trusts the source ontology and wants it kept, or
when they chose the subset — see run-prune-expand Step 1f), **mention the `--tables` flag
and ask their preference** (and `--table-mining` only for a FINANCIAL corpus --
it mints ontology classes from table labels, which Phase 2 cannot correct
later), **ask whether they have data files for `--structured-data`** (optional;
see "Structured data" above — record the folder if yes), then launch
prune-expand (or expand-only) **detached**, monitoring to completion. First
multi-hour paid step; capture the resulting `v*-prune-expand/` (or
`v*-expand-only/`) folder. If the user edits `merged.owl`, the next
step stops and `apply-ontology-edits` writes a new folder with the edits (run-prune-expand
Step 1c).

### 4. Load ontology + ingest the corpus  →  invoke skill **ingest-corpus**
The corpus half, symmetric with run-prune-expand: it loads the prune-expand
ontology into the DB (`db-init --input`), then chunks+embeds the documents,
extracts entities, enriches time, **adds geographic containment and embeds every
relationship (`enrich-geo` + `embed-relationships`, Step 4b — always run, the
relationship-aware graph walk depends on them)**, generates intelligence
artifacts, and **finishes with a real `mine-aliases`** (corpus synonyms, checked by an LLM judge that pays only for new pairs; the
automatic refresh inside register-documents only warns on failure) — the long
paid steps run detached and monitored via the same harness, with `--limit`
smoke-tests, the 500 MB DB-size guardrail, and a tracker record per step.
With a structured-data folder it also loads the tables (its Step 3b) and runs
the hand-back queries and evaluations with `--use-structured-data`.

### 5. Deploy to Render  →  invoke skill **deploy**
Guides the user through forking the repo, setting `RENDER_API_KEY` + generating a
`BEARER_TOKEN` in `.env`, `render-init` to create the backend + frontend services,
monitoring the build, and the final manual UI token paste. Requires a **cloud**
DB (not the local docker one). Records `deploy` (with URLs) to the tracker.
With structured tables loaded, the deploy skill turns on
`qa.use_structured_data` in the deployed config (its precondition (e)).
In DeepInfra mode the deployed app needs NO GPU: Q&A runs on serverless
DeepSeek-V4.1-Flash and queries embed on serverless Qwen; the deploy skill sets
`MODELS_CONFIG_PATH` + `DEEPINFRA_API_KEY` on the backend.

## After the build — changing the corpus
If the user later wants to **add, update, or delete documents** in an already-built
graph — invoke skill **manage-documents** (idempotent adds, soft/hard delete, and
the STALE-artifact follow-on).

## General questions
If the user asks what the app does, what a step costs, or how a tool works rather
than asking to build — invoke skill **app-help**.
