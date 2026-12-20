---
name: run-prune-expand
description: >
  Merge the chosen ontologies with VIAO + the core ontologies, then run the
  long prune-expand (or expand-only) pipeline DETACHED so it survives a killed
  session, and monitor it to completion. Use when building the ontology from documents (the
  first heavy, paid, multi-hour step). Preserves existing table/summary caching.
---

# Merge + prune-expand (detached, monitored)

This is the first long, paid step (can run for **hours**). It runs **detached**
via the durable-run harness so a dead Claude session never kills it, and you
re-attach by reading its status/log — you do not hold the process.

## Preconditions (check first)
- `config/models.yaml` exists and required keys pass (run **choose-llm-mode** if not).
- The database step can run in parallel or after; prune-expand itself does NOT
  need the DB (it writes a version folder on disk). DB import happens later.

## Step 0 — Start with the MERGE: choose an ontology source (never auto-pick)
If the user asks "where do I start / what do I do first", tell them plainly: we
**start by building the ontology (a MERGE), then run prune-expand against a
document corpus.** First decide where the ontology comes from. Offer these four,
suggest based on their corpus, and CONFIRM — never choose silently, never scan
their folders and pick one:

**1. A supported domain** — pharma, manufacturing / supply chain, or finance. If
they accept, use the matching ontology and tell them how it's obtained:

| Domain | Ontology | How it's obtained (verified 2026-07-21) |
|---|---|---|
| Pharma / clinical | OCRe | Not in the repo: no stated license. The user confirms, then it is downloaded with their free BioPortal key or they supply a file (Step 1) |
| Finance | FIBO | Downloaded live from EDM Council (bundled fallback) |
| Manufacturing / supply chain | OntoCAPE | **NOT bundled** — `fetch_ontology.py` prints the RWTH form URL + where to drop the zip; **pause until they supply it**, don't substitute another ontology |

**2. Another domain** — no domain ontology; merge the 8 core ontologies only. Still
fully works, just without a domain-specific starting vocabulary.

**3. Their own ontology** — we accept `.owl` and `.rdf` (also `.ttl`, `.xml`, or a
`.zip` of these). Ask them to place the file somewhere and give you the path.
**WARN about size:** very large ontologies (hundreds of MB) are slow to import —
owlready2 walks imports — and can exceed memory; smoke-test a big one before
committing to a full run.

**4. Modify a previously generated ontology** — ask for the prior version folder
this tool produced (`output_ontologies/v*-.../`). If they edited its `merged.owl`,
follow "Step 1c — Using an edited ontology".

The 8 core ontologies are ALWAYS merged in, on every path (VIAO, foaf, org,
geography, geography-features-extension, time, skos, domain-concepts). The
geography features extension supplies `AdministrativeArea` -- without it no
sub-national place can sit inside its country, because `Region` outranks
`Country` in enrich-geo's level table.

## Step 1 — Merge (fast, foreground, no LLM)
Run ONE of the following, matching the Step-0 choice. Each merges the pinned 8 core
ontologies + your choice, records the merge, and **prints the version-folder path on
its last line** — read that path from the command output and use it as `MERGE_DIR`
in Step 3 (no shell-variable capture needed, so this works in any shell):
```
# Path 1 — a supported domain (fetches OCRe / FIBO / OntoCAPE):
uv run python scripts/merge_ontology.py --domain <pharma|finance|manufacturing>
# Path 2 — another domain (core ontologies only):
uv run python scripts/merge_ontology.py --core-only
# Path 3 — the user's own ontology (.owl/.rdf/.ttl/.xml/.zip; repeat --ontology for several):
uv run python scripts/merge_ontology.py --ontology "<path the user gave>"
# Path 4 — modify a previously generated ontology: see Step 1c
```
**Pharma (OCRe) needs the user's confirmation first.** Tell them, word for word:
"OCRe has no stated license. Check that you may use it." Only after they say yes,
run the command with the flag that records it:
```
uv run python scripts/merge_ontology.py --domain pharma --accept-license
# or with a copy they already have:
uv run python scripts/merge_ontology.py --domain pharma --accept-license --file "<path the user gave>"
```
Never add `--accept-license` on your own. Without `--file` it needs
`BIOPORTAL_API_KEY` in `.env` (free: an account at https://bioportal.bioontology.org,
key on the account page; the user adds it, never in chat). The file is kept with its
source, date and hash in `source_ontologies/downloaded/pharma/` and used again
without a download. If it stops, report the message; do not continue without OCRe
unless the user chooses another path.

The 8 core ontologies are always included. A file that cannot be read stops the
merge and is named; nothing is merged without it. Merge is deterministic. Large zips like FIBO are slow (~4 min) — expected
owlready2 import-walking, not a hang.

## Step 1b — Verify in Protégé before spending
`merge_ontology.py` already recorded the merge to the tracker and printed the merge
folder path (`MERGE_DIR`). Have the user eyeball the result before the paid step:
Say: *"Open `<MERGE_DIR>/merged.owl` in Protégé (https://protege.stanford.edu/) to
check the class hierarchy looks right before we run the paid prune-expand."* Pause
for their confirmation.

## Step 1c — Using an edited ontology
A user may edit `merged.owl` in any version folder (Protégé, or another OWL editor)
and save it. **Every step that reads the folder finds the edits by itself** and stops
before any cost, listing them. Then:
```
uv run python -m backend.app.cli apply-ontology-edits --input "<FOLDER>"
```
It shows every change with its side effects (what is removed along with a deleted
class, for example) and, after a yes, writes a NEW folder with them and prints its
path. Read the list to the user, get their yes, run it again with `--yes`, and use the
new folder from here on. The folder they edited is never changed. A save without
edits is recognised as such; nothing has to be done.

- **Supported:** rename, change descriptions or comments, move under other parents,
  add or delete a class, change a class address.
- **Anything else** (rules, properties, instances, equivalent classes) is named and
  nothing is applied. The user undoes that part in the editor, or merges the edited
  file as an ontology of their own (`merge_ontology.py --ontology <merged.owl>`),
  which loses the short descriptions and the notes on where classes came from.
- `--use-owl` was removed: it lost those same things without saying so.

## Step 1d — Ask for the corpus (now that the ontology is ready)
Ask the user for the path to their documents folder — **REQUIRED, no default,
never scan their folders and pick one.** Confirm the folder exists and list its
contents back to them (use your own file-listing tools) so they confirm it's the
right corpus. Hold the confirmed path as `DOCS` for Step 3.

## Step 1e — Full corpus, or a representative subset?
Ask which of the two the user wants. **Never auto-pick**, and never decide it
for them based on corpus size alone — the trade-off is about fidelity, and only
they know how much they care.

Lay out both, with the downside of each stated:

| | What it does | Buys | Costs |
|---|---|---|---|
| **Full corpus** (default) | Every document shapes the ontology. | Highest fidelity — nothing can be missed. | Full price. Stage 2+3 scale with document count. |
| **Representative subset** (`--select-subset`) | Profiles + clusters the corpus, then builds from a chosen sample. | Several-fold cheaper and faster; guarantees one document per type plus every outlier. | A concept appearing in exactly ONE ordinary (non-outlier) document can be missed. |

Say plainly how the subset is chosen, because it determines what can be lost:
1. Every document is summarized, compressed, type-labelled, and embedded.
2. k-means clusters the embeddings; **k** is picked by the inertia elbow with
   a silhouette tiebreak. The document closest to each centroid is kept.
3. **Every distinct document type contributes at least one document.** US and
   EU filings, drug labels by country, papers by area — each is its own type,
   because each carries vocabulary the others do not.
4. **Every outlier is kept**, measured by distance to the nearest already-
   selected document. Outliers are the documents least represented by anything
   else, so they are the last thing to drop.

Two points worth stating explicitly, because users assume otherwise:
- **Ingestion is unaffected.** `register-documents` still loads the WHOLE
  corpus. Only the ontology is built from the subset.
- **The summarization is not wasted.** It writes to the same
  `~/.cache/.../eval_summaries/` cache the later full ingest reads, so those
  documents are summarized once for both steps.

If they choose the subset, Step 2d runs the preview — after the Step 2c
sizing gate, whose concurrency values it needs.

## Step 1f — prune-expand or expand-only?
Both build the ontology from the corpus with the SAME flags, cost and stages
(new classes, dedup, source-class equivalence, `--tables`, `--structured-data`).
The only difference is Stage 4:

| | What happens to source-ontology classes the corpus never mentions | Result |
|---|---|---|
| **prune-expand** | Dropped (everything outside the matched classes' IS-A hierarchy, relationship partners and protected prefixes). | Smaller, corpus-shaped ontology. |
| **expand-only** | **Kept.** Nothing from the source ontology is removed; new classes are added. | Full source ontology + corpus additions. Larger: `db-init` embeds more classes and the DB grows (check `db-size`). |

**Recommend expand-only in these three scenarios** (say which one applies):
1. **A very small corpus** — a handful of documents mention only a sliver of the
   ontology, so prune would throw away most of it on thin evidence; later
   documents would then have no classes to land on.
2. **The user trusts the source ontology and wants to retain it** — e.g. a
   curated standard (FIBO, OCRe) or their own ontology they want intact.
3. **They chose the representative subset (`--select-subset`) in Step 1e** —
   the ontology is built from a SAMPLE, but the whole corpus is ingested later;
   pruning on the sample would drop classes that the unsampled documents need.

Otherwise (a large, representative full corpus and a broad source ontology the
user does not need in full) recommend **prune-expand**. Ask and confirm — never
pick silently. Record the choice; Step 2d and Step 3 use it as the subcommand.

## Step 2 — Mention the table options and ask what they prefer
Two independent, OPTIONAL table features — mention both and ask; never pick
silently, and never scan their folders for data files yourself:
- `--tables` — tables INSIDE the PDFs (below);
- `--structured-data <DIR>` — separate data files (CSV / TSV / JSON / JSONL /
  Parquet) loaded as SQL tables; see "`--structured-data DIR`" below.

Proactively tell the user that prune-expand has an optional `--tables` flag, and
ask their preference — don't silently pick. Lay out the trade-off:
- **Without `--tables` (default):** faster and free; tables inside PDFs get read as
  run-on text and lose their row/column structure.
- **With `--tables`:** extracts structured tables from PDFs so their rows/columns
  become retrievable. Costs ~$0.02–0.04 per typical 10-K (vision); DeepInfra mode
  (Qwen3-VL-235B) measured $0.04–0.13 per audited filing (55–99 pages). Vision
  only fires when pdfplumber cannot build the table itself (borderless
  statements, merged cells). Worth it for data-heavy corpora — financial
  filings, spec sheets, anything numeric.
- **`--tables --no-table-vision`:** tables via pdfplumber only — free, but loses
  nested / merged-cell tables.

Only matters for PDF corpora (no effect on plain text). Set the flags in Step 3
to match their answer.

### `--table-mining` — only for FINANCIAL corpora
`--tables` extracts tables; it does NOT add their labels to the ontology. Minting
ontology classes from tables is a second opt-in, `--table-mining` (requires
`--tables`).

Ask for it **only when the corpus is financial** — filings, annual reports,
statements. The six anchor buckets it classifies into (`FinancialTable`,
`Measure`, `Metric`, `Dimension`, `TimePeriod`, `FinancialObservation`) live in
`domain_concepts.owl` and are financial by definition. On a clinical or
engineering corpus there is nothing sensible for a table's concepts to hang from.

The classifier judges each table on its own and returns `no_anchor_fits` for
non-financial ones, so a MIXED corpus is safe — the financial tables get mined
and the rest are skipped. Measured on a 4-doc smoke (3 SEC filings + 1 drug
label): 3 tables mined, 14 rejected, no clinical concepts minted. Watch the
`rejected (non-financial domain)` count in the `[table-mining] done:` line.

Why this is a separate flag: Phase 2 cannot add or correct ontology classes
(`register-documents` only attaches entities to classes that already exist), so
anything minted here is permanent until prune-expand is re-run. Without the
domain check an earlier build filed `Nausea` and `NonFatalStroke` as siblings of
`RevenueUSDM`.

Retrieval does NOT need this flag — StructuredTable artifacts reach Phase 2 from
`--tables` alone.

### `--structured-data DIR` — data files (CSV / TSV / JSON / JSONL / Parquet)
**Optional — off unless the user passes a folder.** Ask once: *"Do you also have
data files (CSV, TSV, JSON, Parquet) you want answerable with SQL? This is
optional; the build works without it."* If they say no, nothing below applies
and every later command is unchanged. Ask about this when the user has **data files** next to the documents, e.g. a
folder made by `source_documents/structured_download.py`,
`supplementary_download.py` or `hf_dataset.py pull` (snapshot layouts are
understood: the newest snapshot per dataset, `normalized/` files only). It is
separate from `--tables`, which is about tables INSIDE PDFs.

What it does, after Stage 4: one `table_profile` LLM call per table (column
profile + 20 sample rows, never the whole file) writes the table's metadata —
table/column descriptions, metrics, filters, Postgres SQL queries — plus one
`table_lookups` call over all tables for shared keys (join queries stored in
both tables). Every statement is checked (one SELECT, own table only, real
columns); a failing one gets one repair call, then is dropped and logged.
Concepts behind columns/metrics/filters become ontology classes (parents
default to Metric / Measure / Dimension / TimePeriod).

- **Models:** `table_profile` on gpt-6.2-sol in the OpenAI presets
  (claude-sonnet-5-5 at high effort in Anthropic mode, the 27B in DeepInfra
  mode); `table_lookups` on gpt-6.1-terra (claude-haiku-5-5; the dedicated 27B
  in DeepInfra mode -- every DeepInfra table-creation task needs the GPU up). (Anthropic mode's
  Stage-2 `class_proposal` runs on Opus 5.5 high, ~$0.40 per class-proposal
  chunk — see "Class-proposal chunk size" below; for a
  cheaper build offer Haiku 5.5 medium — see the choose-llm-mode skill,
  "Anthropic budget option".)
- **Cost (measured 2026-11, whole table pipeline: profile here + refine and
  verify at load):** 5 tables ≈ $1.10 / 10 min on gpt-6.2-sol; 7 tables ≈
  $3.20 / 44 min in Anthropic mode. Roughly $0.20–0.45 per table, more for very
  wide tables (profiled in column batches). Profiling alone is the smaller part.
- **Cache:** keyed on the file's bytes, not the model. Results land in the run
  folder (`structured/<table>.metadata.json`) and the user cache, so a re-run —
  and `extract-entities --structured-data` later — makes **zero** profiling
  calls. `--refresh-table-metadata` forces a re-profile (hand-edited entries
  are still kept).
- **Smoke-test first:** add `--structured-limit 2` (first N tables
  alphabetically), check the two metadata files and the `table_class_added`
  audit records, then ask before the full folder.
- Flags: `--structured-data <DIR> [--structured-limit N] [--table-profile-concurrency N] [--refresh-table-metadata]`.
  Without `--structured-data` the run is unchanged.
- **If they pass a folder, the rest of the build changes — record it** so every
  later step (and a later session) adds the matching flags:
  ```
  uv run python scripts/build_state.py record structured-data dir="<DATA_DIR>" tables=<n>
  ```
  | Step | With a structured-data folder |
  |---|---|
  | Step 2c sizing | `tpm_check.py "<DOCS>" --structured` (sizes `table_profile` and the selector's ~100k-token prompts in `evaluation`) |
  | Step 3 launch (here) | append `--structured-data "<DATA_DIR>"` (+ `--table-profile-concurrency <N>`) |
  | ingest-corpus Step 3 / 3b | `extract-entities ... --structured-data "<DATA_DIR>"`, or `--structured-only` on its own |
  | queries and evals | `query` / `conversation turn` / `evaluate-queries` / `eval-questions` with `--use-structured-data` |
  | deploy | `qa.use_structured_data: true` in `config/config.example.yaml`, or the deployed app never reads the tables |

## Step 2b — Class descriptions (nothing to run)
prune-expand, expand-only, expand and build shorten long class descriptions before
Stage 1 by themselves, in every LLM mode. Do NOT run `summarize-descriptions` as a
separate step. Results are saved per class and model, so a second run from the same
merge does not pay again, and the input folder is not changed. Measured on a
757-class merge: $0.025, 78% fewer description tokens, prune-expand $1.79 -> $1.44.
Only if the user wants the full descriptions in the prompts, pass
`--no-summarize-descriptions`.

## Step 2c — MANDATORY GATE: size the run against THIS machine

> **prune-expand is exempt from the DB pool limit** -- it never touches the
> database, so its concurrency is bounded only by TPM/RPM and memory. The pool
> matters for the Phase-2 steps in **ingest-corpus**, and there it bounds the
> POOL SIZE (Supabase session mode: 15 clients per project), not the worker
> count of `entity_extraction` / `artifact_generation` -- those hold no
> connection while waiting on the LLM, so their concurrency follows TPM/RPM.
> Only `evaluation` is still capped to the pool.

```
uv run python scripts/tpm_check.py "<DOCS>"
```

> **DeepInfra mode:** a dedicated deployment has no TPM/RPM, so `tpm_check.py`
> does not size it. Run `uv run python scripts/deepinfra_sizing.py "<DOCS>"` instead
> and show the preferred configurations — **4x B200, 4x H200 (each as two
> 2-GPU instances), then 2x B200, 2x H200, 2x H100** — with their rates and
> estimates. With the user's approval of those rates (plus the Modal fallback,
> 2x H200 ~$9.98/h), `uv run --with "modal>=1.0" python scripts/gpu_provision.py up
> --from-sizing .build/sizing.json --apply-concurrency --yes` rents the first
> DeepInfra option that has capacity -- or hosts the same model on Modal when
> DeepInfra refuses deployments (503 "temporarily disabled" / no capacity) -- and writes THAT configuration's concurrency, sized
> from its GPU memory and this machine's memory (class_proposal 192 on 4x B200,
> 48 on 2x H200 — prune-expand ran ~1 h at the old 12 because only ~9 requests
> were in flight). DeepSeek-V4.1-Flash stays serverless.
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
> Prune-expand must not start
> until the deployment is `running` and `DEEPINFRA_FLASH_MODEL` points at it.
> Keep the GPU for ingest-corpus if it follows immediately; otherwise delete it
> when prune-expand ends. Full order: **choose-llm-mode** skill, "DeepInfra mode".

If a PREVIOUS run already produced a selection.json for this corpus, point
this at it so the numbers describe the subset rather than the whole corpus:
```
uv run python scripts/tpm_check.py "<DOCS>" --selection "<SEL_DIR>/selection.json"
```
One command answers three questions: provider rate limits, how much RAM this
box actually has free, and how the corpus divides into batches. It prints a
concrete suggestion for each knob. **Report what it says and propose values --
do not silently apply them.**

**This is a REQUIRED step, not optional.** Run it, read the output back to the
user, and propose a full settings block before launching. The tool reads free
memory, swap, the provider's own rate-limit headers, and the corpus shape. If
**build-app** step 2b already sized the run (tracker step `sizing`), still show
the table, but only re-propose if the LLM mode or the account tier changed.

**What it reads from the provider:** the account's real limits, not a guess,
for every model `config/models.yaml` routes to -- OpenAI and Groq
`x-ratelimit-limit-tokens` (**TPM**) + `-requests` (**RPM**; Groq's is per day,
so it is ignored), Anthropic's separate input/output token limits + requests.
Each row of the output is one knob with **now**, **suggest**, and the
**binding task**: a stage is sized by the tightest model among the tasks it
runs, and within a model by whichever of TPM / RPM runs out first. Each call is
sized on the task's TYPICAL reply (measured on the GPT-6 and Claude 5.5 runs),
not its `max_tokens` ceiling — Claude 5.5 tasks carry 64,000 because thinking
counts against it, and sizing on that suggested 1–3 workers for every
Anthropic stage. Large-reply tasks (`class_proposal`, `match_dedup`,
`table_profile`, `table_refine`; ~10k+ tokens each) are additionally capped at
16, because many large calls at once throttle even with TPM to spare (measured
on gpt-4.1). Pass `--structured` when the user gave a structured-data folder:
`evaluation` then also accounts for the table selector's ~100k-token prompts.
Cost is one tiny probe per model.

**Writing the choice:** once the user picks, apply it with
`uv run python scripts/tpm_check.py --apply` (every suggestion — the rate-limit
stages AND the memory-sized `table_extraction` + `table_page_vision`) or
`--set <stage>=N` (repeatable, their own values; `--set` wins over `--apply`). It edits only the
`concurrency:` block and keeps every comment. Never `--apply` without their
go-ahead. Per-run flags below still override config for a single run.

**Build memory (every mode):** with a corpus argument, `tpm_check.py` (and
`deepinfra_sizing.py`) print `Build memory (this machine): projected peak ~N MB
... FITS / TIGHT / DOES NOT FIT` — the peak of Stage 4 + the OWL export for THIS
corpus against the RAM of the machine the skills are running on. Always read it
out. TIGHT: ask the user to close other apps before the run. DOES NOT FIT:
**stop and ask** — a machine with the printed GB free, or a subset first
(`--select-subset` / `--limit`). It is an upper bound (class vocabularies
saturate), but on a swapless box exceeding RAM is a hard kill mid-run.

**Platform:** the rate-limit half is a plain HTTPS call, so it behaves
identically on Linux, macOS and Windows. Only the *memory* half is
OS-specific -- `/proc/meminfo`, `vm_stat`+`sysctl`, and `GlobalMemoryStatusEx`
respectively, all built in. If a stage's advice is missing, it is memory
detection that failed, never the limits; use the fallback table below and keep
the rate-limit numbers as printed.

Knobs, grouped by what actually constrains them:

| Group | Knobs | Constraint | Shipped |
|---|---|---|---|
| **Memory** | `concurrency.table_extraction`, `concurrency.table_page_vision` | ~152 MB per PDF subprocess + ~5 MB per page-vision call in flight | 1, 1 |
| **DB connection pool** | `database.pool_size` + `max_overflow` (and `evaluation` concurrency) | Supabase session mode caps the PROJECT at 15 clients | 10 + 2 |
| **Memory (cheap) + caps concurrency** | `chunking.streaming_batch_size` | ~50 MB at 16 docs | 8 |
| **Rate limit of the stage's tightest model** | `summarization`, `chunk_classification`, `table_mining`, `entity_extraction` (incl. the big-model orphan check), `artifact_generation` (incl. Insight and the gpt-5.4 / Sonnet 5.5 rollup) | measured ~3% of a 10M-TPM tier at 32 | 32 |
| **Rate limit + large-reply cap (16)** | `class_proposal`, `dedup` | measured **6.2% of a 2M-TPM tier at 4** (gpt-4.1) | 4 |
| **Rate limit + large-reply cap (16)**, only with `--structured-data` | `table_profile` | one call per table (wide tables: several) | 4 |

Per-run flags on prune-expand/build (each falls back to its config key):
```
--summarization-concurrency N   --classification-concurrency N   (Stage 1)
--proposal-concurrency N        (Stage 2)   --dedup-concurrency N
--table-mining-concurrency N    --expansion-concurrency N        (legacy: both stages)
```

**Stage 1 and Stage 2 are separate on purpose.** They shared one semaphore,
which pinned `chunk_classification` (gpt-4.1-mini, 10M tier) to
`class_proposal`'s safe value (gpt-4.1 @ 32k, 2M tier). Measured cost: 197
chunks took ~8 minutes where ~1 would do. Never propose raising them together.

**Cost concentration, from a measured 30-doc run ($25.71 total):**
`class_proposal` **65%**, `dedup` **22%** — so the big-model group is 87% of
prune-expand spend. Raising it saves the most TIME but changes no cost.

Three knobs, three different constraints:

| Knob | Bound by | Default | Notes |
|---|---|---|---|
| `concurrency.table_extraction` | **MEMORY** | 1 | Each PDF = one subprocess, ~152 MB measured. Serial extraction is often the LONG POLE: 18 PDFs at 1 is ~100 min. |
| `concurrency.table_page_vision` | **MEMORY** | 1 | Whole-page vision calls in flight INSIDE one PDF (~60-250 s each on serverless Qwen3-VL-235B, 3-12 min on a slow day; 750 s timeout, 1 retry -- in DeepInfra mode host the 235B instead -- 2x B200, then 4x H200, then 4x H100, 24 pages in flight; see choose-llm-mode; it does NOT fit 2x H200). `tpm_check.py` sizes it together with `table_extraction` (worker = 200 + 5 x pages MB); output is identical at any value. |
| `chunking.streaming_batch_size` | memory (cheap) | 8 | Holds N documents' text (~50 MB at 16). Also CAPS effective concurrency. |
| `concurrency.summarization` | **RATE LIMIT** | 32 | Measured ~0.5% of a 10M TPM tier; rarely the constraint on tier 3+. |

### Present it as a CHOICE, with the downside stated

Do not hand over a single number. Lay out the options, say what each buys AND
costs, then **ask which they want** -- and make clear they can name their own.

| | Conservative | Recommended | Aggressive |
|---|---|---|---|
| mini stages | 8 | 32-64 | up to 125 |
| `class_proposal` | 4 | **12** | 16 |
| `dedup` | 4 | **8** | 8 |
| `table_extraction` / `table_page_vision` | 1 / 1 | tpm_check's memory suggestion | same, memory-capped |
| Buys | safest on any tier | ~2-4x less wall time | marginal over recommended |
| Costs | hours of waiting | ~2% more spend | 429 risk on tier 1-2 |

**Every number above is a starting point from `tpm_check.py`, not a rule. If
the user wants something different -- higher, lower, or "just use the defaults"
-- do that.** Their machine, their bill, their deadline.

State all four effects, because users reliably guess wrong about at least one:

1. **Concurrency buys SPEED, not savings.** The same tokens are sent either
   way. This is the most common misconception -- a tuning knob that does not
   reduce the bill is counter-intuitive.
2. **It costs slightly MORE** -- about 2% -- because a higher value lowers the
   prompt-cache hit rate (measured 69% -> 49% going 4 -> 32).
3. **Too high on the large-reply stages (`class_proposal`, `dedup`,
   `table_profile`) risks 429s**, which cost time in backoff rather than
   failing outright. 12/8 measured clean; treat 16 as the ceiling and raise
   incrementally.
4. **Too high on `table_extraction` / `table_page_vision` risks a HARD KILL**, not
   a slowdown, on a swapless box. These are the only knobs where being wrong
   loses the run, which is why both come from measured free memory, never a
   rule of thumb.

### When THEIR LIMITS are the binding constraint

If `tpm_check.py` reports a low tier (roughly: the `class_proposal` model under
~800k TPM — or, on Anthropic, under ~100k output tokens per minute — or RPM in
the hundreds), say so explicitly rather than just proposing small numbers:

> *"Your gpt-6.1-terra limit is 200k TPM, which caps `class_proposal` around 4 no
> matter what else we change -- Stage 2 will take roughly N hours. That is an
> account limit, not a setting. You can request a higher usage tier at
> platform.openai.com → Settings → Limits; tiers rise with cumulative spend and
> account age. Want to run at 4 now, or wait for an increase?"*

Offer this whenever the rate limit -- not memory, and not the corpus size --
is what is holding the number down. The user cannot act on a constraint nobody
named.

Say it plainly, e.g.
> *"You have 2.0 GB free and no swap. Table extraction is set to 1 PDF at a
> time — with 18 PDFs that's ~100 minutes, and it's the biggest single cost.
> Your memory supports 7 in parallel, cutting it to ~15 minutes. Batch size 8
> is also capping your concurrency at ~19 of 32, so I'd raise that to 16-32.
> **None of this reduces the bill** — same tokens, less waiting."*

**If `tpm_check.py` cannot read memory** (it prints "skipping memory-based
advice" on an unrecognised platform), fall back to the OS's own command --
and note that these are NOT interchangeable:

| OS | Command | Gotcha |
|---|---|---|
| Linux | `free -m` | "available", not "free" |
| macOS | `vm_stat` + `sysctl -n hw.memsize` | **Do NOT use "Pages free" alone** -- macOS parks most RAM in `inactive` (evictable), so free-only under-reports several-fold. Add free + inactive + speculative, times the page size from the header. |
| Windows | `powershell -c "Get-CimInstance Win32_OperatingSystem \| Select FreePhysicalMemory,TotalVisibleMemorySize"` | values are in KB |

`free -m` does not exist on macOS, so never issue it unconditionally.

**Memory rules:**
- If free RAM is under ~1.2 GB, say so and suggest closing other applications
  (an IDE easily holds 1.5+ GB) before a long paid run.
- On a **swapless** box (the tool reports this) an over-commit is a HARD KILL
  mid-run, not a slowdown. Prefer under-shooting.
- `concurrency.table_extraction` exists precisely because the in-process
  extractor OOMed partway through a corpus; 1 is a deliberate safe default, not
  an oversight. Raise it only against measured free memory.
- `concurrency.table_page_vision` shares that memory budget: the tool fits
  `workers x (200 + 5 x pages) MB` into free RAM minus the 600 MB reserve,
  preferring 8 pages per worker. It is what shortens ONE long statement-heavy
  PDF (dozens of ~60-250 s vision pages); `table_extraction` only helps across
  PDFs. Results are identical at any value.

## Step 2d — Selection preview (ONLY if they chose the subset in Step 1e)

(A subset usually means **expand-only** — Step 1f scenario 3; if so, use `expand-only` in place of `prune-expand` in the commands below.)
**This is a paid, long-running step, so it takes the Step 2c concurrency
values.** The preview summarizes the ENTIRE corpus (clustering needs an
embedding of every document), so on a cold cache it is the longest single
stage of the whole build -- running it at unexamined defaults is exactly the
mistake Step 2c exists to prevent.

**Launch it DETACHED**, for the same reason Step 3 is detached: on a cold
cache this runs for hours, and a foreground run dies with the session. Pick a
fresh `RUN_ID` (e.g. `select_<date+time>`):
```
uv run python scripts/run_detached.py <RUN_ID> uv run python -m backend.app.cli prune-expand --input "<MERGE_DIR>" --documents "<DOCS>" --output-dir output_ontologies --select-subset --summarization-concurrency <N> --selection-concurrency <N>
```
Monitor it exactly like Step 4: `uv run python scripts/job_status.py <RUN_ID> 40`.
Watch for `[select] labelling on ... compression on ...` (confirms which models
it resolved) and `[select] profiled batch N/M`. Do not block the session on it.

Only when the summary cache is already warm for this corpus — a prior
`--select-subset` or `register-documents` over the same documents — is it short
enough to run in the foreground without the harness.

Without `--yes` this **stops after selecting** — it writes `selection.json`
into a fresh version folder and prints a summary. Note the folder path it
prints; call it `SEL_DIR`.

**Tell the user what the preview itself costs, BEFORE launching it.** Clustering
needs an embedding of every document, so the preview summarizes the WHOLE
corpus even though the ontology will only use a subset:
- **Warm summary cache** (a prior run over these docs): cents — labelling +
  embeddings only. Measured $0.01 on 10 documents.
- **Cold cache**: full summarization of every document. Roughly **$0.03 per
  12k-token window** — about **$14 for a 5M-token corpus**, and hours of wall
  time. Run `scripts/tpm_check.py "<DOCS>"` first if you need the window count.

That spend is not wasted — the summaries land in the shared
`~/.cache/.../eval_summaries/` cache that `register-documents` later reads for
free — but it is real money up front, and on a big cold corpus it dwarfs the
selection itself. Say so plainly rather than calling the preview cheap.

Report back to the user, from the printed summary:
- how many documents were selected out of how many, and the reduction ratio
- the **document types** table — every row must show `selected >= 1`
- the `selected because:` breakdown (cluster-representative / type-coverage /
  outlier) — this says which rule is actually doing the work
- the projected cost vs. the full corpus

**Always relay the `clustering:` line, including the verdict.** It reads e.g.
`silhouette 0.110 at k=17 -- WEAK (groups overlap heavily; cluster picks are
soft)`. Text embeddings score far lower than textbook silhouette bands, so a
WEAK verdict is common and is NOT a failure — but the user needs to know it,
because it changes which knob is worth turning:

| Verdict | What it means for the subset |
|---|---|
| `strong` / `moderate` | Clustering found real groups; the cluster representatives are meaningful and k is a defensible choice. |
| `weak` / `negligible` | Documents overlap heavily; **k is a soft pick and `--selection-k-max` will barely move anything**. Coverage is really coming from the type and outlier rules. |

When the verdict is weak or negligible, say so plainly and **offer to keep more
outliers**, since that is the lever that still works:
> "Clustering is weak on this corpus (silhouette 0.11), so the cluster count is
> a soft choice — most of the subset comes from the type-coverage rule. If you
> want more of the unusual documents kept, I can lower `--outlier-sigma` from
> 2.0 to ~1.0 and re-run the selection; it's cached, so it costs nothing."

Then **ask whether to proceed**. Do not add `--yes` on your own judgement.

If they want a different sample, re-run with:
- `--outlier-sigma F` — **lower keeps more outliers** (default 2.0; ~1.0 is a
  reasonable first step). The most effective knob when clustering is weak.
- `--selection-k-max N` — raises the ceiling on the k sweep. **Often inert**:
  it is additionally capped at `2*sqrt(n_docs)`, and if the elbow already chose
  a k well below the ceiling, raising it changes little. Check the reported k
  against the ceiling before suggesting this.

Re-running is free: per-document vectors and labels are cached under
`~/.cache/.../corpus_profiles/`, keyed on the document text.

Once they approve the sample, record it (substitute the numbers from the
report; this is history only — it never becomes the tracker's "suggested next"):
```
uv run python scripts/build_state.py record select-corpus docs=<n> selected=<n> types=<n> clusters=<k>
```

> Sanity-check the types yourself before recommending approval. If a corpus you
> know to be a mix of, say, filings and drug labels comes back as one type, the
> labelling has failed and the subset is not trustworthy — say so rather than
> approving it.

## Step 3 — Launch prune-expand (or expand-only) DETACHED

**Use the subcommand chosen in Step 1f.** For expand-only, replace
`prune-expand` with `expand-only` in the commands below (Step 2d's preview too);
its folder is `v<TS>-expand-only/` and `scripts/pe_report.py` finds either.

**Source-class equivalence** runs by default in both (cents; judge decisions are
disk-cached). To preview it first: same command plus
`--source-class-relations-report` (stops after writing
`source_class_relations.json`). Show the user the equivalence groups + primaries
before the paid run if the merge has several domain ontologies.

> **STOP if Step 2c has not run in this session.** Go back and run it. This step
> spends real money for hours; launching at unexamined defaults is how a 1.6M-token
> corpus took 4 hours instead of 25 minutes. The numbers below come FROM Step 2c —
> do not invent them, and do not silently fall back to config defaults.

Choose a fresh, unique `RUN_ID` (e.g. `prune_expand_<date+time>`). Launch it detached
via the harness as a **single-line command** (works in any shell). Append `--tables`
only if the user opted in, `--table-mining` only if they opted in AND the corpus is
financial, and `--no-table-vision` to skip vision. Append `--structured-data
"<DATA_DIR>"` (and `--table-profile-concurrency <N>` from Step 2c) only if they
gave a structured-data folder — smoke it first with `--structured-limit 2`.

If they approved a subset in Step 2d, append `--use-selection
"<SEL_DIR>/selection.json"`, the file from the preview they approved. **Only add
it after they have seen the preview and said go** — it commits to the multi-hour,
$20+ ontology build. The run uses exactly the documents in that file and never
selects again. It stops if one of them changed or is missing: then preview again.

**Carry the Step 2c values through as flags.** All six exist; substitute the numbers
the user agreed to and drop any you are leaving at config default:
```
uv run python scripts/run_detached.py <RUN_ID> uv run python -m backend.app.cli prune-expand --input "<MERGE_DIR>" --documents "<DOCS>" --output-dir output_ontologies --summarization-concurrency <N> --classification-concurrency <N> --proposal-concurrency <N> --dedup-concurrency <N> --table-mining-concurrency <N>
```
`--expansion-concurrency` is the legacy flag that sets Stage 1 AND Stage 2 together;
prefer the separate `--classification-concurrency` / `--proposal-concurrency`, because
tying them pins cheap mini-model work to the big model's safe value.
The harness runs this command **unchanged**, so the two-tier table cache
(`output_ontologies/.../tables/` + `~/.cache/.../tables/`) and the evaluated-
summary cache (`~/.cache/.../eval_summaries/`) work exactly as before. A re-run
after a crash reuses everything already computed — it does not re-pay.
The table cache key includes the two table-vision models (`table_extract_vision`,
`table_extract_page_vision` in models.yaml): switching either one, or switching
LLM mode, re-extracts every PDF's tables once at the new model's cost. So did
the 2026-10-25 update that added the models to the key. Tell the user before a
`--tables` run on a corpus whose tables were extracted with another model.

### Concurrency — check it before a multi-hour run, and tell the user
`prune-expand` takes **six separate flags**, one per stage, because the stages run
on different models with different rate limits:

```
--summarization-concurrency N     # evaluated summarizer      (mini, ~10M TPM)
--classification-concurrency N    # Stage 1 chunk_classification (mini, ~10M TPM)
--proposal-concurrency N          # Stage 2 class_proposal     (big model: gpt-6.1-terra / Opus 5.5)
--dedup-concurrency N             # Stage 3 match_dedup        (big model: gpt-6.1-terra / Sonnet 5.5)
--table-profile-concurrency N     # --structured-data only: table_profile (gpt-6.2-sol / Sonnet 5.5)
--table-mining-concurrency N      # --tables --table-mining    (mini, ~10M TPM)
--expansion-concurrency N         # LEGACY: sets Stage 1 + 2 together
```

**`--proposal-concurrency` and `--dedup-concurrency` matter most.** Measured on a
30-doc run: `class_proposal` is 65% of spend and `match_dedup` 22%, and together
they were 60% of wall time. They are also the two capped by the big model's
tighter tier, so they are the numbers to get right. Measured (on gpt-4.1) at 12 and 8 respectively:
zero 429s, Stage 2 fell from an estimated ~29 min to **9m 03s**.

Each falls back to its config key when unset. Append them to the detached
command above when the user wants a per-run value; otherwise edit
`config/config.yaml`. The run prints what it resolved — quote it back:

```
[llm] concurrency: stage1(classify)=64 stage2(propose)=12
[table-mining] concurrency = 64
[stage3] dedup concurrency = 8
```

### Class-proposal chunk size (`expansion.proposal_chunk_tokens`, default 4000)

Stage 1 and Stage 2 run once per **class-proposal chunk**. Every Stage-2 call
carries a fixed ~30k-token load (instructions + ontology slice) and its reply is
about the same size whatever the chunk, so the chunk count drives the cost.
prune-expand re-cuts the cached summaries at this size; register-documents keeps
its own 1,200-token pieces (`summarization.summary_chunk_max_tokens`) for
retrieval, and both read ONE summary cache entry, so changing either never
re-summarizes. A piece never spans two summary windows, so very large values
stop helping once a window's summary fits in one piece.

Measured 2026-11-26 (Opus 5.5 high, 6 docs, frozen 77-concept checklist):

| tokens | calls | Stage-2 $ | checklist | new classes | 80-doc calls |
|---|---|---|---|---|---|
| 1200 | 12 | $4.93 | 71.5 | 241 | 248 |
| 2400 | 8 | $3.32 | 69.0 | 193 | 140 |
| 4000 | 6 | $2.43 | 70.0 | 174 | 100 |

Fewer new classes, mostly secondary ones; the central topics were kept at every
size. Medium effort scored 5–7 points lower at every size. When sizing a run,
count calls at the configured chunk size (`deepinfra_sizing.py` scales its Stage
1–2 ratios automatically). After a smoke test, check `cost.json` for
`class_proposal` `finish=max_tokens`: bigger chunks can mean longer replies.
Reply caps: OpenAI presets 64,000 (gpt-6.1-terra allows 128k), Anthropic 64,000,
DeepInfra 32,768. **DeepInfra / Qwen mode may need the value lowered to 1200**:
the 27B produced runaway replies even on 1,200-token chunks. Unset the key to
restore the old cut.

**4000 is the default for OpenAI and Anthropic modes; a smaller value gives a
more granular class list.** Smaller chunks make the model list more fine-grained
concepts per piece of text, so the ontology gains more specific classes (along
with more one-off ones from incidental page text). Offer a smaller value (1200
or 2000) when the user wants finer-grained classes and accepts the extra cost.

Measured 2026-11-27, OpenAI mode (gpt-6.1-terra, 17 supply-chain docs, same
cached summaries, full build + 24-question eval), 1,200 vs 4,000:

| | 1,200 | 4,000 |
|---|---|---|
| class_proposal calls / cost | 61 / $3.63 | 22 / $1.77 |
| whole build: time / cost | 44 min / $8.99 | 30 min / $6.85 |
| new classes / classes in DB | 1,488 / 2,188 | 957 / 1,655 |
| entities / concepts | 331 / 242 | 356 / 234 |
| classes used by entities / by concepts | 48 / 136 | 51 / 106 |
| extracted relationships | 345 | 295 |
| entities / concepts per summary chunk | 11.8 / 5.7 | 11.7 / 5.3 |
| questions answered | 23/24 | 23/24 |

Same number of entities and concepts, fewer classes: the concepts spread over
about a fifth fewer classes and some types get coarser (e.g. oil companies typed
`Organization` instead of `OilAndGasCompany`; "fuel shortage" under `Shortage`
instead of `FuelShortage`). Of the ~740 classes only the 1,200 run proposed, 67
carried entities; the rest were unused, a mix of specific domain classes
(FlashMemory, NetworkChip, OilExportTerminal, SeaborneTrade) and page clutter
(Mattress, Balloon, WordGame). Anthropic (Opus 5.5, 36 docs) showed the same
pattern: 1,486 -> 1,048 new-class proposals. Run-to-run variation at a fixed
size was not measured, so part of the difference is noise.

| Knob | Drives | Model / limit | Sane value |
|---|---|---|---|
| `concurrency.summarization` | evaluated summarizer | mini, ~10M TPM | 32-64 (tier 3+), 8 (tier 1-2) |
| `concurrency.chunk_classification` | Stage 1 | mini, ~10M TPM | 32-64 (tier 3+), 8 (tier 1-2) |
| `concurrency.table_mining` | one call per table, `--tables --table-mining` only | mini, ~10M TPM | 32-64 (tier 3+), 8 (tier 1-2) |
| `concurrency.class_proposal` | Stage 2 | big model, ~10-15k-token replies | **12** measured safe (gpt-4.1); 16 is the ceiling |
| `concurrency.dedup` | Stage 3 batches | big model, ~10-15k-token replies | **8** measured safe (gpt-4.1) |
| `concurrency.table_profile` | one call per data table (`--structured-data` only) | gpt-6.2-sol / Sonnet 5.5 high | 4 shipped; tpm_check suggests up to 16 |
| `concurrency.table_extraction` | PDF subprocesses | **MEMORY**, not rate | ~1 per 200 MB free |
| `concurrency.table_page_vision` | page-vision calls per PDF | **MEMORY**, not rate | up to 8, ~5 MB each, sized with the line above |

**Measured on the 30-doc pharma corpus (2026-08-13), 64 mini / 12 proposal /
8 dedup, zero 429s:**

| Stage | Wall | Share |
|---|---|---|
| stage2-propose | 9m 03s | 32.8% |
| stage3-dedup | 7m 31s | 27.3% |
| stage4-apply | 5m 10s | 18.7% |
| summarize | 1m 55s | 7.0% |
| stage1-classify | 1m 40s | 6.1% |
| table-extract | 1m 05s | 4.0% |

Two lessons from that table. **`stage4-apply` is the third-largest stage and has
no concurrency flag at all** — concept-grouping plus the classification audit —
so never promise a speedup proportional to the knobs you are turning. And
raising the mini stages from 32 to 64 bought only ~15% on summarization, because
a 30-doc corpus has just 77 windows: **concurrency above the number of work
items does nothing.** Always check the corpus plan `tpm_check.py` prints.

**Before launching, run the planner and TALK THE USER THROUGH IT:**
```
uv run python scripts/tpm_check.py "<DOCS>"
```
Passing the corpus makes it size `chunking.streaming_batch_size` as well as
concurrency, because **the two interact and batch size usually wins.**

### Explain both knobs before proposing numbers
Users reasonably assume "concurrency" is the speed dial. It is only half of it:

- **`chunking.streaming_batch_size` (default 8) = how many DOCUMENTS are loaded
  and summarized at a time.** Batches are a hard barrier: `pipeline_llm` awaits
  each one fully before loading the next.
- **`concurrency.summarization` (default 32) = how many LLM calls may be in
  flight.** But only the CURRENT batch's windows exist, so:

      effective concurrency = min(concurrency, windows in this batch)
      windows per batch     ≈ streaming_batch_size × ~2.5 windows/doc

  At batch 8 that is ~19-20 windows, so **a concurrency above ~20 is idle** --
  raising it alone changes nothing. Measured on a 30-doc corpus: 13 of 32 slots
  sat unused.

Say this in plain terms, e.g.
> *"Two settings drive the time. `streaming_batch_size` is how many documents
> are worked on at once (currently 8); `concurrency` is how many LLM calls run
> in parallel (currently 32). Because only the current batch's work exists, the
> batch size is capping you at ~19 parallel calls — 13 of the 32 are idle.
> Raising batch size to 16 unlocks the concurrency you already have. It costs
> ~50 MB of memory and **does not change the bill** — same tokens, less waiting."*

**Keep 8 and 32 as the shipped defaults.** They are safe on a small-RAM box and
on low provider tiers. RECOMMEND changes; do not apply them unprompted. Both are
per-run overridable (`--summarization-concurrency`); `streaming_batch_size` is
config-only, so an edit to `config/config.yaml` is needed for that one.

Also flag the barrier effect when the corpus has outliers: a batch runs at the
speed of its slowest document, so one 60k-token doc holds up its whole batch.

It reads OpenAI's own rate-limit headers and suggests a concurrency per stage.
Then say what you found and propose raising it, e.g.
> *"Your gpt-6-luna limit is 180M TPM; summarization is set to 32, using well
> under 1%. I can take it to 64-125 and cut wall time roughly proportionally.
> **It won't cost less** — same tokens either way — it just finishes sooner."*

Always state that concurrency buys **SPEED, not savings**. Users assume a
tuning knob saves money; this one doesn't (it's ~2% *more*, from a slightly
lower prompt-cache hit rate — measured 69% → 49% at 4 → 32).

Measured at concurrency 32: **~0.5% sustained TPM** and **zero** burst pressure
on the token bucket. On tier 3+ the provider limit is not the constraint.

Do **not** raise `expansion.max_concurrent_llm_calls` to match — it drives the
big model's large replies on a tighter tier, where concurrent large calls
throttle and time out.

Also relevant to throughput: `chunking.streaming_batch_size` (default 8) is a
hard barrier — documents process in batches and batch N+1 cannot start until N
fully drains. Raising it trades memory for fewer stalls; keep it low on small-RAM
boxes.

## Step 4 — Monitor (re-attach any time, even after a session death)
```bash
uv run python scripts/job_status.py <RUN_ID> 40      # state + last 40 log lines
```
Watch for:
- **`[preflight] WARNING: ... does not look like language`** — a garbled/
  unreadable PDF (broken font encoding). This fires **before** any paid table
  work. Surface it loudly and recommend the user re-source/OCR or remove that
  file; every downstream stage pays to process noise otherwise.
- **`[evaluated-summary] ... window X/Y`** — live summarization progress.
- **`HALT: cost cap ... reached`** — the `--max-cost-usd` cap tripped.
- **state = DIED** — killed/crashed before finishing; inspect the log tail, fix,
  and re-launch with a fresh RUN_ID (caches make the re-run cheap).

Do not block the session waiting. Check back periodically; the job runs
regardless of whether Claude is alive.

## Step 5 — Confirm completion + report
Run this — it checks the success sentinels (`stats/manifest/cost.json`, written only
on success), prints the cost, records `prune-expand`, and **prints the folder on its
last line** (read it from the output as `PE_DIR`):
```
uv run python scripts/pe_report.py
```
If it reports NOT complete, the run is still going or DIED — check Step 4's
`job_status.py` and the log tail before re-launching (caches make a re-run cheap).

prune-expand prints an `ONTOLOGY COUNTS` block at its end; to print it again for
any version folder (no database needed):
```
uv run python -m backend.app.cli graph-stats --no-db --ontology <PE_DIR>
```

**Ontology evaluation (always run it, then report it).** An LLM judge
(task `eval_definition_judge`: `gpt-6-luna` in the OpenAI presets,
`claude-haiku-5-5` in Anthropic mode, DeepSeek-V4.1-Flash serverless in DeepInfra
mode) says yes/no for every class
definition in the new ontology. Classes with no definition are counted, not
sent. Cheap (~1 call per 20 classes; ~5,000 classes cost about $0.08):
```
uv run python -m backend.app.cli eval-ontology <PE_DIR>
```
Smoke-test a big ontology first with `--limit 60`. It prints Yes / judged and
Yes / all for all classes, concept vs other classes, and new (minted by this
run) vs source classes, and saves every verdict with its one-line reason to
`.build/evals/ontology/<PE_DIR name>/definitions-<time>.jsonl` (gitignored) for
the user to review. **LangSmith (optional -- only needed if the user wants the
report saved there):** when `LANGSMITH_API_KEY` is in `.env` and `langsmith.user`
is set in `config/config.yaml`, the report uploads by itself to the
`graphrag-corpus-evals` tracing project (the output ends with a
`[langsmith] project ...` line; check with
`uv run python scripts/check_env.py --optional LANGSMITH_API_KEY --config langsmith.user`,
which never prints the key). If not set, do not block: say "LangSmith: not
configured, nothing uploaded"; the user adds the key to `.env` themselves if they
want it (never in the chat).

**With `--structured-data`:** also report the `[structured] N table(s): N
profiled, N from cache, N failed; N new class(es); N lookup(s)` line, any
`[structured] WARN` lines, and where the metadata landed (`<PE_DIR>/structured/`),
and make sure the `structured-data` record from Step 2 exists
(`uv run python scripts/build_state.py show`). Tell the user the tables are
loaded later, in **ingest-corpus** Step 3b.

Report: version-folder path, total cost, any preflight warnings, the ontology
evaluation's Yes / judged and Yes / all (all, concept classes, new classes),
the number with no definition and where the log is, that a re-run
would hit caches, and **always the ontology counts: classes created (and the
total before/after), instances created (net), and concept classes created** --
the classes under `extraction.concept_class_roots` that the concept-pass menu and
concept seeding use. A run that created 0 concept classes has an empty concept
layer; say so. Hand the prune-expand folder path to the orchestrator — the
ontology import into the DB is the first step of the **ingest-corpus** skill
(`db-init --input <prune-expand-folder>`).

## Notes
- prune-expand `--input` also accepts any prior version folder containing
  `merged.json`, so you can iterate without re-merging.
- Ontology sourcing is handled by `source_ontologies/fetch_ontology.py` (a small
  registry). FIBO downloads for real, with the copy in the repo as a fallback. OCRe
  and OntoCAPE are not in the repo: see Step 1 for OCRe; the user supplies OntoCAPE
  (RWTH form). Files land in `source_ontologies/downloaded/<domain>/` (gitignored).
  Never put OCRe, or anything built from it, into a published artifact.
