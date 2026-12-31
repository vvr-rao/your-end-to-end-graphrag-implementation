---
name: run-ingestion
description: Build or update the knowledge graph from the user's documents and data tables, through the INGESTION engine (`ingest start`, the same runs as the browser's New run). Asks GUIDED's questions, shows the plan and estimate and waits for the user's yes, starts the run, relays every review (ontology, table metadata, test run, GPU rental) and approves only when the user says so, opens the ontology in Protégé on request, reports progress and costs, and prepares a publish to the server. Use when the user wants to build, ingest, load documents, run prune-expand or expand-only, or asks "what's the status of my run / where were we".
---

# Run an ingestion (Claude Code over the engine)

Everything goes through `ingest` commands of the INGESTION engine. **Never call a
stage script or a pipeline command (`prune-expand`, `register-documents`,
`extract-entities`, ...) directly**: the engine applies the spending limit, the
GPU rules, every review gate and publishing, and a run started here shows in the
browser (and the reverse). The engine uses the model preset and Settings saved in
the browser; if none is chosen yet, follow the **setup** skill first.

## How to run the commands

Pick the form once per session and use it for every command below:

1. **The stack is up** (`docker compose ps --services --status running` lists
   `ingestion`): `docker compose exec ingestion ingest <command>`. Long commands
   take `--detach`.
2. **Docker, but the stack is down**: start it with `docker compose up -d` (a run
   needs the ingestion service: reviews are done in the browser, and `--detach`
   refuses inside `docker compose run`). Short commands also work as
   `docker compose run --rm ingestion ingest <command>`.
3. **No Docker on this machine** (the Chromebook): `uv run python -m backend.app.cli ingest <command>`,
   with this computer's folder paths.

Inside the containers the folders are `/data/documents` (the folder in
`YEGI_DOCUMENTS` in `.env`), `/data/tables` (`YEGI_TABLES`, or the documents
folder again when unset) and their subfolders. A test set is a `.json` file in one
of them. The examples below use form 1.

## Rules

- **The user's yes is the only yes.** Show the plan (`ingest plan`), then wait for
  the user to say yes in this conversation before `ingest start`. Approve a review
  only after the user says so. Claude Code then asks once more before it runs
  `ingest start`, `ingest resume` or `ingest approve` (this project's settings):
  that is the user's second yes, not a step to skip. Never add `--yes` (it is
  denied); `--detach` is how a run goes on in the background.
- **Spending limit:** every run needs `--max-cost-usd` (ask for it; suggest the
  plan's "lowest limit that works" when it shows one). Never `--no-cost-limit`
  unless the user asks for no limit in so many words.
- **Paid commands:** `ingest start`, `ingest resume` and `ingest approve`. Say the
  plan's estimate before starting. Free: `ingest plan`, `ingest status`,
  `ingest keys` (the providers' model lists only) and the other commands here.
- **Keys** stay in `.env`; never ask for one in chat and never print one.
- Relay the engine's own words; do not reword a refusal into something softer.

## Step 1 — Is a run already going?

```
docker compose exec ingestion ingest status
```
It lists the newest runs. If one is unfinished (running, paused, awaiting user,
stopped, failed), ask whether to continue that one (Step 5) before starting another:
the engine refuses a second run while one is unfinished.

## Step 2 — CHOOSE FOR ME or GUIDED

Open with this question, CHOOSE FOR ME first:

> **Shall I choose the settings for you (CHOOSE FOR ME), or go through the
> questions (GUIDED)?** CHOOSE FOR ME is recommended for most users: the engine
> decides each choice by its rules and the plan says why.

**CHOOSE FOR ME** (`--choose-for-me`): ask only for
- the **folders**: documents (`--documents <folder>`) and/or data tables
  (`--structured-data <folder>`), and a test set if they have one
  (`--testset <file.json>`);
- the **spending limit** (`--max-cost-usd <usd>`; suggest the plan's "lowest limit
  that works" when it shows one).

**Financial documents:** offer the prebuilt Finance ontology (`--prebuilt finance` in
place of `--core-only`). It is used as it is: no ontology is built, no ontology cost
and no ontology review; the run goes straight to loading the documents. With
`--core-only` the engine suggests it by itself when a sample is clearly financial.

Then run the plan (Step 3) with `--choose-for-me --core-only` (or `--prebuilt finance`,
or their ontology file) and relay its **Choices** lines as they are: each choice with its value and
its reason ("rule: ..."), as the browser shows them. The user may change any of
them (add that choice's flag and plan again). The reviews and the publish still
wait for the user's yes: CHOOSE FOR ME decides settings, never an approval. The
run stops at every review, the test review included; the plan's "Reviews:" line
lists them. Only `--accept-ontologies`, if the user asks for it in so many words,
lets the ontology reviews pass without them (the plan and the run log say so).

**GUIDED**: ask the questions below in this order, one or two at a time, with the
trade-off of each choice. Each answer becomes a flag of `ingest start`.

1. **Documents** (`--documents <folder>`) and/or **data tables**
   (`--structured-data <folder>`): which folders. `.txt` files in the tables folder
   are documents unless the user says to read them as tables (`--tables-txt`).
2. **Ontology** — one of: their own file(s) merged with the core ontologies
   (`--ontology <file>`, repeatable), the core ontologies only (`--core-only`), a
   prebuilt ontology (`--prebuilt finance`, for financial documents), a
   folder they already reviewed (`--ontology-folder <folder>`), or the ontology
   already in the graph, unchanged (`--current-ontology`).
3. **What happens to the ontology** (`--ontology-mode keep|expand-only|prune-expand`):

   | | What happens to source-ontology classes the corpus never mentions | Result |
   |---|---|---|
   | **prune-expand** | Dropped (everything outside the matched classes' IS-A hierarchy, relationship partners and protected prefixes). | Smaller, corpus-shaped ontology. |
   | **expand-only** | **Kept.** Nothing from the source ontology is removed; new classes are added. | Full source ontology + corpus additions. Larger graph. |
   | **keep** | Kept, and no new classes either. | The ontology as it is. |

   **Recommend expand-only in these three scenarios** (say which one applies):
   1. **A very small corpus** (5 documents or fewer: the engine's rule) — prune
      would throw away most of the ontology on thin evidence.
   2. **The user trusts the source ontology and wants to retain it** — a curated
      standard or their own ontology they want intact.
   3. **They choose the representative subset** (next question) — pruning on a
      sample would drop classes the other documents need (prune-expand on a
      subset needs `--confirm-prune-from-subset`).

   Otherwise recommend **prune-expand**. Ask and confirm; never pick silently.

   **With a prebuilt ontology** there are only two answers: **use it as it is**
   (`keep`, recommended: no ontology cost, no ontology review) or **expand it with
   their documents** (`expand-only`, paid). It is never pruned. With `keep`, skip
   question 4.
4. **Which documents shape the ontology** (`--corpus full|subset`; every document is
   loaded either way):

   | | What it does | Buys | Costs |
   |---|---|---|---|
   | **Full corpus** | Every document shapes the ontology. | Highest fidelity — nothing can be missed. | Full price. |
   | **Representative subset** | Profiles and clusters the corpus, then builds from a chosen sample. | Several-fold cheaper and faster; guarantees one document per type plus every outlier. | A concept appearing in exactly ONE ordinary (non-outlier) document can be missed. |

   How the subset is chosen: one document per cluster, at least one per document
   type, and **Every outlier is kept** (`--outlier-sigma`: lower keeps more unusual
   documents). The run stops to show the subset for the user's approval.
5. **Tables inside PDFs** (`--tables` / `--no-tables`, PDF corpora only):
   - **Without (default):** faster and free; tables inside PDFs get read as
     run-on text and lose their row/column structure.
   - **With:** extracts structured tables from PDFs so their rows/columns
     become retrievable. Paid (vision, a few cents per long report).
6. **Classes from those tables** (`--financial`, needs `--tables`):
   Ask for it **only when the corpus is financial** (filings, annual reports, statements).
7. **A test set** (`--testset <file.json>`): questions to evaluate the finished
   graph with (paid, cents per question). Recommend one when they have it.
8. **Where the graph will be used** (`--where local|server`): this computer only, or
   this computer and a server (the server's quota then limits the graph; see Step 7).
9. **Spending limit** (`--max-cost-usd <usd>`): after the plan (Step 3) shows the
   estimate.

## Step 3 — The plan (free)

`ingest plan` takes the same options as `ingest start` and only shows the plan
(nothing is paid for or stored, and it needs no permission prompt):
```
docker compose exec ingestion ingest plan --documents /data/documents/<folder> --core-only --ontology-mode expand-only --corpus full --no-tables --testset /data/documents/<folder>/<testset>.json --where local --max-cost-usd 2
```
With CHOOSE FOR ME:
```
docker compose exec ingestion ingest plan --choose-for-me --documents /data/documents/<folder> --core-only --testset /data/documents/<folder>/<testset>.json --max-cost-usd 2
```
Relay to the user: what will be read and skipped (and why), the steps, the
estimate, the requests at a time per step and what limited them, the lowest
spending limit that works, the readiness check (memory, disk), and any question
the engine still needs answered or refusal. Fix the flags and run the plan again
until it has no refusal. Then ask: **"Start this run, at most $X?"** and wait.

## Step 4 — Start (paid, after the user's yes)

The same options with `start` instead of `plan`, and `--detach` (Claude Code asks
the user once more before it runs):
```
docker compose exec ingestion ingest start --documents /data/documents/<folder> --core-only --ontology-mode expand-only --corpus full --no-tables --testset /data/documents/<folder>/<testset>.json --where local --max-cost-usd 2 --detach
```
It prints the run id. Tell the user the run's page is in the browser
(http://localhost:8080, INGESTION → the run) and that it can be followed in both
places.

## Step 5 — Follow it; relay every review

```
docker compose exec ingestion ingest status <run>
```
Every few minutes (not more often than once a minute), or when the user asks.
Report each step's status and time, the money spent against the limit, and
problems in the engine's words. When the run is **awaiting user**, its message says
what it waits for. Relay it and wait for the user's decision:

| The run waits for | What the user decides | Command, after their decision |
|---|---|---|
| Merged ontology review (before expansion: no new classes yet) | Approve, or change it first (browser review page or Protégé, Step 6) | `ingest approve <run> --claude-code --detach` (with `--apply-edits` after changes) |
| Expanded ontology review (the new classes) | The same | the same |
| Table metadata review | Approve the descriptions as they are, or edit them in the browser first | `ingest approve <run> --claude-code --detach` (with `--apply-edits` after edits) |
| The subset chosen | Approve it, or choose again with another sigma | `ingest approve <run> --claude-code --detach`, or `ingest preview-again <run> --outlier-sigma <s>` |
| The test run's results | Keep them, or reject and run the test again | `ingest approve <run> --claude-code --detach`, or `ingest reject-test <run> --claude-code` |
| A prebuilt ontology's classes (`review-prebuilt`) | Save them, or filter, describe and check them again from the saved expansion after a rule changed (paid, cents) | `ingest approve <run> --claude-code --detach`, or `ingest resume <run> --redo-prebuilt --detach` |
| A GPU rental (DeepInfra preset) | Rent it, for at most how many hours | `ingest approve <run> --claude-code --gpu-hours <h> --detach` |
| Spending limit reached | Raise it, or stop | `ingest resume <run> --max-cost-usd <usd> --detach`, or `ingest cancel <run>` |
| Billed or not (a reply never came) | Whether the provider billed it | `ingest resolve <run> --charged` or `--not-charged` |

A review can also be done in the browser at any time; then `ingest status` shows
the run going on. **Who approved a review is in the run, not a guess:** each
review step in `ingest status <run>` says "approved by the user, in the browser",
"approved by the user, in a terminal", "approved by Claude Code, for the user" or
"passed without a person: <why>". Always give `--claude-code` with `ingest approve`
and `ingest reject-test`: the run log must not call your command the user's own. Relay those words; never say how a review was approved
from anything else. Stopped or failed runs: relay the reason; continue with
`ingest resume <run> --detach` once the user agrees (a key or folder problem is
fixed first). To stop: `ingest pause <run>` (after the replies being written) or
`ingest cancel <run>` (ends it; the graph CHAT uses stays as it was).

## Step 6 — The ontology in Protégé (on request, during an ontology review)

1. Where the file is: `docker compose exec ingestion ingest ontology-file <run>`.
2. Copy it out to a folder on this computer (the stack must be up; only this copy
   and the one back in step 3 go without a prompt, and nothing may be copied out
   of `/proc`, where the container keeps its keys):
   ```
   mkdir protege
   docker compose cp ingestion:<the path it printed> protege/merged.owl
   ```
   The user opens `protege/merged.owl` in Protégé, edits and saves it.
3. Put it back and list the changes:
   ```
   docker compose cp protege/merged.owl ingestion:/tmp/edited.owl
   docker compose exec ingestion ingest ontology-file <run> --put /tmp/edited.owl
   ```
   Relay the changes (and any "not supported, left out"). Nothing is applied yet.
4. When the user agrees: `docker compose exec ingestion ingest approve <run> --claude-code --apply-edits --detach`.
   The changes are checked and written to a new ontology version; a refusal leaves
   the run waiting.

Without Docker (form 3) step 1 prints a path on this computer: open it directly,
and `--put` the saved file.

## Step 7 — Finished: results, and the server

When the run is **completed**: relay the graph's statistics and the costs from
`ingest status <run>`; the evaluation of the test set is on the run's page in the
browser. CHAT on this computer already uses the new graph. `ingest rollback <run>`
gives CHAT the graph from before it (ask first).

To send it to the server (Render's Supabase), check the server first:
```
docker compose exec ingestion ingest server-check
```
Relay its state and what to do (the **setup** skill, "Server", covers each). Then
show what would be sent:
```
docker compose exec ingestion ingest publish-to-server <run> --dry-run
```
Relay the size, the checks, the backup note (the server backup holds CHAT's
conversations: personal data, kept in `backups/`, which is not committed) and that
the first publish replaces the server's graph (kept for Roll back). **The write
needs the user's own typed yes:** they press **Publish to the server** on the
run's page, or type in their own terminal (not here):
`docker compose exec ingestion ingest publish-to-server <run>`, then `publish`.
Never try to confirm it from here. Roll back the server the same way: the button,
or `docker compose exec ingestion ingest server-rollback` in their terminal.

## Where were we? (after a restart)

`ingest status` lists the runs; `ingest status <run>` shows one, with its folder,
its ontology and each step. That is the whole state: nothing else is tracked.
