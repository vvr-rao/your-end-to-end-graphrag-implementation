<div align="center">

# Your End-to-End GraphRAG Implementation (YEGI)

</div>

[![CI](https://github.com/vvr-rao/your-end-to-end-graphrag-implementation/actions/workflows/ci.yml/badge.svg)](https://github.com/vvr-rao/your-end-to-end-graphrag-implementation/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

_Requires Python 3.12+. CI runs the test suite on CPython 3.12, 3.13, and 3.14._

## Overview
**A semi-autonomous agent that turns a document corpus into a deployable GraphRAG application, complete with generated MCP endpoints.** It ingests your documents, weaves them into an OWL ontology you can curate, populates a fully connected Knowledge Graph, implements a RAG system with automated evaluation and scoring, and publishes the entire system as a **React-based UI** on a **Postgres database** — all via the CLI.

Three surfaces, one process: REST at `/`, MCP at `/mcp`, and a React UI hosted on Render alongside the backend on Postgres.

I have tested this using open source data and common ontologies from Pharma, Finance and Manufacturing and Supply Chain domains.

**The Goal:** Replace large development teams and lengthy development cycles with a fast, automated tool for building and deploying GraphRAG applications that support both retrieval and research across corpora containing tens of millions of tokens.

**See YEGI in action:** Follow a [step-by-step walkthrough of an example run](https://medium.com/@venkat.ramrao/a-tool-to-build-and-deploy-a-fully-functioning-graphrag-application-in-less-than-a-day-91d4f9c5b212?source=friends_link&sk=959794ce85389b439ba941965fbd34c3), from document ingestion through GraphRAG application deployment.

## Agent Framework
<div align="center">

<img src="images/YEGI_Agent_Framework.png" alt="Agent Framework" width="75%">

</div>

YEGI organizes knowledge graph generation into three supervised stages, each with sequential steps that perform deterministic operations or bounded LLM calls. 

1. **Ontology creation** Combines standard and purpose-built ontologies with the document corpus to produce a domain-specific OWL ontology; users can also import an existing ontology. 
2. **Knowledge graph population** Extracts entities and relationships from the documents and stores the resulting graph and vectors in PostgreSQL. 
3. **Evaluation and deployment** Lets users score the system against a supplied question set, then deploy a React UI, MCP server, and FastAPI backend to Render. 

A separate retrieval pipeline combines graph traversal with vector search to answer questions and support analysis of the corpus.

## Why YEGI?

1. **End-to-end in one tool.** Starts with the raw documents and ends with a deployment of a React UI and an MCP server. Supports Document ingestion → ontology curation → entity + intelligence-artifact extraction → ontology-aware retrieval → React UI + MCP server deployed on Postgres (Supabase) + Render. No glue scripts between stages — every step is a subcommand of the same CLI. UI has basic functionality - multi-turn conversation, ability to store and retrieve old conversations, etc.

2. **Ontology-based.** Supports import of standard `.rdf` / `.owl` / `.ttl` ontologies and expands them with corpus-driven LLM proposals. Tested with multiple domain specific ontologies across Finance(e.g. FIBO), Pharma( e.g. OCRe, HP), Manufacturing and Supply Chain(OntoCAPE) and general/non-domain specific ones(e.g. FOAF, SKOS). Output is a standard OWL file — and can be opened and modified in a standard tool such as Protege.

3. **RAG Intelligence - not just RAG Retrieval.** `Deep Research` mode provides detailed answers and analysis including `evidence tracking for claims`, `analysis and insights`, `coverage gaps` in the corpus and  `differing opinions` and `contradictions` in the data. Per chunk: typed `Claim` / `Finding` / `Observation` / `Event` artifacts. Per document: `Summary`. Opt-in cross-cluster `Insight` and `Recommendation` artifacts via LLM synthesis. I have created a new Ontology - **VIAO** - with classes to hold this structure. This defines the artifact taxonomy + edge predicates (`derivedFromChunk`, `assertsAbout`, `insightBasedOn`, etc.) providing traceability. 

4. **Structured data retrieval.** YEGI now also supports **structured data retrieval** from your own data files (CSV, TSV, JSON, Parquet):
   - **Validated, parameterized queries per table.** An LLM profiles each table (descriptions, measures, filters, cross-table lookups) and writes a catalog of parameterized queries for it. SQL is compiled from each query spec by code, not written by the LLM; every stored query is then run against the loaded data, tested (e.g. no double counting, joins that do not multiply sums), and checked by an independent verifier. Only queries that passed are offered at question time.
   - **Same database as the knowledge graph.** Each table is loaded as a real Postgres table in the `graphrag` schema, next to the graph, so one database holds documents, graph and data.
   - **Retrievable via the graph walk.** Each table gets a `TableMetadata` node linked to the ontology classes, entities, places and time periods it covers. When the graph walk for a question reaches those nodes, the table becomes a candidate; the model then picks a stored query and fills its parameters (validated against the values in the table), the SQL runs read-only, and the result is cited as evidence next to the document passages. See **[Using structured data in the graph](#using-structured-data-in-the-graph)**.
   - **Tables within PDFs are first-class objects.** Tables inside PDFs are scanned by `pdfplumber` (with a vision model for nested or borderless layouts), extracted as JSON-LD, and stored as `StructuredTable` artifacts alongside text chunks.

5. **Time + geography expansion, curated upper ontologies.** Temporal mentions in the corpus auto-expand into a year/quarter/month/day hierarchy with parent creation + gap-fill. Geography rides on existing OWL classes from the merged geography ontology. This allows automatic discovery during RAG (e.g. documents talking about "Jan 2024" are retrievable in queries on "2024" and vice-versa, documents talking about "India" are retrievable in queries on "Asia" and vice-versa). 

6. **Identity layer - corpus-mined synonyms and acronyms.** The same thing is rarely called the same thing twice (brand vs generic drug name, ticker vs company, acronym vs expansion, nickname vs full name), and embeddings do NOT know these are equivalent - e.g. `tirzepatide` and `MOUNJARO` are as far apart in vector space as two unrelated words. The system mines these equivalences out of the corpus itself, deterministically and with no LLM, by reading the conventions authors already use (e.g. `MOUNJARO (tirzepatide)`, `Securities and Exchange Commission (SEC)`, `also known as`) plus any `skos:altLabel` annotations in your ontology. The pairs then widen graph seeding, ride into the vector probes, survive misspelled queries, and are handed to the answer LLM so it treats the names as one entity. See **[Identity Layer](#identity-layer)**.

7. **Output formatting.** Two modes of information retrieval - *simple_qa* and *deep_research*. *deep_research* does a deep search, identifies facts, provides the analysis and insights on the facts, identifies claims made and **calls out whether or not the claim is backed with evidence** (I feel this is important), identifies **imbalances in data within the corpus** (e.g. more information on one company/country/product etc. than another - a key issue I see in real world RAG applications). 

## Platform support

**LLMs Used** - Multi-LLM support via config presets: default (OpenAI only), Groq + OpenAI, Anthropic-only chat, or DeepInfra/Qwen (dedicated Qwen3.8-27B for knowledge creation, serverless DeepSeek-V4.1-Flash for relationships and Q&A, Qwen3-Embedding-4B). Provider/model per task is set in `config/models.yaml`. Embeddings run on OpenAI in every mode except DeepInfra.

**Database** - Postgres to hold the knowledge graph and Vectors. A cloud based Postgres DB (e.g. Supabase/AWS RDS) works. If none is provided, one is created in a local Docker for you. It needs to have pgvector enabled.

**Hosting(optional)** - Render for the React UI and MCP Server endpoints. You should be able to move things around to other platforms if you prefer.

**Claude Code(optional but recommended)** - 
The Claude Code skills work on **Linux, macOS, and Windows**: they run `docker compose ... ingest ...` commands, written **shell-neutrally** (no `$(…)` capture, pipes into `tail`/`head`, line continuations or `&&`), so they run unchanged in bash, zsh and PowerShell; a CI test on all three systems checks it, and another checks that every `ingest` command and option a skill names exists. See [Build it by chatting with Claude Code](#build-it-by-chatting-with-claude-code).

## Overall System Flow
<div align="center">

<img src="images/system-flow-and-architecture-2.png" alt="Overall System flow and architecture" width="75%">

</div>

## UI

![Screenshot of the React UI showing a conversation thread with a simple_qa answer and a follow-up in deep_research mode](images/screenshot.png)

Conversation view: a prior *simple_qa* turn with its cited answer, plus a *deep_research* follow-up being composed.

The web app has two tabs:

- **CHAT** (everywhere): **Ask** (single questions) and **History** (browse and replay).
- **INGESTION** (only on your own computer, where the INGESTION service runs; never on Render or in the chat-only setup):
  - **Runs:** each run's steps, what happened, its GPUs, and its costs with the tokens per step and model (input, output, and the part of the input the provider served from its cache). The actions it waits for: approve a review, reject a test, approve a GPU rental, continue with a new limit, say whether lost requests were billed, pause, cancel, undo. A subset review lists the chosen documents with the reason each was chosen, those left out, and about how much building the ontology from the subset saves. A test review shows what the test cost against its estimate, and the rest of the run estimated again from it, against the limit. A run with a test set shows its results once evaluated: how often the right documents and the expected text were found, and every question with its answer.
  - **New run:** CHOOSE FOR ME or GUIDED; pick the documents folder and the tables folder (the attached folders, or files uploaded here: "Upload files" streams PDF, text, CSV, JSON and Parquet files from this computer into a folder of their own, each up to `ingestion.upload_max_mb`, and refuses a file that would leave less than `ingestion.min_free_disk_mb` free; a file is never replaced, and a folder an unfinished run reads cannot change), and optionally a test set to evaluate the finished graph with (paid, counted in the estimate); make the plan with its estimate; enter the spending limit; start. In GUIDED, each choice has a "More" link with what each option buys and costs.
  - **Documents:** what is in the graph and what the last run could not read. Before a document is removed (soft) or deleted (hard), the page shows what that changes and keeps, with the entities and relationships removed and kept. A soft delete keeps every entity and relationship, so a restore costs nothing. A hard delete removes the entities and relationships only that document supports; an entity stays when it is named in another document in use, used by another document's artifacts, linked from a data table, an ontology instance (same IRI or label), or the end of a relationship other evidence keeps, and a relationship also found elsewhere keeps that evidence. A removed document can be restored from what is stored. "Reprocess failed" opens a new run on the last run's folders, which processes only new, changed and failed documents. The file itself is never touched.

  - **Data tables:** the tables in the graph, with their file, rows, columns and stored queries, and each one's metadata. Before a table is deleted, the page says what that changes. Deleting removes the table, its metadata and stored queries, and its links to classes, entities, dates and places; the entities stay (tables never create them), saved answers that cite it keep the answer with the source shown as deleted, and the file is not touched (loading it again reuses its profile, with no profiling cost). Not while a run is unfinished.

  A run goes on when the browser is closed; opening the page again shows where it is.

A GUIDED run with data tables stops after loading them, for the table metadata review: one Markdown file per table (its columns and the queries answers may use), shown on the run's page. Edit a description or a query's ```json spec there (or in the run folder's `table-metadata`), save, and approve with "Check and apply my changes". The changes are checked first (`table-metadata-import --dry-run`: column names and types are fixed by the loaded table, and every query must compile and run); a change that does not check out is refused with the reason, and nothing is approved. Approving with no changes applies nothing. CHOOSE FOR ME has no such stop.

An ontology review lists the new classes first. Reject, rename and move-under-another-parent can be done there and are applied together into a new version folder; anything else: download `merged.owl`, edit it in Protégé, upload it, and approve with "Apply the changes".

**Settings** (header button) has three parts:

- **Connection:** the shared token and the addresses of CHAT and INGESTION. Kept in this browser only. "Save and check" says whether each service accepted the token; a wrong token is reported as refused, not as a network error.
- **Profile and CHAT:** your name and email (shown in the app only) and the defaults of a question (mode, passages, graph steps, data tables, most an answer may cost, keyword search, the full text behind summaries, and how many data tables and rows an answer may read). The last four are sent with each question as the request fields `keyword_search`, `keyword_bridge`, `structured_max_tables` and `structured_max_rows` of `POST /qa` and conversation turns (also MCP parameters); empty uses the server's `qa` values. Stored next to the saved conversations, so they work on Render too; anyone with the shared token can change them.
- **Model preset and keys** (local only): on the first visit after the token, the web app asks for a model preset before anything else. OpenAI only is selected, but nothing is saved until you confirm it. Each preset is described in plain words, with its cost, speed, whether it rents a GPU, the keys it needs and what it measured on the 2-document example (`examples/live-small`). Settings → Ingestion shows the chosen preset and each needed key's status (missing, refused, no access to a model the preset uses, or OK), checked with each provider's free list-models call; **Check again** checks once more. The key itself is never shown or stored, only a fingerprint to notice an unchanged key. Plan, Start and Resume refuse, with every reason, until each key the preset needs is OK. Keys stay in `.env`, which a container reads when it is created: after editing `.env`, run `docker compose up -d`, then press Check again (or Resume). A key refused again unchanged is named as the container's old value.
- **Ingestion** (local only): model preset, a model per task (another priced model of the same provider; not embeddings, whose model the database is stamped with, nor a rented GPU's; the task's other parameters stay, a `reasoning_effort` the new model refuses is dropped, and a choice for a task the preset runs on another provider is not used and the plan says so), a kept ontology (if its `merged.json` changes after you keep it, a new run asks before using it), the suggested spending limit, the spending warning levels (`ingestion.warn_at`), limits of single steps (`ingestion.stage_limits_usd`, as `step=USD` pairs), the GPU wait during a review, the steps' log level, the test size and CHOOSE FOR ME limits. Requests at a time are not a setting: each run sizes them from your account's limits and this machine (see *Tuning throughput*). Stored in the control database as differences from `config.yaml`, so "Restore the default" simply removes them. A run copies the settings it starts with into its own folder; a later change applies to the next run only.

A GUIDED run can change any ingestion setting for itself ("Settings for this run only" in New run; the API's `overrides`); Settings keep their values, and the plan lists what the run uses. CHOOSE FOR ME runs with the saved settings.

API keys are never settings: they stay in `.env`, and neither service sends them to the browser.

## Build it by chatting with Claude Code

YEGI includes [Claude Code](https://claude.com/claude-code) skills so you can set it up and build the graph by talking to Claude. They are a conversation over the same INGESTION engine the browser uses: Claude runs `ingest ...` commands in the containers, so the spending limit, the GPU rules, every review and publishing apply exactly as in the browser, and a run started in Claude Code shows on the browser's INGESTION tab (and the reverse). Open Claude Code in the clone and say **"where do I start"**.

| Skill | What it does |
|---|---|
| `setup` | Docker and `.env`, the containers, the model preset and a check of its keys (`ingest preset`, `ingest keys`), whether the machine fits, and the server a graph is published to (`ingest server-check`). |
| `run-ingestion` | CHOOSE FOR ME (recommended: only the folders and the spending limit) or GUIDED's questions, the plan and estimate (`ingest plan`), and only after your yes the run (`ingest start ... --detach`); relays each review and approves only when you say so; the ontology to and from Protégé (`ingest ontology-file`); progress and costs (`ingest status`); a publish to the server (dry run here, the write by your own typed yes or the browser's button). |
| `manage-documents` | Documents and data tables of the graph: list, the effects of a deletion, remove, restore, delete for good (`ingest documents`, `ingest document-impact`, ...). |
| `deploy` | The Render services (`render-init`) and the smoke test. |
| `app-help` | Questions about how YEGI works. |

### Prerequisites

- **[Docker](https://www.docker.com/products/docker-desktop/)** (Docker Desktop on Windows and macOS, Docker Engine with the compose plugin on Linux) and **[Claude Code](https://claude.com/claude-code)**. Nothing else on the host: Python runs in the containers. On a machine without Docker (a Chromebook's small Linux), the skills fall back to `uv run python -m backend.app.cli ingest ...` with the same commands, which needs [uv](https://github.com/astral-sh/uv).
- **Your inputs in `.env`** (made by the setup command, `python3 scripts/setup.py`, which you run yourself; you type the secrets in your editor, never in chat): the API keys of the preset you choose, a `BEARER_TOKEN`, your documents folder (`YEGI_DOCUMENTS`), and `YEGI_SERVER_DATABASE_URL` if you publish to a server.

**Checking a fresh install by hand,** from the setup command to Render: [ACCEPTANCE-PHASE-1.md](ACCEPTANCE-PHASE-1.md).

**First run:** Claude Code asks you to approve the repo's `.claude/settings.json`. It allows the free `docker compose` ingest commands and the two Protégé copies, asks before every paid step (`ingest start`, `resume`, `approve`) and before cancelling or rolling back, and denies deleting for good (`delete-document --hard`, `delete-table`: only you do that, in the browser or your own terminal), reading `.env`, any copy out of the containers' `/proc` (where their keys are), shells in the containers, `docker compose down -v`, `docker volume rm` and `--yes` (a yes is yours to give: in the conversation, or typed in your own terminal).

```
git clone <your-fork-or-this-repo>
cd your-end-to-end-graphrag-implementation
# open Claude Code here, then say:  "where do I start"
```

What makes it safe:

- **Credentials never touch the chat.** Claude cannot read `.env`; `ingest keys` shows only a status per provider.
- **Nothing paid starts without your yes.** Claude shows the plan and its estimate, and starts only after you say yes; every run has a spending limit.
- **Runs survive a closed session.** `--detach` leaves the run with the ingestion service; ask **"where were we"** and `ingest status` shows every run and step.
- **Writes to the server need your typed yes** (or the browser's button): Claude can show a publish's dry run but cannot confirm it.

### Deploying to Render — fork the repo first

Render deploys from **your** GitHub repository via the `render.yaml` blueprint, so to deploy you must **fork this repo to your own GitHub account** (or push a copy there), then point Claude / `render-init` at your fork. You can build and run everything locally without forking — the fork is only needed for the Render deploy step.


## Evaluations

YEGI ships standing evaluations for the two halves of the pipeline: how
well the **ontology and graph** were built, and how well **retrieval and
answers** work against a test set. Run them after every build and on every
question test. Every report is printed and saved as JSON under
`.build/evals/<database>/` (gitignored). `--out` writes the JSON elsewhere.
Full definitions are in [`backend/app/evals/README.md`](backend/app/evals/README.md).

> **If you build through Claude Code** (the `setup` / `run-ingestion` skills),
> the run goes through the INGESTION engine like one started in the browser: its
> evaluations run as steps of the run, and a test set given to it is evaluated
> at the end (paid, included in the run's estimate and spending limit). If you run the CLI yourself, only
> `eval-corpus` runs on its own, at the end of `extract-entities` and
> `enrich-geo`. Run the others by hand.

| Command | Run it | Cost |
|---|---|---|
| `eval-ontology <prune-expand folder>` | after `prune-expand` | LLM judge, about 1 cheap call per 20 classes |
| `eval-corpus` | runs automatically at the end of `extract-entities` and `enrich-geo`; re-run after anything that changes entities or relationships | free (database queries only) |
| `eval-typing` | after `extract-entities` | LLM judge, about 1 cheap call per 20 entities |
| `eval-questions <test set>` | whenever a question set is created or tested | the question parse only; `--answer` adds the answer call |
| `evaluate-queries` | judged answer quality (see [10. Automated Evaluation](#10-automated-evaluation)) | judge models, several runs per question |

**Integrations (both optional; nothing is sent without a key):**

- **LangSmith.** Add `LANGSMITH_API_KEY` to `.env` and set `langsmith.user`
  in `config/config.yaml`. Every evaluation is then uploaded automatically
  (details [below](#langsmith)). `--no-langsmith` skips one upload.
- **Hugging Face.** Add `HF_TOKEN` to `.env` ("write" to push, "read" to
  pull) and `uv sync --extra hf`. You can then store test sets in a
  **private** Hugging Face dataset repo, together with the corpus they belong
  to, and download them into another checkout:
  `uv run python source_documents/hf_dataset.py push --repo <name> --corpus source_documents/<corpus> --eval eval_questions/testsets/<name>.json`,
  and `pull --repo <owner>/<name> [--kind eval]`. Pull restores each file to
  the same path, so the test set's `"corpus"` still resolves. See
  [Saving datasets to Hugging Face](#saving-datasets-to-hugging-face-optional).

### Ontology and Entity creation Evals

#### `eval-ontology`: class definitions (LLM judge)

```bash
uv run python -m backend.app.cli eval-ontology output_ontologies/<v...-prune-expand> [--limit N] [--label NAME] [--no-langsmith]
```

For every class in the prune-expand output, a judge model sees the class
label, its definition and its parent classes, and answers **yes or no** (with
a one-line reason): does the definition fit the class? Classes with no
definition are not sent; they are counted as `no_definition`. Results are
grouped as: all classes, concept classes vs other classes, and **new** classes
(minted by prune-expand) vs **source** classes (from the input ontologies).

#### `eval-typing`: entity and concept classes (LLM judge)

```bash
uv run python -m backend.app.cli eval-typing [--limit N] [--label NAME] [--no-langsmith]
```

For every entity and concept in the database, the judge sees its name,
whether it is an entity or a concept, its class, the class definition, the
parent classes and a passage where it is mentioned. It answers yes or no: is
the class right? Results are grouped as: all, entities, concepts and places.

Both judges report, per group: yes, no, unanswered (failed call),
no definition, and two percentages: **Yes / judged**, and **Yes / all**
(unanswered and no-definition items count against the second). `--limit N`
judges a fixed pseudo-random sample. The judge model is the task
`eval_typing_judge` / `eval_definition_judge` in `config/models.yaml`
(`gpt-6-luna` in the OpenAI presets, `claude-haiku-5-5` in Anthropic mode,
`DeepSeek-V4.1-Flash` in DeepInfra mode). Nothing in the graph or the ontology
is changed. Every verdict and reason is saved for review:
`.build/evals/<database>/typing-<time>.jsonl` and
`.build/evals/ontology/<folder>/definitions-<time>.jsonl`, each with a `.json`
summary.

#### `eval-corpus`: graph coverage (free)

```bash
uv run python -m backend.app.cli eval-corpus [--label NAME] [--classes-created N] [--no-langsmith]
```

Entities are split three ways: **concepts** (typed under
`extraction.concept_class_roots`), **places** (typed under a geographic class)
and other **named entities**.

| Metric | Definition |
|---|---|
| Ontology classes | Classes in the database; with `--classes-created` (set by `ingest`) also how many the build added |
| Entities / concepts per chunk | Mean and median, per chunk kind (summary, fulltext), counted from `viao:assertsAbout` mention edges |
| Chunks without entities or concepts | Per chunk kind; also without entities, and without concepts |
| Chunks by count | How many chunks mention 0, 1, 2, 3, 4, 5 and more than 5 entities and concepts (together, entities alone, concepts alone) |
| Relationships | Edges split entity–entity, entity–concept, concept–concept; place-containment edges counted separately |
| Entities per class | Mean and median over classes with at least one entity (entity classes, concept classes, both) |
| Classes with more than 50 entities | Count and the largest classes |
| Relationships per node | Entities and concepts with 0, 1, 2, 3 and more than 3 relationships |

### Retrieval Evals

#### `eval-questions`: what it needs

1. **A database built from the test set's corpus.** It runs the real
   retrieval pipeline against `DATABASE_URL`. Documents are matched by file
   name (`documents.file_name`), so any database built from that corpus works.
2. **A test set** in the `graphrag-testset/1` JSON format below (keep them in
   `eval_questions/testsets/<corpus>.json`, which is gitignored). A plain
   question file (one question per line, `#` comments allowed) also runs, but
   it gets only the coverage metrics, with no scores.

```bash
# retrieval only (cost: the question parse)
uv run python -m backend.app.cli eval-questions eval_questions/testsets/<name>.json [--k 10]
# retrieval + the answer call (paid), scored against answer_strings
uv run python -m backend.app.cli eval-questions eval_questions/testsets/<name>.json --answer \
  [--mode simple_qa|deep_research] [--use-structured-data] [--out report.json]
# a test set stored in LangSmith
uv run python -m backend.app.cli eval-questions --dataset graphrag-<name> --answer
# score finished `query` runs from their stored traces (free); --testset adds gold
uv run python -m backend.app.cli eval-questions --logs results/q*.log --testset eval_questions/testsets/<name>.json
uv run python -m backend.app.cli eval-questions --run-ids <id> <id> ...
```

| Flag | Meaning |
|---|---|
| `--answer` | also generate the answer (paid synthesis call per question) |
| `--mode` | `simple_qa` (default) or `deep_research` |
| `--k N` | cut-off for Recall/Precision/MRR (default `evals.k`, 10) |
| `--use-structured-data` | answer from the loaded tables too (a test set with `"use_structured_data": true` does this without the flag) |
| `--dataset NAME` | read the test set from LangSmith instead of a file |
| `--batch-size N`, `--traces-dir DIR` | long sets run `evals.batch_size` (25) questions per child process; re-running with the same `--traces-dir` skips finished batches. `--batch-size 0` runs everything in one process |
| `--concurrency N` | questions traced at once; unset = `concurrency.evaluation` (size it for your key with `scripts/tpm_check.py`; capped to the database pool). Wall time only -- cost is unchanged |

#### Test set format

Template: [`eval_questions/testset.example.json`](eval_questions/testset.example.json).
Copy it to `eval_questions/testsets/<name>.json` and replace the questions.

```json
{"format": "graphrag-testset/1",
 "name": "fingen",
 "corpus": "source_documents/fin-gen-subset",
 "description": "...",
 "use_structured_data": false,
 "questions": [
   {"id": "q001",
    "question": "What was LGES revenue in 1Q 2025?",
    "gold_documents": ["2025_1Q_LGES_Audit_Report_FS_en.pdf"],
    "supporting_documents": [],
    "answer_strings": ["6,265"],
    "answer_match": "all",
    "tags": ["finance"]}]}
```

| Field | Required | Notes |
|---|---|---|
| `format` | no | if present, must be `graphrag-testset/1` |
| `name` | yes | also names the LangSmith dataset |
| `questions` | yes, non-empty | duplicate ids or duplicate question texts are rejected |
| `question` | yes | |
| `id` | no | defaults to `q001`, `q002`, … |
| `gold_documents` | no | file names of the documents holding the answer; drive the document scores |
| `supporting_documents` | no | recorded, not scored |
| `answer_strings` | no | verbatim text the answer contains (a figure, a name); drive the answer scores |
| `answer_match` | no | `all` (default: every string needed) or `any` (one is enough) |
| `tags` | no | free labels |
| `corpus`, `description` | no | informational; `corpus` is the folder the database was built from |
| `use_structured_data` | no | run every question with SQL over the tables |

The loader validates the file and stops with a message naming the problem.
A question with no gold documents still gets the coverage metrics and is left
out of the document scores; the same for answer strings and the answer scores.

#### What it reports

**Coverage, per question (every question):**

1. *What the question ties to*: its seed named entities, concepts, places and
   time periods, and their classes (entity, concept and place classes, time
   levels), plus the ontology classes the parse matched and the concept-area
   classes its terms name. The summary counts questions that tie to nothing,
   to no entities, to no concepts, and to places and time.
2. *What the graph walk found*: entities the walk reached, the summary chunks
   they are mentioned in, and how many of those reached the final evidence.
   Also whether the document arm fired (and why) and what the full-text
   bridge's document limit cut.

**Document scores (questions with `gold_documents`).** The ranked evidence
chunks become a ranked list of distinct documents (a document counts once, at
its first chunk; intelligence artifacts are not counted):

| Metric | Definition |
|---|---|
| Recall@K | gold documents in the top K / all gold documents |
| Precision@K | gold documents in the top K / K (always divided by K, so with one gold document the best score at K=10 is 0.1) |
| MRR@K | 1 / rank of the first gold document within the top K, else 0 |

**NDCG is not implemented**: gold is binary (a document is gold or it is
not), with no relevance grades.

**Answer scores (questions with `answer_strings`).** Checked at the passage
level, over the text of the retrieved evidence chunks:

| Metric | Definition |
|---|---|
| `answer_recall` | share of the needed answer strings found in the evidence |
| `answer_found` | 1 when enough strings were found (all, or one for `any`) |
| `answer_mrr` / `answer_rank` | rank of the first evidence chunk holding an answer string (over all evidence, not cut at K) |
| `answer_in_reply` | with `--answer` only: share of the needed answer strings found in the generated reply |

Matching rules:

- **Text** is compared after normalising: curly quotes and dash variants
  folded, accents removed, case ignored.
- **Plain numbers** are matched by value, never as substrings. "31.4" does not
  match "131.4". An expected "6,270,000,000" is met by "6.27 billion". A reply
  number rounded *or* truncated to the expected decimals counts, so "3,028"
  matches 3,028.744. An expected number with its own unit ("1.24 million") is
  compared at that magnitude only.
- `answer_in_reply` is a string check, not a judge. A correct answer worded
  differently, or in a unit the rules above do not convert, counts as a miss.
  For judged answer quality use `evaluate-queries`.
- The evidence-side scores read chunk text only. A figure that came from a
  table via SQL appears in `answer_in_reply`, not in `answer_recall`.

### LangSmith

With `LANGSMITH_API_KEY` in `.env`, uploads happen automatically. Without it
nothing is sent and nothing fails, and each evaluation says it was not sent.
Uploads are skipped with a message until `langsmith.user` is set in
`config/config.yaml`.

- **Question evaluations.** The test set becomes the dataset
  `<langsmith.dataset_prefix>-<test set name>` (default prefix `graphrag`;
  only missing questions are added). Each run becomes an experiment named
  `<langsmith.user>-<test set>-<mode>`. Each trace carries the answer (when one
  was generated), the ranked documents, the evidence chunk ids, the gold and
  answer strings found and missed, and every score above as a feedback column.
  **Chunk text is never uploaded.**
- **Corpus and judge evaluations** have no questions, so no dataset. Each
  becomes a run in the tracing project `langsmith.corpus_project` (default
  `graphrag-corpus-evals`), named `corpus-eval: <label or database>`,
  `typing-eval: <label or database>` or `ontology-eval: <label or folder>`.
  Every number is a feedback score on the run (about 90 for the corpus evaluation),
  and the metadata holds the user, database, label, git commit and config
  paths. Filter on `metadata.database` or `metadata.label` to follow one
  corpus, and chart any score over time in the monitoring tab. `ingest`
  uploads one corpus evaluation per run, for the finished graph, labelled with
  the run's name, at the end of the run: it includes the cost (`cost.spent_usd`,
  `cost.estimated_usd`, `cost.uncertain_usd`, `cost.unknown_cost_requests`; a cost
  that is not known has no score). `ingest status` shows what became of the upload.
- **Moving test sets:**

```bash
uv run python -m backend.app.cli eval-dataset push eval_questions/testsets/<name>.json
uv run python -m backend.app.cli eval-dataset list
uv run python -m backend.app.cli eval-dataset pull graphrag-<name> [--out FILE]
```


## Other Important Details

### Intelligence artifacts

The retrieval layer reads from a typed library of **Intelligence Artifacts** — rows in `graphrag.intelligence_artifacts`, each a typed instance of a VIAO class.

#### The 8 types

| Type | VIAO class | Definition | Generated by | Model |
|---|---|---|---|---|
| **Claim** | `viao:Claim` | A factual assertion the source MAKES (e.g. *"BYD owns 30% of the Vietnamese EV market"*). Specific + verifiable. | `extract-entities` then per-chunk extractor | gpt-6-luna |
| **Finding** | `viao:Finding` | An analytical conclusion drawn (e.g. *"the trend suggests EV demand is accelerating in ASEAN"*). Goes beyond raw facts. | same prompt, single LLM call per chunk | gpt-6-luna |
| **Observation** | `viao:Observation` | A raw factual statement directly visible in the text (e.g. *"price rose 5% in March"*). The most concrete of the assertion types. | same prompt | gpt-6-luna |
| **Event** | `viao:Event` | A happening anchored to a date or date range (study publication, election, founding, regulation effective date, crisis incident). Carries `event_date` / `event_start_date` / `event_end_date` / `event_category` metadata. | same prompt | gpt-6-luna |
| **Summary** | `viao:Summary` | The document's lossless section-structured `text_summary` verbatim (produced at ingest by the evaluated summarizer — no extra LLM call here), then auto-rolled-up into higher-level Summary layers. | `generate-artifacts` (per doc, once; auto-rollup) | none (verbatim) · rollup uses gpt-5.4 |
| **StructuredTable** | `viao:StructuredTable` | JSON-LD representation of a table extracted from a PDF (caption + columns + rows + cells). Full payload lives in `extra_metadata` JSONB. | `prune-expand --tables` writes JSON-LD; `register-documents --tables` ingests it | pdfplumber + gpt-6-luna vision |
| **Insight** | `viao:Insight` | Cross-cluster synthesis. Non-obvious pattern across many Claims/Findings tied to the same ontology class. **Opt-in** via `--type Insight`. | `generate-artifacts --type Insight` clusters by entity `class_id` | **gpt-6.1-terra** |
| **Recommendation** | `viao:Recommendation` | Actionable judgment derived from clustered Insights. **Opt-in** via `--type Recommendation`. | `generate-artifacts --type Recommendation` clusters Insights via embedding k-means | **gpt-6.1-terra** |

#### What gets derived from what

| Source node | Artifacts produced |
|---|---|
| **Document** (1 row per ingested file) | 1 `Summary` (always) · N `StructuredTable`s (PDFs with `--tables` only) |
| **Chunk** (1+ per document after summarization + chunking) | ~0–8 each of `Claim`, `Finding`, `Observation`, `Event` per chunk (single LLM call returns all 4 types) |
| **Cluster of Claim+Finding** (grouped by ontology class via the entity's `class_id`) | 1–3 `Insight`s per qualifying cluster (default threshold ≥10 attached artifacts) |
| **Cluster of Insights** (grouped by embedding k-means) | 1–3 `Recommendation`s per theme |

Ontology classes, entities, and time instances are *referenced* by artifacts (via `assertsAbout`, `inPeriod`) but do not themselves produce artifacts.

#### Derivation hierarchy (mirrors VIAO predicates)

```
            Document
              │ ─────────────────────────┐
              │ has chunks               │ derivedFromDocument / summarizes
              ▼                          ▼
            Chunk                  Summary  +  StructuredTable (PDFs only)
              │
              │ derivedFromChunk
              ▼
       ┌──────┼──────┬──────────┐
       ▼      ▼      ▼          ▼
     Claim  Finding  Observation  Event
       │      │
       │   insightBasedOn
       └──────┘
           │
           ▼
        Insight                   ── cross-class synthesis (opt-in, gpt-6.1-terra)
           │
           │ recommendationBasedOn
           ▼
     Recommendation               ── cross-Insight (opt-in, gpt-6.1-terra)
```

#### Per-artifact metadata in `extra_metadata` JSONB

| Type | Fields |
|---|---|
| `Claim` / `Finding` / `Observation` | `evidence_status` (`"backed"`/`"partial"`/`"unbacked"` — whether the chunk supplies reasoning) · `claim_source` (who made the claim) · `time_scope` (what period the claim applies to) |
| `Event` | `event_date` / `event_start_date` / `event_end_date` (YYYY-MM-DD strings) · `event_category` (free-text label like *"study"*, *"election"*, *"founding"*) |
| `StructuredTable` | Full JSON-LD bundle: `caption`, `pageNumber`, `extractionMethod`, `columns[]`, `rows[]`, `cells[]` |
| `Insight` / `Recommendation` | `cluster_class` (the ontology class the cluster came from) · base-Claim/Insight references via `artifact_sources` M2M |

#### Entity grounding + traceability

When a chunk has entities attached (from `extract-entities`), the per-chunk extraction prompt lists those entities and **requires** the LLM to use exact canonical names — no *"the company"* / *"the manufacturer"* substitution. For each entity whose canonical name then appears in an artifact's text, an `Artifact → viao:assertsAbout → Entity` edge is written, giving you the citation chain *artifact → asserted entity → typed ontology class*.

Every artifact lives in `graphrag.intelligence_artifacts` with a `vector(1024)` embedding over `(title + text)` and a `graph_version` stamp. Full traceability:

```
Answer → retrieval_evidence → intelligence_artifacts → artifact_sources → chunks → documents → file_path
```

### Identity Layer

The same thing is rarely called the same thing twice. FDA labels use brand and generic names interchangeably; filings mix ticker, legal name and short name; every technical corpus is dense with acronyms. **The embedding model does not know these are the same thing** — `tirzepatide` and `MOUNJARO` are as far apart in vector space as two unrelated words, so a question phrased with one vocabulary silently fails to retrieve chunks written in the other.

This is a quiet failure, not a loud one. In the case that motivated this layer, *"Compare the dosing schedules of tirzepatide and dulaglutide"* returned tirzepatide's maximum dose as **4.5 mg**. The correct figure is 15 mg — 4.5 mg belongs to *dulaglutide*. The right chunk existed but said `MOUNJARO` and never `tirzepatide`, so it ranked **#886 of 2,498**. Every claim in that answer traced correctly to retrieved evidence; the evidence was simply about the wrong drug. A `no_hallucination` grounding metric passes it.

The **Identity Layer** fixes this by mining name equivalences *out of the corpus itself* — no LLM, no external knowledge base, $0.

#### How pairs are identified

When a writer puts a name in parentheses immediately after another name, they are **declaring the two are the same thing**. That convention is near-universal in technical prose, and it is machine-readable:

```
The maximum dosage of MOUNJARO® (tirzepatide) injection is 15 mg.
                      └───┬───┘  └─────┬─────┘
                          │            └── inner: the parenthetical
                          └── head: walk left over words, keep the
                              trailing CAPITALISED run
                              [The][maximum][dosage][of][MOUNJARO]
                                                     ↑ lowercase → stop
```

The lowercase `of` acts as a natural fence, so the head is `MOUNJARO`, not `dosage of MOUNJARO`. Guards then reject anything that isn't a name — digits, units, clauses, cross-references, generic nouns — and the pair is normalised and stored.

Three sources feed the same table:

| Source | Convention | Example |
|---|---|---|
| `parenthetical` | apposition, either direction | `MOUNJARO (tirzepatide)` · `tirzepatide (Mounjaro)` |
| | acronym — initials | `World Health Organization (WHO)` |
| | acronym — skipping stopwords | `Securities and Exchange Commission (SEC)` |
| | acronym — leading-token prefix | `BHP Group Limited (BHP)` |
| | nicknames and short names | `Robert (Bob) Smith` · `William Henry Gates III (Bill Gates)` |
| `phrase` | explicit statement | `tirzepatide, also known as Mounjaro` · `marketed as` · `sold under the brand name` · `formerly known as` |
| `ontology` | annotations already imported with your OWL | `skos:altLabel`, `oboInOwl:hasExactSynonym`, `IAO_0000118` |

**This is structural adjacency, not co-occurrence.** Frequency contributes nothing to whether a pair exists:

| Text | Result |
|---|---|
| "Mounjaro **and** tirzepatide were both studied" | nothing |
| Both names, hundreds of times, same document, no convention | **nothing** |
| "MOUNJARO **(**tirzepatide**)**" | **pair** |
| "tirzepatide, **also known as** Mounjaro" | **pair** |

The author has to actually assert the equivalence: the corpus supplies the claim, the miner only reads it. `occurrences` is used solely to *rank* aliases when a term has several — never to decide whether a pair exists.

**An LLM judge then removes false pairs.** A parenthesis next to a name is a reliable convention in drug labels, but in scraped web text it as often names an owner, a place or a note: on the 415k-token web-search build, about 440 of the 614 judged pairs were wrong (`Germu Refinery (PetroChina)` → *Refinery ↔ PetroChina*; `Department of Energy (DoE)` → *Energy ↔ DoE*). `mine-aliases` therefore sends every `parenthetical` and `phrase` pair, with the passage it came from, to the `alias_judge` task, and writes only the pairs judged to be two names for one thing. The model follows the LLM mode: `gpt-6.1-terra` (OpenAI and Groq+OpenAI), `claude-sonnet-5-5` (Anthropic), Qwen3.8-27B with its own prompt (DeepInfra: the dedicated deployment while one is running, otherwise serverless `Qwen/Qwen3.8-27B`; a single GPU, `config/deepinfra_1gpu.sizing.example.json`, is enough for a stand-alone refresh). Verdicts are cached in `term_alias_judgements` per judge model, so each pair is paid for once (about $0.17 per 600 new pairs on gpt-4.1, $0.26 on Sonnet). It has to be a strong model: on the 614 web-search pairs, `gpt-4.1-mini` kept about 85 wrong pairs (76 of them refinery ↔ owner) where gpt-4.1, Sonnet 4.6 and Qwen3.8-27B each kept about 5. If any pair is left without a verdict the refresh stops and leaves `term_aliases` unchanged; re-running continues from the cache. `--no-judge` restores the unchecked behaviour.

Because the guards are tuned by inspection, **`--dry-run` is the gate**. It prints every pair sorted by frequency and writes nothing:

```bash
uv run python -m backend.app.cli mine-aliases --dry-run --show 40
```

Run it on a new corpus, read the top of the list, add any domain-specific junk to `_GENERIC_TERMS` in `backend/app/services/alias_mining.py`, and re-run. A full scan **replaces** the table, so tightening a guard removes the pairs that no longer qualify — nothing stale accumulates.

#### Where pairs are stored: `graphrag.term_aliases`

Every pair — mined or hand-curated — lives in a single table, **`graphrag.term_aliases`** (created by migration `0006_term_aliases`, widened by `0007_manual_aliases`). It is additive: one new table, no `ALTER` on anything that existed before.

| Column | Example | Notes |
|---|---|---|
| `term_a` | `mounjaro` | **normalised** lookup key — lowercase, punctuation stripped |
| `term_b` | `tirzepatide` | stored in **lexical order** (`term_a < term_b`, a CHECK constraint) so ONE row answers a lookup from either side |
| `surface_a` | `MOUNJARO` | original casing, used verbatim in probe text |
| `surface_b` | `tirzepatide` | `MOUNJARO` and `mounjaro` do not embed identically |
| `evidence_kind` | `parenthetical` | `parenthetical` \| `phrase` \| `ontology` \| `manual` |
| `evidence_ref` | `…#Chunk_8d51…` | chunk or class IRI — every pair auditable back to its source |
| `occurrences` | `44` | ranking only; never decides whether a pair exists |
| `graph_version` | `13` | ingestion-run stamp |

Inspect it directly:

```sql
-- What do we know about a term? (either direction)
SELECT surface_a, surface_b, evidence_kind, occurrences, evidence_ref
  FROM graphrag.term_aliases
 WHERE term_a = 'tirzepatide' OR term_b = 'tirzepatide'
 ORDER BY occurrences DESC;

-- Where did a pair come from?
SELECT c.text FROM graphrag.chunks c
  JOIN graphrag.term_aliases t ON t.evidence_ref = c.chunk_identifier
 WHERE t.term_a = 'mounjaro' AND t.term_b = 'tirzepatide';

-- Inventory by provenance
SELECT evidence_kind, count(*) FROM graphrag.term_aliases GROUP BY 1;
```

#### Adding pairs by hand

Mining only finds equivalences the corpus states outright. When you know a pair the text never appositions — an internal codename, a product rename that predates your documents, a domain convention — insert it with `evidence_kind = 'manual'`.

**`manual` is the only kind exempt from pruning.** `mine-aliases` treats this table as a derived view: a full scan replaces the mined rows and deletes any it did not just produce. Since that refresh now runs automatically after every ingest, a pair inserted under any other kind would be **silently deleted**. Use `'manual'` and it survives every refresh.

Four rules the CHECK constraints enforce — get them wrong and the INSERT is rejected rather than quietly misbehaving:

1. `term_a` and `term_b` must be **normalised**: lowercase, punctuation stripped, internal whitespace collapsed. `GLP-1 agonist` → `glp1 agonist`.
2. `term_a` must sort **before** `term_b` lexically.
3. `evidence_kind` must be `'manual'` for hand-curated rows.
4. `(term_a, term_b, evidence_kind)` is UNIQUE.

```sql
-- Add "Ozempic Face" <-> "facial volume loss" (a colloquialism the
-- labels never define). Note: keys lowercased + punctuation stripped,
-- and 'facial…' sorts before 'ozempic…', so it goes in term_a.
INSERT INTO graphrag.term_aliases
  (term_a, term_b, surface_a, surface_b, evidence_kind, evidence_ref, occurrences, graph_version)
VALUES
  ('facial volume loss', 'ozempic face',
   'facial volume loss', 'Ozempic Face',
   'manual', 'curated: clinician glossary 2026-08', 1, 0)
ON CONFLICT (term_a, term_b, evidence_kind) DO NOTHING;
```

If you are unsure of the normalised form, let the code tell you rather than guessing:

```bash
uv run python -c "from backend.app.services.alias_mining import normalize_term as n; \
print(sorted([n('Ozempic Face'), n('facial volume loss')]))"
# ['facial volume loss', 'ozempic face']   <- term_a, term_b in that order
```

Then confirm it resolves through the normal query path:

```bash
uv run python -c "import asyncio; from backend.app.services.retrieval import _expand_aliases; \
print(asyncio.run(_expand_aliases(['Ozempic Face'])))"
# {'Ozempic Face': ['facial volume loss']}
```

To remove or edit a curated pair, just `DELETE`/`UPDATE` it — no re-mining needed:

```sql
DELETE FROM graphrag.term_aliases
 WHERE evidence_kind = 'manual' AND term_b = 'ozempic face';
```

A curated pair behaves exactly like a mined one everywhere downstream — graph seeding, probe text, typo fallback, and the `ALTERNATE NAMES` block in the answer prompt. Use `evidence_ref` to record *why* you added it; nothing parses that field, and future-you will want the note.

Mining prefers verbatim `kind='fulltext'` chunks over summary chunks. Not because summaries drop the convention — they largely keep it — but because summarisation *synthesises adjacency*: it juxtaposes facts that were never adjacent in the source, producing confident-looking mis-attributions like `Altimmune CEO Albert Bourla ↔ Pfizer CEO`. Verbatim text has trustworthy adjacency.

Case is handled uniformly: keys are lowercased on write and on read, so `Mounjaro`, `MOUNJARO`, `mounjaro` and `MoUnJaRo` all resolve to the same row.

#### How pairs are used in retrieval

Aliases enter the pipeline at **three independent points**, which is what makes the layer robust — if one path misses, the others still fire:

1. **Graph seeding.** Aliases are trigram-matched against `entities` alongside your own wording, so an entity minted as `MOUNJARO` is seeded by a question that only says "tirzepatide". This widens the candidate pool *before* any vector work and costs no rerank pass.
2. **Vector probe text.** Probes are rewritten in place — `"Dosing schedule of tirzepatide"` → `"Dosing schedule of tirzepatide (Mounjaro, Zepbound)"`. Controlled by `qa.alias_probe_mode`: `blended` (default, no extra rerank), `separate` (one dedicated probe per alias — better recall, one extra sequential rerank each), or `off` (seeding only).
3. **Spelling tolerance.** The lookup is exact-match first, then falls back to trigram similarity ≥ 0.45. Thresholds measured, not guessed: typos score 0.50–0.77 (`ozempick`/`ozempic` = 0.700) while genuinely different drugs score 0.00–0.14 (`losartan`/`lisinopril` = 0.053). The wide margin matters — collapsing two different drugs would recreate the original bug from the opposite direction.

#### How pairs are used in answer synthesis

Retrieving the right evidence and *understanding* it are separate problems, and both need the synonyms. The synthesis prompt receives an `ALTERNATE NAMES` block listing the corpus-verified pairs for this query:

```
ALTERNATE NAMES (stated by this corpus; treat each line as one entity):
  - tirzepatide = Mounjaro, Zepbound
  - dulaglutide = Trulicity
```

This pairs with an **attribution rule** that closes the other half of the original failure. Every evidence item is tagged with the document and entities it is about:

```
[chunk viao:Chunk_2c9e...] (document: TRULICITY dulaglutide injection | about: dulaglutide) The maximum dosage is 4.5 mg...
```

and the model is required to (a) treat listed pairs as one entity, (b) treat *unlisted* names as different entities unless a passage shows them together, and (c) **never transfer a figure between entities** — stating "the retrieved evidence contains no dosing for X" instead of quietly reporting a sibling's number. An incomplete answer that names its gap is correct; a complete-looking answer built on the wrong drug's numbers is not.

#### Operating it

The table refreshes **automatically** whenever the corpus changes — `register-documents`, `update-document`, and `delete-document` all re-mine on completion. If the refresh fails, the document change is kept and the command ends with exit code 3; run `mine-aliases` to repeat it. Finding the pairs is free; with the `alias_judge` task on, new pairs are checked by an LLM. Re-running always converges.

```bash
# Inspect before writing (free, writes nothing)
uv run python -m backend.app.cli mine-aliases --dry-run --show 40

# Populate / refresh manually
uv run python -m backend.app.cli mine-aliases

# Skip the automatic refresh during a --limit smoke test (it always
# rescans the whole corpus, which is wasted work there)
uv run python -m backend.app.cli register-documents --input <docs> --limit 5 --no-mine-aliases
```

Skipping it on a real run leaves the new documents vocabulary-blind, and **nothing at query time says so** — `mine-aliases --dry-run` is the way to check.

#### Limitations worth knowing

- **Recall is bounded by the corpus.** A pair the text never appositions is never found, and those queries behave as they did before. This is deliberate — no world knowledge is used — and the mining report makes the gap visible rather than hiding it. Fill known gaps with a `'manual'` row (above).
- **The guards are domain-tuned.** The extraction *conventions* are domain-neutral (verified against finance, tech and pharma text), but the junk blacklist was built by reading dry-run output from a pharma corpus. A legal or manufacturing corpus will surface junk that needs adding.
- **Not every pair is a true synonym.** `Ozempic` and `Wegovy` are both semaglutide but differ in indication and dosing. The attribution tagging above is the backstop: evidence stays labelled with the document it came from, so the model can distinguish them even when the identity layer links them.

### The document-summarization prompt

This is the single biggest knob for retrieval quality on your specific corpus. Generic prose summarization works for most domains, but if your corpus has unusual structure (clinical trials, legal contracts, technical specs, scientific papers), you'll want to teach the summarizer what to preserve.

Documents above `chunking.summarization_threshold_tokens` (default 2,000 tokens in [config/config.yaml](config/config.yaml)) are compressed by the evaluated summarizer (`gpt-6-luna`; Claude Haiku 5.5 in Anthropic mode) before chunking + embedding. The summary — not the raw text — is what gets embedded and stored on `chunks.text`; `documents.file_path` still points at the original so citations resolve back to source.

**Designed to keep** (per the current prompt):

- Named entities (countries, regions, companies, products, people, regulations, dates, monetary amounts, measurements)
- Conceptual categories (industries, sectors, technologies, materials, processes, frameworks)
- Relationships between entities (X causes Y, X is part of Y, X exports Y, etc.)
- Numerical specifics tied to a named thing
- Intelligence-bearing fragments rendered as standalone sentences: **Events** (with dates), **Claims** (with source attribution), **Findings**, **Risks**, **Insights**

The prompt lives in `document_summarize` at [prompts.py:711-792](backend/app/services/prompts.py#L711-L792). After editing, **bump `_DOC_SUMMARY_PROMPT_VERSION`** at [pipeline_llm.py:1518](backend/app/services/pipeline_llm.py#L1518) to invalidate the on-disk summary cache so old summaries get regenerated under the new rules.

## Summarization model comparison

The summarizer model is the dominant cost driver of ingestion, so we benchmarked several candidates on the **evaluated (near-lossless) summarizer** path. *This benchmark predates the GPT-6 and Claude 5.5 models; the presets now use `gpt-6-luna` (OpenAI) and Claude Haiku 5.5 (Anthropic) for these tasks, which were not part of it.*

**Test set** — 3 representative real-world documents, one from each of the corpora YEGI targets:

- **EDGAR** — a SEC annual-report filing (10-K), ~147K tokens (dense financial tables + MD&A).
- **DailyMed** — an FDA structured drug label, ~17K tokens (clinical/regulatory prose).
- **Web** — a public industry report (IEA-style market outlook), ~98K tokens.

Total **261,984 source tokens → 24 windows** of 12K tokens each, `eval_rounds=3`. Metrics:

- **Compression** = `1 − summary_tokens / source_tokens` (higher = more redundancy removed; the goal is dedup, *not* data loss).
- **Evaluator pass** = fraction of windows whose summary satisfied the strict 12-question, source-derived preservation check within the 3-revision budget (a self-graded proxy for fidelity).
- **Corpus est.** = projected cost on a ~4.84M-token corpus.

| Model | Provider | Cost (3 docs) | Corpus est. | Compression | Evaluator pass | Verdict |
|---|---|--:|--:|--:|--:|---|
| gpt-4.1 | OpenAI | ~$6.5 † | ~$120–150 | high | baseline | Original. Strong, but ~6–7× the cost of mini. |
| gpt-4o-mini | OpenAI | ‡ | ~$11 | — | — | Cheapest, but **rejected**: weaker instruction-following, drops the required section structure. |
| **gpt-4.1-mini** | **OpenAI** | **$1.04** | **~$20** | **67%** | **17/24 (71%)** | **✅ Best** — cheap, faithful, compact, no truncation. |
| gpt-5.4-mini | OpenAI | $4.33–4.75 | ~$80–88 | 19–29% | 13–17/24 | Verbose; ~4× the cost with **no fidelity gain** over 4.1-mini. |
| Haiku 4.5 | Anthropic | $6.70–7.28 | ~$135 | 18–36% ¶ | 4–8/24 | **Worst**: expands output (larger than source on some docs), lowest fidelity, rate-limit-bound. |
| Claude Sonnet 4.6 | Anthropic | ‡ | ~$120 | ~48% (full corpus) | works well | Former Anthropic-mode default — solid, but Anthropic-tier priced. |

† estimated (not run head-to-head on the 3 docs). ‡ not part of the 3-doc benchmark: gpt-4o-mini was ruled out earlier for weaker instruction-following; Sonnet 4.6 is validated by a full end-to-end Anthropic-mode corpus run (~48% compression, works well). ¶ negative compression (summary *larger* than source) on 2 of 3 docs once output caps were raised — the revise-to-add loop makes Haiku bloat rather than summarize.

Summarization also uses **provider prompt caching** — the 12K source block is cached and reused across each window's summarize / question-gen / revise calls (OpenAI's automatic prefix cache at 0.5×; Anthropic's explicit `cache_control` at 0.1× read), which cuts summarizer input cost. This runs automatically in both `prune-expand` and `register-documents`.

### Recommendation

**For the best results, pair the cheap evaluated summarizer** (the benchmark's pick was `gpt-4.1-mini`; the presets now use `gpt-6-luna`) **with the full-text chunk workflow** on the downstream stages:

```bash
# Ingest: summary chunks (evaluated summarizer) for cheap vector retrieval + embedding,
# AND verbatim full-text chunks so extraction runs against the complete source.
uv run python -m backend.app.cli register-documents --full-text-chunks --input source_documents/<corpus>

# Downstream stages mine the verbatim full-text chunks (not the compressed summary):
uv run python -m backend.app.cli enrich-time        --from-fulltext
uv run python -m backend.app.cli extract-entities   --from-fulltext
uv run python -m backend.app.cli generate-artifacts --from-fulltext
```

Why this combo wins: gpt-4.1-mini produces near-lossless, section-structured summaries at ~1/6–1/7 the cost of gpt-4.1 — ideal for the embedded/retrieved layer — while `--full-text-chunks` + `--from-fulltext` run entity extraction, temporal enrichment, and artifact generation against the **complete original text** instead of the compressed summary, maximizing extraction fidelity. **Trade-off:** full-text chunks increase DB size — mind the 500 MB Supabase free-tier cap and smoke-test with `db-size` before a full run. (Anthropic-only mode runs the summarizer on Claude Haiku 5.5; embeddings are always OpenAI.)

## Usage guide

### 1. Clone + install

```bash
git clone https://github.com/vvr-rao/your-end-to-end-graphrag-implementation
cd your-end-to-end-graphrag-implementation
uv sync
```

Requires Python 3.12 and [uv](https://github.com/astral-sh/uv). Frontend separately needs Node 18+ (only needed for local UI dev, not deployment).

### 2. Configure secrets + tuning

```bash
cp .env.example .env
cp config/config.example.yaml config/config.yaml
cp config/models.example.yaml config/models.yaml
```

Fill `.env` with:

| Var | Required | How to get it |
|---|---|---|
| `DATABASE_URL` | yes | Supabase → Project Settings → Database → **Session pooler** URL (don't use the direct `db.*.supabase.co` URL — IPv6-only) |
| `OPENAI_API_KEY` | yes, except in DeepInfra mode | https://platform.openai.com/api-keys |
| `BEARER_TOKEN` | yes, at least 32 characters | `python3 scripts/new_token.py` writes a fresh one into `.env` without showing it (without Python: `docker run --rm -v "${PWD}:/w" -w /w python:3.12-slim python scripts/new_token.py`). The setup command does this for you. CHAT, INGESTION, `render-init` and `deploy_smoke.py` refuse the example's placeholder or a shorter token. On Render, 10 wrong tokens from one address within a minute block it for 5 minutes (the address is read from `CF-Connecting-IP`, else the last `X-Forwarded-For` entry; the log names the header) |
| `GROQ_API_KEY` | optional | Only needed for the Groq + OpenAI preset (`match_dedup` and `table_lookups` on Groq) |
| `ANTHROPIC_API_KEY` | optional | Only needed for the anthropic-only chat preset (`config/models.anthropic.example.yaml`). That preset still needs `OPENAI_API_KEY` for embeddings |
| `DEEPINFRA_API_KEY` | optional | Only for the DeepInfra/Qwen preset (`config/models.deepinfra.example.yaml`): chat and embeddings |
| `DEEPINFRA_FLASH_MODEL` | optional | Not a secret: the dedicated deployment's model id (Qwen3.8-27B by default), printed by `scripts/deepinfra_deploy.py create` |
| `RENDER_API_KEY` | optional | Only needed for Render deploy — https://dashboard.render.com/u/settings#api-keys |

`pgvector` must be enabled in Supabase: Dashboard → Database → Extensions → toggle on **vector**.

#### Tuning throughput (`concurrency`) — the single biggest lever on wall time

**In a run of `cli ingest` (and the web app) this is automatic, and only your
LLM account's limits and this machine decide it.** There is no concurrency
setting: not in Settings, not in `config.yaml`, not per run.

- **At plan time** YEGI sends one tiny request per model the run uses (a few
  tokens, recorded in the run's spending ledger as step `plan`) and reads the
  limits from the reply: TPM and RPM for OpenAI; input and output tokens per
  minute and RPM for Anthropic; TPM for Groq (Groq's request headers count a
  day, not a minute, so they are never used); requests at once and TPM for
  DeepInfra's serverless models (from its account endpoint).
- **Each step starts** at about **70%** of those limits: with the seconds and
  tokens per request measured on earlier runs (saved after every step in
  `request-shapes.json` in the cache folder), or, before anything was measured,
  with the probe's own round trip, which is short, so the start is low.
- **While the step works**, every reply is timed and its tokens counted, and its
  rate-limit headers are read. While at least 30% of the minute's limit is left
  the number rises, half the remaining way per round of replies, towards what
  70% of the limit allows with the requests measured so far. It falls only when
  the provider says less than 10% is left (a quarter fewer) or refuses with 429
  (half as many, and none before its `Retry-After`). A model whose limits could
  not be read, and DeepInfra's serverless models (which send no headers), start
  at 1 and add one per round of replies until a 429.
- **A rented GPU** (Modal, a DeepInfra deployment) never answers 429: it queues.
  Its number starts at 1 and follows throughput, tokens per second across all
  replies, one round at a time: half as many again while throughput rises by 5%
  or more; back to the best level when it stops rising (one more try higher
  after 10 rounds there); fewer when replies take twice as long as at the best
  level or a request times out. The server's own most at once (vLLM
  `max_num_seqs`, a deployment's `max_concurrent_requests`) is the ceiling. A rate-limit refusal is retried without
  counting as a failed attempt; only after an hour
  (`defaults.retries.rate_limit_patience_seconds` in models.yaml) does the step
  stop, and the run is then **paused**, not failed.
- **This machine** bounds it only where it must: memory (the container's limit
  when it has one; 4 MB per request, 16 MB for very large replies), CPUs (48
  requests per CPU), and DeepInfra's own requests at once. Database
  connections bound only the steps that hold one while waiting for a reply
  (eval-questions, data table queries): the server's free connections (less
  10). extract-entities and generate-artifacts hold no connection during an LLM
  call, so connections never limit them. `database.pool_size + max_overflow`
  pin the pool only on a pooled server (Supabase, a `*pooler*` host, port 6543,
  or `database.pooled: true`); the compose Postgres allows 300 connections.
  That is the most a step's workers can send.

The plan lists, per step, where it starts and how far it may rise, for example
`class_proposal: 14 at first, limited by gpt-x TPM 2M at 70%; up to 96 while the
provider says there is room (CPUs: 2)`. The run page shows each step's wall
time and, for the working step, how many are in flight, the number allowed now,
the measured seconds and tokens per request, 429s and any lowering; each step's
record is kept in the run folder as `requests-<step>.json`.

Commands you run by hand, outside `cli ingest`, keep their own `--concurrency`
flags and built-in defaults; `scripts/tpm_check.py` suggests values for them.
The rest of this section is about those hand-run commands.

Every LLM-bound stage has its own concurrency, because the stages run on
different models with very different rate limits. In `config/config.yaml`:

```yaml
concurrency:
  summarization: 32        # register-documents + prune-expand summarizer
  entity_extraction: 32    # extract-entities
  artifact_generation: 32  # generate-artifacts, regenerate-stale-artifacts
  table_mining: 32         # prune-expand --tables (one LLM call per table)
  evaluation: 8            # evaluate-queries, eval-questions (questions at once)

expansion:
  max_concurrent_llm_calls: 4   # Stage 1/2 of prune-expand — LEAVE LOW (see below)
```

**Overriding per run.** Most commands take a single `--concurrency N`:

```bash
uv run python -m backend.app.cli extract-entities --concurrency 48
```

`prune-expand` and `build` take **three separate flags**, because they drive
three stages on models with different rate limits — one shared flag would
re-create the conflation these knobs exist to remove:

```bash
uv run python -m backend.app.cli prune-expand --input <MERGE> --documents <DOCS> \
  --summarization-concurrency 32 \
  --table-mining-concurrency 32 \
  --expansion-concurrency 4        # keep LOW: large class_proposal replies vs your TPM limit
```

Both print what they resolved, so the value is never a mystery mid-run:

```
[llm] concurrency: summarization=32 expansion(stage1/2)=4
[table-mining] concurrency = 32
[extract-entities] concurrency = 32
```

| Command | Flags |
|---|---|
| `prune-expand`, `build` | `--summarization-concurrency`, `--table-mining-concurrency`, `--expansion-concurrency` |
| `register-documents`, `extract-entities`, `generate-artifacts`, `regenerate-stale-artifacts`, `evaluate-queries`, `eval-questions` | `--concurrency` |
| `merge`, `enrich-time`, `query` | none needed (no LLM fan-out) |

Wall time scales close to linearly with these. A 1.6M-token corpus took **~4
hours** to summarize at concurrency 4 and is **~25 minutes** at 32:

```
1,600,000 tokens / 11,500 per window  = ~139 windows x 9 sequential calls
concurrency  4:  1251 calls /  4  = 313 rounds  ~ 3.2 h
concurrency 32:  1251 calls / 32  =  39 rounds  ~ 24 min
```

**Cost is unchanged by concurrency** — the same tokens are sent either way.
Higher values do slightly reduce the prompt-cache hit rate (measured 69% → 49%
going from 4 to 32, roughly +2% spend), which is negligible against the time
saved.

**Three knobs, three different constraints.** They are not interchangeable:

| Knob | Bound by | Default | Why |
|---|---|---|---|
| `concurrency.table_extraction` | **memory** | 1 | One subprocess per PDF (~152 MB measured). Serial extraction is often the single biggest time cost: 18 PDFs at 1 ≈ 100 min. |
| `chunking.streaming_batch_size` | memory (cheap) | 8 | Holds N documents' text (~50 MB at 16) — and **caps effective concurrency**. |
| `concurrency.summarization` etc. | **provider rate limit** | 32 | Measured at ~0.5% of a 10M TPM tier; rarely the constraint on tier 3+. |

The default of 1 for table extraction is deliberate, not an oversight: the
in-process extractor accumulated heap fragmentation and reliably OOMed partway
through a corpus, which is why each PDF now runs in its own subprocess. Raise it
only against measured free memory — and note that on a **swapless** machine an
over-commit is a hard kill mid-run, not a slowdown.

**Check your actual limits** — don't guess:

```bash
uv run python scripts/tpm_check.py
```

It reads OpenAI's own `x-ratelimit-*` response headers (one ~10-token probe per
model), reads **this machine's free memory and whether it has swap**, and prints
a concrete suggestion for every knob above — rate-limit-bound and memory-bound
alike. Pass a documents directory and it also sizes `streaming_batch_size`
against the corpus. Measured on a tier-4 account running at concurrency 32:
**~0.5% sustained TPM utilisation and zero burst pressure** on the token bucket
— on tier 3+ the provider limit is almost never what's slowing you down.

**Concurrency buys speed, not savings.** It's worth being explicit, because a
tuning knob usually implies a cheaper bill: raising it sends the *same* tokens
in less time. Total cost is unchanged, and in practice ~2% higher, because more
parallelism slightly lowers the prompt-cache hit rate.

**Sizing it for your tier.** The constraint is tokens-per-minute:

```
concurrency x tokens_per_call x (60 / seconds_per_call)  <  your model's TPM
```

At 32 concurrent with ~20k tokens per ~60s call that is ~640k TPM — about 6% of
a 10M TPM tier. Guidance:

| OpenAI tier | Suggested | Why |
|---|---|---|
| Tier 3+ (≥2M TPM) | 32–64 | Plenty of headroom; this is where the 8× win is |
| Tier 1–2 | 4–8 | Several large concurrent calls throttle and time out |

**Do not raise `expansion.max_concurrent_llm_calls` to match.** It drives
`class_proposal`, one large call per chunk (measured on `gpt-4.1` with replies
up to 32,768 tokens against a ~2M TPM tier: at 32 concurrent that is ~1.3M TPM,
close enough to the ceiling to throttle).
4–8 is correct there. That coupling is exactly why the knobs are separate.

Every command takes `--concurrency N` to override for one run (except
`prune-expand`, which is config-only) and prints the resolved value on startup:

```
[extract-entities] concurrency = 32
```

Two related knobs worth knowing:

- **`chunking.streaming_batch_size` (default 8) — this caps concurrency, and is
  usually the real limit.** It is how many *documents* are summarized at a time,
  and batches are a hard barrier: only the current batch's windows exist, so

  ```
  effective concurrency = min(concurrency.summarization, windows in this batch)
  windows per batch    ≈ streaming_batch_size × ~2.5 windows/doc
  ```

  At batch 8 that is ~20 windows — so **`concurrency: 32` leaves 12 slots idle,
  and raising concurrency further does nothing.** Measured on a 30-document
  corpus: 13 of 32 slots unused. Memory cost is small (~50 MB at 16 documents),
  so 16–32 is usually right above 2 GB free. Size it for your corpus with
  `uv run python scripts/tpm_check.py <documents-dir>`, which prints the table.

  Batches are sequential, so a batch also runs at the speed of its **slowest**
  document — one 60k-token file holds up the other seven.
- `summarization.eval_rounds` (default 3) — each round adds an evaluate +
  revise call per window (~9 calls total at 3). Dropping to 2 is ~22% fewer
  calls, but trades away summary fidelity, which is the point of the evaluated
  summarizer. Tune concurrency first.

### The whole pipeline in one run (`ingest`)

`ingest` runs the steps below in order, checks what each one produced, and continues after a kill, a restart or a provider error without paying twice for a saved reply. CHAT keeps answering from the old graph until the new one is complete.

Save conversations in a database of their own first, because a run replaces the graph database as a whole. Set `CONVERSATIONS_DATABASE_URL` in `.env`, then:

```bash
uv run python -m backend.app.cli conversation setup

# Show the plan. Nothing is stored or paid for.
uv run python -m backend.app.cli ingest plan --documents path/to/docs --core-only --choose-for-me

# The rules decide what you do not say; the run pauses at the amount you authorize.
uv run python -m backend.app.cli ingest start --documents path/to/docs --ontology my.owl --choose-for-me --max-cost-usd 20

# Without --choose-for-me you are asked for every choice.
uv run python -m backend.app.cli ingest start --documents path/to/docs --structured-data path/to/tables --ontology my.owl
```

`--testset <file>.json` evaluates the finished graph with a test set: each question is asked and answered (`eval-questions --answer`, paid and in the estimate), and the report is saved as `evaluation-questions.json` in the run's folder, which the run's page shows.

| Command | Use |
|---|---|
| `ingest status [RUN]` | The runs, or the steps, results and spending of one |
| `ingest approve [RUN]` | Approve what the run waits for: the ontology, the chosen subset, the test run, a long pause. Changes saved in Protégé are found; `--apply-edits` applies them |
| `ingest reject-test [RUN]` | Reject the test run's results: they are discarded and the test runs again (change the run's settings first if you want it different) |
| `ingest resume [RUN]` | Continue after a pause, an error or a kill. `--max-cost-usd` sets a new limit for the whole run. `--redo-prebuilt`: for a prebuilt ontology's build waiting at `review-prebuilt`, filter, describe (paid) and check its classes again from the saved expansion |
| `ingest resolve [RUN]` | Requests whose reply never came: say whether the provider billed them |
| `ingest preview-again --outlier-sigma 1.5` | Choose the subset again before approving it |
| `ingest pause`, `ingest cancel` | Stop after the replies being written, or end the run and remove its copy |
| `ingest status RUN`, after a run | Also the statistics of the graph: classes (and how many are new), entities, concepts, relationships, entities and concepts per chunk, and chunks without any. They are saved as `statistics.json` in the run's folder, with the cost, and, with `LANGSMITH_API_KEY` set, uploaded once at the end of the run |
| `ingest rollback RUN` | Give CHAT the graph from before the newest run |

- **Rules of `--choose-for-me`:** up to 50 documents and 2 million tokens, the ontology is expanded from all documents; above either, from a chosen subset. Classes are never removed unless you choose `--ontology-mode prune-expand`. The limits are in `choose_for_me` in `config.yaml`.
- **Reviews:** a run waits for you at every review (the merged and the expanded ontology, the subset, the test run, the table metadata and table classes), also with `--choose-for-me`; the plan lists them. `--accept-ontologies` with `--choose-for-me` lets only the ontology reviews (merged, expanded, and new classes from tables) pass without you. The run log names who approved each review: the user in the browser, the user in a terminal, Claude Code for the user (its skills approve with `--claude-code`), or "a command without a terminal" when that is all that is known; or why it passed without a person.
- **Test run:** a corpus of more than five documents (or with more than one table) is first tried with five. When those are at least half the corpus (`ingestion.test_in_working_copy_from`, 0.5), the test runs in the run's working copy and the full run continues from it, so their work is not paid for again; otherwise it runs in a separate database, which is removed afterwards. Results made with other settings are never continued from: when the run's plan or settings (other than requests at a time) change after the test, or you reject the test, its results are discarded (with the working copy, when the test ran there) and the test runs again; replies to identical requests are reused, so an unchanged rerun costs nothing.
- **Estimate:** the plan shows what the run will probably cost, with a low and a high figure for each step. It comes from the token counts of earlier builds and the prices of the models you chose, and your own finished runs correct it. Nothing is sent to a provider for it.
- **Spending limit:** only `cli ingest` enforces one for the whole run. The older commands (`prune-expand`, `extract-entities`, `generate-artifacts`, ...), run by themselves, have only the cap of their own step, where they have one; it is checked after money is spent and does not count embeddings or PDF table reading. In a run, every paid request, including retries, embeddings, PDF tables and test questions, reserves the most it can cost before it is sent. A run therefore pauses before its limit, and near the limit it works more slowly, because fewer requests fit at a time. You are asked for it after the estimate, with and without `--choose-for-me`, or give it with `--max-cost-usd`. `ingestion.max_cost_usd` in `config.yaml` is the suggested answer, and is used when a script starts the run. `--no-cost-limit` runs without one (not with `--choose-for-me`). `ingestion.stage_limits_usd` limits single steps.
- **Requests without a complete reply** (none came, or it broke off): the provider may have billed them, so their reservation stays held. `ingest resolve` lists them; check your usage at the provider, then add `--charged` or `--not-charged`. Requests to a rented GPU are paid for by its hours, so they are never listed.
- **Prices** are in `backend/app/services/prices.py`. Add or correct one under `prices:` in `models.yaml`. With a limit, a model without a known price is refused; without one, its cost is shown as unknown, never as $0. A rented GPU is counted: see below. Questions asked in CHAT are not part of a run.
- **Source folder:** only `.pdf` and `.txt` files are read; every other file is listed as unsupported, and hidden files are skipped. A link is followed only when it leads inside the documents folder or a folder in `ingestion.source_roots`; one leading anywhere else is listed as "outside the approved folders" and never read, also when it is changed during the run. A corpus of more than 40 files or 200 MB is not opened file by file before the run: a sample of that size (`ingestion.sample`), spread over kinds and sizes and always with the largest file, is read, and the tokens of the rest are estimated with a margin. The run remembers the folder's drive and a few of its files, and pauses when the drive is unplugged, the folder is empty, or another folder has taken its place, instead of treating it as an empty corpus. A network share or a Docker Desktop folder mounted again gets another device number, and the run pauses too; if it is the same folder, `ingest resume RUN --accept-folder` continues once the files it was recognised by have the same size and content.
- **Readiness:** before a run starts, the plan shows the CPUs and memory (the container's limit when there is one, otherwise this machine's), whether the memory the run needs fits, the free disk space for the run folder and the cache, and the request settings. A run that does not fit in memory or on the disk does not start; `--start-anyway` tries regardless. Documents are loaded in batches of `chunking.register_batch_text_mb` of text (64), and PDFs are read page by page, so a corpus larger than memory can be loaded.
- **Memory during a run:** memory in use is usage minus the file cache the kernel can free; shared memory and pages being written count as in use. At 80% of the memory limit the next steps make half as many requests at a time, and also, in a cgroup v2 container, when work waited for memory more than 10% of the last ten seconds (`stall_avg10`); at 90% the step stops after the replies it waits for and the run pauses, before the system kills it (`ingestion.memory_pressure`). A step the system kills is called out of memory only when the container's count of out-of-memory kills says so; otherwise the cause is reported as unknown. Either way it is tried once more with half as many requests.
- **Databases:** a run needs a server on which it can create databases, with room for a second copy of the graph, and a third during a test run. Where that is not possible (Supabase), the graph is written in place and CHAT answers "updating" until it is complete.
- **A rented GPU (DeepInfra mode):** the run rents it itself, and only after you approve that rental. CHOOSE FOR ME, a preset or credit at the provider is not an approval. When a step needs it, the run stops and shows the provider, GPU, rate per hour, start-up time, expected and longest time, the most it can cost and how it is shut down; `ingest approve` (with `--gpu-hours` for a different longest time) rents it. The most it can cost, shutdown included, is reserved from the spending limit before it is created, and the cost of its time is settled after the provider confirms it is gone.
  - It is recorded under a tag `yegi-<installation>-<run>-<rental>` with a fixed deadline before it is created, so a crash at any moment leaves something the next session finds and stops. It is released after the last step that needs it, and on pause, cancel, failure, a budget stop and at its deadline. If a provider does not confirm the stop, the run says so, shows how to stop it by hand, and the rental stays marked running. Resuming never rents again without a new approval.
  - During a review the GPU waits `ingestion.gpu.review_idle_seconds` (300; 0 = release at once), then is released.
  - **Modal** stops itself at the deadline, also when this computer is off. Needs `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` in `.env`; the ingestion image includes Modal's client (from source: `uv run --with "modal>=1.0"`).
  - **DeepInfra** has no expiry of its own, so it is rented only while the watchdog runs: a small scheduled Modal function that deletes this installation's deployments past their deadline, whose run stopped answering, or that no run recorded, and touches nothing else. Deploy it once with `docker compose run --rm ingestion python scripts/modal_watchdog.py deploy` (from source: `uv run --with "modal>=1.0" python scripts/modal_watchdog.py deploy`); `... status` shows its last check.
    - **Your DeepInfra key is copied to Modal.** The watchdog runs on Modal, not on your computer, so it needs the key there to delete deployments. You put the key in `.env` only; `deploy` reads it from there and stores it in your Modal account as the secret `yegi-deepinfra`, replacing an older copy (deploy again after changing the key). The script does the copying: the key is never printed, logged, written to a file or put on a command line, and error messages are shown with it blanked out, so neither you nor an AI assistant running the command sees it. To give the watchdog a key of its own, which you can revoke without touching your main one, set `DEEPINFRA_WATCHDOG_API_KEY` in `.env`; it is copied instead. `deploy --keep-secret` leaves the Modal secret as it is (for one you made in the Modal dashboard yourself).
    - Without the watchdog, `ingest approve --unprotected` rents one anyway for that rental only (a power or network failure can then leave it billing); `ingestion.gpu.hard_cap: true` forbids that. An unprotected GPU is released as soon as a review starts.
  - If DeepInfra has no capacity or refuses, the run asks to approve the next provider (Modal). Dedicated tasks never move to serverless models, except `alias_judge`.
  - `ingest status` lists the GPUs, their cost so far and their deadline. `scripts/gpu_provision.py` still rents one by hand for the older commands.

### 3. Build the ontology

Drop your source ontologies in `source_ontologies/` (any combination of `.owl`, `.rdf`, `.ttl`, `.zip`). Two CLI paths:

`core_ontologies/domain_concepts.owl` (v2) is the concept layer for finance, pharma and manufacturing / supply chain. It keeps three things apart: **types** (`rdfs:subClassOf` only for "is a kind of": Maintenance is a Process), **topics** (concept areas such as Financials or Transportation, nested with `skos:broader`), and **membership** (`dc:inConceptArea`, an annotation, so Port is in both Transportation and Logistics without being a kind of either). `conceptTerm` phrases route questions; `skos:altLabel` holds true synonyms only. Renamed or split concepts are listed in `domain_concepts_migration.json` beside it.

```bash
# Deterministic merge (no LLM cost). Combines multiple input ontologies.
# NOTE: you HAVE TO import the VIAO ontology - core_ontologies/viao_intelligence_artifact_ontology_v2.owl
# Strongly recommend you also import the other core ontologies as they are handled especially well and cover areas like people, time, geographies

#EXAMPLE FROM FINANCE DOMAIN
uv run python -m backend.app.cli merge \
  --ontology source_ontologies/core_ontologies/viao_intelligence_artifact_ontology_v2.owl \
  --ontology source_ontologies/core_ontologies/foaf.rdf \
  --ontology source_ontologies/core_ontologies/org.ttl \
  --ontology source_ontologies/core_ontologies/geography_ontology.owl \
  --ontology source_ontologies/core_ontologies/time.ttl \
  --ontology source_ontologies/core_ontologies/skos.rdf \
  --ontology source_ontologies/core_ontologies/domain_concepts.owl \
  --ontology source_ontologies/finance_ontologies/prod.rdf.zip

#EXAMPLE FROM PHARMA DOMAIN
#OCRe has no stated license and is not part of this repo. If you may use it, fetch it
#once (BIOPORTAL_API_KEY in .env, or add --file <your copy>):
uv run python source_ontologies/fetch_ontology.py pharma --accept-license
uv run python -m backend.app.cli merge \
  --ontology source_ontologies/core_ontologies/viao_intelligence_artifact_ontology_v2.owl \
  --ontology source_ontologies/core_ontologies/foaf.rdf \
  --ontology source_ontologies/core_ontologies/org.ttl \
  --ontology source_ontologies/core_ontologies/geography_ontology.owl \
  --ontology source_ontologies/core_ontologies/time.ttl \
  --ontology source_ontologies/core_ontologies/skos.rdf \
  --ontology source_ontologies/core_ontologies/domain_concepts.owl \
  --ontology source_ontologies/downloaded/pharma/OCRe.rdf \
  --ontology source_ontologies/pharma_ontologies/hp.owl

#EXAMPLE FROM SUPPLY CHAIN/GLOBAL GEOPOLITICS
uv run python -m backend.app.cli merge \
  --ontology source_ontologies/core_ontologies/viao_intelligence_artifact_ontology_v2.owl \
  --ontology source_ontologies/core_ontologies/foaf.rdf \
  --ontology source_ontologies/core_ontologies/org.ttl \
  --ontology source_ontologies/core_ontologies/geography_ontology.owl \
  --ontology source_ontologies/core_ontologies/time.ttl \
  --ontology source_ontologies/core_ontologies/skos.rdf \
  --ontology source_ontologies/core_ontologies/domain_concepts.owl \
  --ontology source_ontologies/manufacturing_supplychain_ontologies/OntoCAPE_domain+ontology.zip

# prune-expand and expand-only shorten long class descriptions themselves (once per
# class and model); --no-summarize-descriptions skips it.

# LLM-driven prune-expand against a document corpus.
# Drops classes the corpus doesn't reference; proposes new classes for
# concepts that aren't yet represented. Output is standard OWL.
uv run python -m backend.app.cli prune-expand \
  --input output_ontologies/v<TS>-merge/ \
  --documents source_documents/<your-corpus>

# Same, but ALSO extract tables from every PDF in the corpus (Phase 2a).
# Writes table JSON-LD to <output>/tables/<sha>.jsonld for later DB ingestion.
uv run python -m backend.app.cli prune-expand \
  --input output_ontologies/v<TS>-merge/ \
  --documents source_documents/<your-corpus> \
  --tables
```

Each subcommand writes a new versioned folder and never changes its input: `output_ontologies/v<UTC-timestamp>-<subcommand>/` containing `merged.owl` (Protégé-readable), `merged.json` (canonical re-loadable form), `manifest.json`, `stats.json`, and `llm_audit.jsonl`.

Hand-suggesting additional classes via `--suggested-new-classes`:

```bash
cp suggested_new_classes.example.json suggested_new_classes.json
# Edit the JSON to list any classes you want minted even if no chunk surfaces them.
uv run python -m backend.app.cli prune-expand \
  --input output_ontologies/v<TS>-merge/ \
  --documents source_documents/<your-corpus> \
  --suggested-new-classes suggested_new_classes.json
```

Protect your in-house ontologies from prune by listing their IRI prefixes under `ontology.protected_iri_prefixes` in `config/config.yaml`.

### 4. Initialize the database

```bash
# Apply Alembic migrations, then import the ontology with embeddings.
# 'replace' mode wipes the 4 ontology tables first (safe — refuses if
# dependent tables like entities/artifacts are non-empty).
uv run python -m backend.app.cli db-init \
  --input output_ontologies/v<TS>-prune-expand --mode replace --yes

# Read-only inspection
uv run python -m backend.app.cli db-status
uv run python -m backend.app.cli db-size
```

### 5. Ingest documents

```bash
# Smoke-test with 5 docs first. --no-mine-aliases skips the automatic
# synonym refresh, which always rescans the whole corpus (see below).
uv run python -m backend.app.cli register-documents \
  --input source_documents/<your-corpus> --limit 5 --no-mine-aliases

# Full corpus
uv run python -m backend.app.cli register-documents \
  --input source_documents/<your-corpus>

# Same, but also load any pre-extracted table JSON-LD from
# prune-expand --tables as StructuredTable artifacts
uv run python -m backend.app.cli register-documents \
  --input source_documents/<your-corpus> --tables

# Also store verbatim FULL-TEXT chunks (kind='fulltext') alongside the
# default summary chunks — better retrieval recall + exact citations, at
# the cost of DB size. Prereq for the downstream --from-fulltext flag.
# See "Full-text vs summary chunks" below. Smoke-test + check db-size first.
uv run python -m backend.app.cli register-documents \
  --input source_documents/<your-corpus> --full-text-chunks
```

A successful ingest ends by re-mining corpus synonyms into `graphrag.term_aliases`
(free, no LLM, ~1 min per 2,500 chunks) so brand/generic pairs and acronym
expansions in the new documents are immediately searchable — see
**[Identity Layer](#identity-layer)**. `update-document` and `delete-document`
refresh it too. A document that is already complete is skipped; one left without its
chunks by a killed run is completed; one that was deleted is restored. Inspect what was found, or refresh by hand, with:

```bash
uv run python -m backend.app.cli mine-aliases --dry-run --show 40   # writes nothing
uv run python -m backend.app.cli mine-aliases                       # populate/refresh
```

### 6. Enrich time

No LLM, no cost — regex + calendar math. Detects year/quarter/month/day mentions in every chunk, mints parent + gap-fill `time_instances`, and wires chunks via `time:inPeriod` edges.

```bash
uv run python -m backend.app.cli enrich-time
```

### 7. Extract entities

Per-chunk LLM call (`gpt-6-luna`; Claude Haiku 5.5 in Anthropic mode) that mints `Entity` rows tied to existing `OntologyClass` rows. Required before `generate-artifacts` so artifacts can be entity-grounded.

```bash
uv run python -m backend.app.cli extract-entities --max-cost-usd 1.0

# Mine the verbatim FULL-TEXT chunks instead of the summary chunks (see the
# --from-fulltext note under "Full-text vs summary chunks" below). Requires the
# corpus to have been ingested with register-documents --full-text-chunks.
uv run python -m backend.app.cli extract-entities --from-fulltext --max-cost-usd 1.0
```

### 8. Generate intelligence artifacts

```bash
# Per-chunk Claims + Findings + Observations + Events (single LLM call
# per chunk) and per-doc Summaries. Default flow, gpt-6-luna.
uv run python -m backend.app.cli generate-artifacts --max-cost-usd 2.0

# Opt-in cross-cluster synthesis (gpt-6.1-terra — more expensive)
uv run python -m backend.app.cli generate-artifacts --type Insight
uv run python -m backend.app.cli generate-artifacts --type Recommendation

# Generate artifacts from the verbatim FULL-TEXT chunks instead of summary chunks
# (more complete, ~more LLM calls + rows). Needs register-documents --full-text-chunks.
uv run python -m backend.app.cli generate-artifacts --from-fulltext --max-cost-usd 2.0
```

#### Hierarchical rollups (`--rollup`)

Rollups **consolidate near-duplicate artifacts** into new, higher-level "rollup" artifacts so a query can hit one merged artifact instead of scattering across a dozen redundant leaves. The originals are always **kept** — a rollup is purely additive, linked to its children via `viao:referencesArtifact`, and it **inherits its children's entity links** (`assertsAbout`) so it's reachable through the same graph walk as its leaves.

Merging is **lossless — duplicate removal only**: after each merge an LLM checks the merged text for dropped facts and a reviser adds them back (`summarization.rollup_eval_rounds`, default 1; `0` disables).

`Summary` artifacts are **rolled up automatically** during the default `generate-artifacts` run (2 layers, config `summarization.summary_rollup_rounds`). The `--rollup` flag additionally rolls up **all the other types** and can add *more* layers on top (it's additive — re-running adds layers until clusters are exhausted).

```bash
# Roll up ALL artifact types (Claim/Finding/Observation/Event/Insight/Recommendation
# + more Summary layers). Additive; lossless (evaluate->revise loop).
uv run python -m backend.app.cli generate-artifacts --rollup --rollup-layers 2 --max-cost-usd 2.0

# Smoke a single document + one layer first (the merge model is paid)
uv run python -m backend.app.cli generate-artifacts \
  --rollup --rollup-layers 1 --scope-iri "<document IRI>" --max-cost-usd 0.30
```

Rollup flags (all optional):

| Flag | Default | Meaning |
|---|---|---|
| `--rollup` | off | Turn on the clustered-rollup stage after the base artifacts. |
| `--rollup-layers N` | 2 | Hierarchy depth: leaves → L1 → L2 … (additive on top of what exists). |
| `--rollup-threshold F` | 0.35 | Max embedding distance for two artifacts to cluster (smaller = tighter/fewer merges). |
| `--rollup-eval-rounds N` | config (1) | Lossless-merge revise passes per cluster (`0` = merge only, faster, may lose detail). |
| `--rollup-type T` (repeatable) | all except `StructuredTable` | Restrict which artifact types to roll up. |
| `--rollup-min-cluster N` | 2 | Minimum artifacts in a cluster to produce a rollup. |
| `--rollup-max-neighbors N` | 25 | Max same-type neighbors fetched per artifact when clustering. |

### 9. Ask questions

Two modes: `simple_qa` (tight 1-3 sentence direct answer) and `deep_research` (**default** — structured 7-section answer: SPECIFICS → ANALYSIS → ANSWER → CONTRADICTIONS → KEY CLAIMS → COVERAGE IMBALANCE → KEY INSIGHTS).

```bash
# One-shot question (default = deep_research)
uv run python -m backend.app.cli query \
  "What competitors to Ozempic and Wegovy emerged in the GLP-1 weight-loss market by 2025?"

# Comparison across entities — the graph walk pulls in related drugs/trials
uv run python -m backend.app.cli query \
  "Compare the clinical studies of Ozempic versus its competitors. What trials support each drug?"

uv run python -m backend.app.cli query \
  "Compare the side effects of Ozempic against its competitors."

# Temporal reasoning — resolves relative dates against the time hierarchy
uv run python -m backend.app.cli query \
  "What is the most recent clinical study mentioned in the corpus, and when was it?"

# Tight factoid answer
uv run python -m backend.app.cli query --mode simple_qa \
  "What is Ozempic's active ingredient?"

# Override graph BFS depth (default comes from config.yaml qa.hops); --verbose
# prints per-step diagnostics (parsed query, matched seeds, BFS node yield, cost)
uv run python -m backend.app.cli query --hops 4 --verbose \
  "Which GLP-1 drugs are available as an oral formulation?"

# Multi-turn conversation with automatic follow-up resolution
CONV=$(uv run python -m backend.app.cli conversation start | grep '^iri:' | awk '{print $2}')
uv run python -m backend.app.cli conversation turn --conv "$CONV" \
  "What competitors does Ozempic have?"
uv run python -m backend.app.cli conversation turn --conv "$CONV" \
  "Which of them are oral?"   # 'them' resolved against prior turn
uv run python -m backend.app.cli conversation show --conv "$CONV"
```

Or use the React UI / MCP server (see deploy section).

**Keyword (BM25) search is on by default.** Beside the graph walk and vector search, retrieval runs two keyword routes, both plain SQL with no model calls: a corpus-wide BM25 search per probe (one more vote in the rank fusion), and a bridge that brings each summary chunk's full-text source passage into the evidence. An entity's other names (brand/generic names, aliases) count as the same word. On a ~1M-token test corpus (72 questions, two runs) every gold document was found for 52/72 questions vs 42/40 without, and answers ranked higher (answer MRR 0.81 vs 0.70). Both need migration `0016_chunk_keywords`; a database built before it answers without them until `db-migrate` runs (no re-ingest). Turn either off with `qa.keyword_search` / `qa.keyword_bridge`.

**Data tables in the UI and MCP.** When the build loaded structured data, tick **Use data tables** in the UI (remembered per browser), or pass `use_structured_data: true` to the MCP tools `qa_ask` / `conversation_turn`. The evidence then includes the table, the stored query and the rows.

### 10. Automated Evaluation

Supply it a flat file with test questions. Evaluation produces scores for hallucinations, completeness and consistency across multiple runs.

```bash
uv run python -m backend.app.cli evaluate-queries \
  --questions eval_questions/test_questions_websearch_corpus.txt \
  --mode deep_research --runs-per-question 3 \
  --max-cost-usd 10.0
```

The judges run on the `judge_*` models in `config/models.yaml` (`gpt-6.1-terra` in the OpenAI presets, `claude-sonnet-5-5` in Anthropic mode). `--judge-model` swaps in any model for one run: the provider is inferred from the name (`claude-*`, `gpt-*` / `o*`, `org/model` for DeepInfra) or given as `provider:model` (e.g. `--judge-model groq:openai/gpt-oss-120b`); its API key must be set.

### 11. Deploy to Render

#### Deploy to Render and Supabase: the walkthrough

Build the graph on this computer; Render serves CHAT from a Supabase database; a publish sends the graph there.

1. **Supabase project** (free tier is fine): create one at supabase.com and keep its database password.
2. **Extensions**: in the project, Database → Extensions: turn on `vector` and `pg_trgm` (Supabase puts them in the schema `extensions`; that is fine).
3. **The address**: Connect (top of the project page) → **Session pooler** (port 5432, not the transaction pooler on 6543) → copy the URI, put the password in place of `[YOUR-PASSWORD]`. Its user looks like `postgres.<project-ref>`. In `.env`: `YEGI_SERVER_DATABASE_URL=<that URI>`, then `docker compose up -d`.
4. **Check and prepare**: Settings → Ingestion → **Server** shows the server's state (no address, can't connect, password refused, missing extensions, not prepared, needs a migration, OK) with exactly what to do. When it says *Not prepared yet*, press **Prepare the server** (YEGI's migrations; an older server is backed up first). From a terminal: `docker compose run --rm ingestion ingest server-check` and `... ingest prepare-server`.
5. **Render**: deploy CHAT with `render.yaml` (below: "Deploy"). On the backend service set `DATABASE_URL` to the same session pooler address, the provider key(s) of your model preset (`OPENAI_API_KEY` for the default), and leave `MODELS_CONFIG_PATH` unset for the OpenAI preset.
6. **Build the graph here**: New run → GUIDED → step 11 *Where will this graph be used* → *this computer and a server* (the run then respects the server's quota, `server.quota_mb`, 500 MB by default).
7. **Publish**: on the finished run's page, **Check what would be sent**, then **Publish to the server** (below). Ask a question on Render: the answer cites the new graph; conversations made on Render stay.
8. **Something wrong?** **Roll back the server** on the run page (or `ingest server-rollback`) gives CHAT the previous graph.

#### Publish a local graph to the server (`ingest publish-to-server`)

Build and check a graph on this computer, then send it to the server's database (the Supabase behind Render). In `.env`, set `YEGI_SERVER_DATABASE_URL` to the server's **session pooler** address (port 5432), then `docker compose up -d`. Only the ingestion service reads it; it is never shown, logged or saved. Then use the **Publish to a server** panel on a finished run's page, or:

```bash
docker compose run --rm ingestion ingest publish-to-server --dry-run   # what would be sent, its size, every check
docker compose run --rm ingestion ingest publish-to-server             # asks you to type "publish"
docker compose run --rm ingestion ingest server-rollback               # the graph from before the last publish
```

- **Checks first**, nothing written if one fails: an encrypted connection, the same migration version and embedding model on both sides, pgvector and pg_trgm on the server, every table's side known, the size within `server.quota_mb` (Settings → Server, 500 MB by default) with `server.room_share` free, and the OCRe confirmation when the graph has OCRe classes.
- **A backup first**: the server's whole `graphrag` schema, into `backups/` (gitignored). It holds the server's conversations and saved answers: personal data. Keep it private.
- **Graph tables only**: the graph is loaded beside the live one (schema `graphrag_incoming`), counted and checked there, given the old schema's owner and grants, then one short transaction (about a second through Supabase's pooler) switches the schemas and moves CHAT's tables (conversations, saved answers, CHAT settings) into the new one. They are never copied or rewritten. The switch waits at most `server.lock_timeout_seconds` for a query, `server.lock_attempts` times, then gives up with nothing changed.
- **CHAT on the server** keeps answering while the copy loads, notices the new graph on its next question and renews its connections. The replaced graph is kept for Roll back (`server-rollback`, or the button), until the next publish.
- **When two copies do not fit**, the publish is refused unless you choose **replace in place** (`--replace-in-place`): CHAT pauses, the old graph tables are dropped and the new ones loaded. The way back is then `ingest restore-server-backup backups/<file>.dump`.
- The yes is yours: there is no `--yes`. Without a terminal (a script, a skill) the write is refused; type the command yourself, or use the button.
- GUIDED step 11, **Where will this graph be used** (this computer only / this computer and a server), makes a run respect the server's quota; CHOOSE FOR ME uses this computer only.

Two services on Render: a Docker web service (FastAPI + MCP at `/mcp`) and a static site (the React UI). Postgres stays external at Supabase. One CLI command, plus a one-time GitHub App install.

#### One-time GitHub App install

Render needs read access to your repo before its API can fetch from it. If `render-init` errors with `Render API 400: ... unfetchable: https://github.com/...`, the GitHub App isn't installed yet. Two paths — whichever you find faster:

**Path A — install directly from GitHub** (most reliable):
1. Go to https://github.com/apps/render
2. Click **Install** (or **Configure** if it's already there)
3. Pick your GitHub account/org
4. Either "All repositories" or pick this repo
5. Click **Install** / **Save**

**Path B — trigger the OAuth from Render's New-Service flow:**
1. Render dashboard → **New +** → **Web Service**
2. Click the "Connect GitHub" or "Configure GitHub App" button
3. Authorize → install on the repo
4. Don't actually create a service from this page — close the tab once GitHub is connected

#### Deploy

```bash
uv run python -m backend.app.cli render-init
```

One command. Reads `render.yaml` + `.env` + your git origin/branch, creates both services on Render, sets the backend's env vars one at a time (its `DATABASE_URL` from `YEGI_SERVER_DATABASE_URL` in `.env`, the server's database, never `.env`'s own `DATABASE_URL`; `BEARER_TOKEN`, `FRONTEND_ORIGIN`, the preset's provider keys and `MODELS_CONFIG_PATH`; every other variable on the service is left as it is), cross-links `FRONTEND_ORIGIN` ↔ `VITE_API_BASE_URL`, and triggers the first deploys. Idempotent — safe to re-run.

Add `--no-deploy` to create the services without auto-triggering builds.

After ~5-8 min the backend reaches `live`. Open the printed frontend URL → /settings → paste your `BEARER_TOKEN` → /ask.

Check the live backend (the bearer token is read from `.env`, never printed). `--list-only` makes no model calls; the full run asks one document question and one data-table question over REST and over MCP:

```bash
docker compose run --rm ingestion python scripts/deploy_smoke.py --backend https://<backend>.onrender.com --list-only
docker compose run --rm ingestion python scripts/deploy_smoke.py --backend https://<backend>.onrender.com \
  --doc-question "<a question the documents answer>" --table-question "<a question the tables answer>"
```

From source, without Docker: `uv run python scripts/deploy_smoke.py ...` with the same options.

The deployed backend never migrates the database: run `db-migrate` against it first if it was built with older code (`db-status` shows the revision). If a migration is missing, the backend logs `DATABASE CHECK` at startup, `/health` reports `"database": "behind"`, and questions are still answered; an answer that could not be saved comes with `"saved": false` and the reason.

### 12. Monitor, suspend, terminate

```bash
# State of both services + last-deploy status
uv run python -m backend.app.cli render-status

# Tail logs
uv run python -m backend.app.cli render-logs --service backend --since 10m

# Force a fresh build
uv run python -m backend.app.cli render-deploy --service backend --wait

# Pause compute (free-tier hours stop accruing); fully reversible
uv run python -m backend.app.cli render-suspend --all
uv run python -m backend.app.cli render-resume --all

# Same as suspend --all (alias)
uv run python -m backend.app.cli render-takedown --yes

# Delete both services entirely (irreversible — URLs reassigned next render-init)
uv run python -m backend.app.cli render-takedown --hard --yes
```

#### Render Free-tier limits

- **Web service**: 750 instance-hours per workspace per month. Sleeps after 15 min idle; first request after sleep takes 30-60s to wake.
- **Static site**: 100 GB bandwidth + 500 build minutes/month; never sleeps.
- **No free Postgres, Redis, or persistent disks** — Postgres lives at Supabase.

The UI's `LoadingSpinner` switches copy to warn about cold start after 5s.

## LLM provider routing

Task → provider/model map lives in `config/models.yaml`. Defaults (OpenAI-only preset, GPT-6 since 2026-11-25; the Groq + OpenAI preset differs as described below the table):

| Task | Provider | Model |
|---|---|---|
| `chunk_classification` (ontology expansion Stage 1) | OpenAI | `gpt-6-luna` |
| `class_proposal`, `match_dedup`, `concept_grouping`, `document_summarize`, `alias_judge`, `relationship_orphan_check`, `artifact_merge*`, `insight_gen`, `recommendation_gen`, `answer_simple_qa`, `answer_deep_research`, `qa_synthesis`, `table_lookups`, `table_verify`, `table_concept_map`, `table_query_select`, `judge_*` | OpenAI | `gpt-6.1-terra`, `reasoning_effort: none` |
| `table_profile`, `table_refine` | OpenAI | `gpt-6.2-sol` (model default effort) |
| every other chat task (summaries, extraction, entity/relationship checks, question parsing, conversation turns, small judges, table vision) | OpenAI | `gpt-6-luna` |
| `summary_merge`, `summary_merge_evaluate`, `summary_merge_revise` | OpenAI | `gpt-5.4` |
| `embeddings` | OpenAI | `text-embedding-3-small` @ 1024 dim |

Why this split: on a 17-document + 3-table end-to-end run, Terra (no reasoning) built the graph in 32 min / $6.40 against 82 min / $14.59 with Sol on the same tasks, with the same answer accuracy (23/24); only for table profiling/refining did Sol write clearly fuller stored-query catalogs (about 40% more queries). Any OpenAI reasoning-model task accepts an optional `reasoning_effort: none|minimal|low|medium|high|xhigh`; leave it out for the model's default. The earlier gpt-4.1 / gpt-4.1-mini / gpt-4o-mini settings are in the git history of the preset files; model choices quoted elsewhere in this README describe the benchmarks they were measured in.

**Groq + OpenAI preset** (`config/models.groq.example.yaml`, 2026-12-26). The default is OpenAI only. This preset is the same, except for tasks where a Groq model did as well for less. Groq's `openai/gpt-oss-120b` and `qwen/qwen3.8-27b` replayed the OpenAI preset's recorded requests on `examples/live-small`. A task moved to Groq only if both held:
- its agreement with OpenAI reached 0.85 of OpenAI's agreement with itself;
- it cost less than OpenAI for that task.

The result:

- `openai/gpt-oss-120b` (reasoning low): `match_dedup` (0.94 of OpenAI's agreement, a quarter of the cost) and `table_lookups` (same lookups, about 60% of the cost).
- `table_query_select` also passed both tests, but stays on OpenAI: large table catalogs come close to Groq's 131k context.
- Everything else stays on OpenAI. Most tasks agreed well enough but cost more than OpenAI's small models; `qwen3.8-27b` costs $0.80 / $4.00 per million tokens, about 8× `gpt-6-luna`. `chunk_classification` agreed 0.81 (qwen) and 0.61 (gpt-oss) of OpenAI. `llama-3.3-70b-versatile`, the old Groq task, is no longer served by Groq.
- The replay sent 1–5 requests per task, so these are small samples.

**Measured per preset** (live run of `examples/live-small`, 2 documents + 2 tables + 3 questions, on one account, 2026-12-26):

| Preset | Cost | expand-ontology | Test set | Notes |
|---|---|---|---|---|
| `openai` (default) | $0.61 | 303 s | 3/3 | |
| `anthropic` | $1.79 | 243 s | 3/3 | needs a run limit of at least $3: one Opus `class_proposal` request reserves about $1.50 |
| `deepinfra` (serverless) | $0.18 | 113 s | 2/3 | knowledge creation normally on a rented GPU |
| `groq-openai` | $0.76 | about 7 min | 3/3 | measured with 16 tasks on Groq; Groq's 250k tokens a minute held them to 1–2 requests at a time. With the 2 tasks it keeps now, expect about the OpenAI preset's speed and cost |

`OPENAI_API_KEY` is required in every mode except DeepInfra (which needs only `DEEPINFRA_API_KEY` and uses DeepInfra models for every task); `GROQ_API_KEY` is needed only for the Groq + OpenAI preset.

### Provider presets (modes)

The task → provider map is fully config-driven, so you can run the whole pipeline on a single vendor by copying a preset over `config/models.yaml`:

| Preset | Copy command | Keys needed |
|---|---|---|
| **Default** (Groq + OpenAI) | `cp config/models.example.yaml config/models.yaml` | `OPENAI_API_KEY` + `GROQ_API_KEY` |
| **OpenAI-only** | `cp config/models.openai.example.yaml config/models.yaml` | `OPENAI_API_KEY` |
| **Anthropic-only (chat)** | `cp config/models.anthropic.example.yaml config/models.yaml` | `ANTHROPIC_API_KEY` + `OPENAI_API_KEY` |
| **DeepInfra / Qwen** | `uv run python scripts/select_llm_mode.py deepinfra` (substitutes the deployment id) | `DEEPINFRA_API_KEY` + `DEEPINFRA_FLASH_MODEL` (DeepInfra-only: no OpenAI or Anthropic key) |

**Embeddings run on OpenAI** (`text-embedding-3-small` @ 1024 dim) in every preset except DeepInfra — Anthropic has no embeddings API — so the Anthropic-only preset still requires `OPENAI_API_KEY`. The DeepInfra preset embeds with `Qwen/Qwen3-Embedding-4B` at 1024 dims (same schema), but its vectors are not comparable with OpenAI's: build it in its own database. The database records which model wrote its vectors (migration 0010) and refuses a mismatched one. Similarity thresholds are calibrated per embedding model via `embedding_profiles` in `config.yaml`. Size the dedicated GPUs with `scripts/deepinfra_sizing.py <docs-dir>` before deploying. Edit the model names in any preset to taste; the provider abstraction lives in `backend/app/services/llm_router.py`.

#### OpenAI-only mode (the default)

Since 2026-12-26 the shipped default, `config/models.example.yaml`, runs every task on OpenAI, so only `OPENAI_API_KEY` is needed. `config/models.openai.example.yaml` has the same tasks; it is the `openai` choice in `select_llm_mode.py` and Settings:

```bash
cp config/models.example.yaml config/models.yaml
# GROQ_API_KEY / ANTHROPIC_API_KEY are NOT needed in this mode.
```

The Groq + OpenAI preset (`config/models.groq.example.yaml`, `select_llm_mode.py groq-openai`) moves two tasks to Groq; see [LLM provider routing](#llm-provider-routing).

#### Anthropic mode

Copy `config/models.anthropic.example.yaml` over `config/models.yaml`. Every chat task runs on Claude 5.5; embeddings stay on OpenAI, so `OPENAI_API_KEY` is still required. Default models:

| Model | Tasks |
|---|---|
| `claude-opus-5-5`, high effort | `class_proposal` (budget option: `claude-haiku-5-5`) |
| `claude-sonnet-5-5`, high effort | `table_profile`, `table_refine` |
| `claude-sonnet-5-5`, medium effort | `table_query_select` (budget option: `claude-haiku-5-5`) |
| `claude-sonnet-5-5` | `match_dedup`, `concept_grouping`, `entity_validate`, `question_relations`, `answer_deep_research`, `insight_gen`, `recommendation_gen`, `artifact_merge*`, `summary_merge*`, `alias_judge`, `judge_*` |
| `claude-haiku-5-5` | every other chat task: Stage 1, document and evaluated summaries, extraction, relationship checks, question parsing, `answer_simple_qa`, conversation turns, table vision, `table_verify` / `table_lookups` / `table_concept_map`, ontology judges |

Claude 5.5 models think by default and reject sampling parameters, so the preset sets no temperature, streams every chat task, and gives each a 64,000-token output ceiling (thinking counts against it).

#### DeepInfra / Qwen mode

Runs the whole pipeline on DeepInfra with one key (`DEEPINFRA_API_KEY`); no OpenAI, Groq or Anthropic key is needed. Activate it with `uv run python scripts/select_llm_mode.py deepinfra`. Default models:

| Work | Model | Hosting |
|---|---|---|
| Knowledge creation (prune-expand, summaries, entities, artifacts, geo) | `Qwen/Qwen3.8-27B` (FP8) | Dedicated GPUs, billed per GPU-hour |
| Relationship extraction, Q&A, query parsing, judges | `deepseek-ai/DeepSeek-V4.1-Flash` | Serverless, per token |
| Embeddings | `Qwen/Qwen3-Embedding-4B` @ 1024 dim | Serverless |
| Table images | `Qwen/Qwen3-VL-30B-A3B-Instruct` | Serverless |

Size and create the dedicated deployment with `scripts/deepinfra_sizing.py` and `scripts/deepinfra_deploy.py create` (preferred: 4×B200 → 4×H200 → 2×B200 → 2×H200 → 2×H100), and delete it after the build. Querying and the deployed app need only the serverless models. On the 415k-token web-search corpus, a full build on 4×H200 took 1.1 h and cost $12.

### Full-text vs summary chunks

By default documents are summarized, then the *summary* is chunked + embedded (smaller DB footprint). Pass `--full-text-chunks` to `register-documents` to *also* store verbatim full-text chunks (`chunks.kind = 'fulltext'`): retrieval then runs over the original text (better recall + exact citations), while entity/artifact extraction continues to use the cheaper summary chunks. This increases DB size — smoke-test with `--limit` and check `db-size` before a full corpus run.

**`--from-fulltext` (the read side).** By default `extract-entities`, `enrich-time`, and `generate-artifacts` operate on the summary chunks (cheap). Pass `--from-fulltext` to point them at the verbatim full-text chunks instead — more complete entities/artifacts at the cost of more LLM calls + more rows. It only works if the corpus was ingested with `--full-text-chunks` (otherwise there are no `kind='fulltext'` chunks to read).

**End-to-end example** — ingest with full-text chunks + tables, then run every downstream stage over the full-text chunks:

```bash
# 1. Ingest: store verbatim full-text chunks (in addition to summary chunks) + extract tables
uv run python -m backend.app.cli register-documents \
  --input source_documents/collection-of-pharma-docs --full-text-chunks --tables

# 2. Run the downstream stages against the full-text chunks
uv run python -m backend.app.cli extract-entities --from-fulltext
uv run python -m backend.app.cli enrich-time --from-fulltext
uv run python -m backend.app.cli generate-artifacts --from-fulltext

# 3. (Optional) opt-in cross-cluster synthesis (gpt-6.1-terra)
uv run python -m backend.app.cli generate-artifacts --type Insight --type Recommendation
```

## Source-document downloaders

Three standalone scripts under `source_documents/` help seed a corpus quickly. Each accepts `--search` / `--output` / `--max`.

```bash
# DailyMed (NLM drug PIL PDFs)
uv run python source_documents/dailymed_download.py \
  --search "diabetes" --max 10

# Web search top-N pages as plain text (DuckDuckGo SERP)
uv run python source_documents/websearch_download.py \
  --search "GraphRAG ontology techniques" --max 5

# SEC EDGAR filings. Most US 10-Ks ship as iXBRL only — pass --allow-html
# to fall back to the primary HTML 10-K body and convert to PDF via WeasyPrint
# (optional extra, once: uv sync --extra sec-pdf; not in the Docker images).
uv run python source_documents/financial_report_download.py \
  --search "Apple Inc" --max 5 --allow-html --forms "10-K,20-F"
```

Edit the `CONTACT` constant at the top of `financial_report_download.py` before running — SEC EDGAR blocks generic User-Agents.

### Structured data (finance + pharma datasets)

`source_documents/structured_download.py` downloads public structured datasets as
provider-native files plus optional normalized CSV, with a `manifest.json` per run.
Loading the files into the graph is described in
[Using structured data in the graph](#using-structured-data-in-the-graph). Sources: SEC EDGAR,
FRED/ALFRED, GLEIF, FFIEC CDR / Fed NIC, ClinicalTrials.gov / AACT, Drugs@FDA, FDA
Orange Book, ChEMBL, Open Targets.

```bash
uv run python source_documents/structured_download.py list
uv run python source_documents/structured_download.py gleif api --name "Apple Inc" --limit 2 --relationships --format csv
uv run python source_documents/structured_download.py orangebook bulk --dataset flatfiles --dry-run
```

Credentials (`SEC_USER_AGENT`, `FRED_API_KEY`, optional `OPENFDA_API_KEY`,
`FFIEC_USER_ID`/`FFIEC_TOKEN`) go in `.env`. Full options, output layout, and the
live-tested vs fixture-tested status of each source are in
[`source_documents/structured/README.md`](source_documents/structured/README.md).

#### Using structured data in the graph

Any folder of data files (CSV/TSV/JSON/JSONL/Parquet; the downloaders' snapshot
layout is understood) can join the pipeline. Every flag is opt-in; without them
nothing changes.

```bash
# 1. Profile each table with an LLM: table/column descriptions, metrics, filters,
#    queries, cross-table lookups; concepts become ontology classes. Each query is
#    a JSON query spec + a separate parameter list; SQL is compiled from the spec
#    deterministically (query_builder.py) -- the LLM never writes SQL.
#    Cached by file content (run folder structured/ + user cache).
uv run python -m backend.app.cli prune-expand --input output_ontologies/v<TS>-merge/ --documents <DOCS> \
  --structured-data <DATA_DIR> --structured-limit 2      # smoke test first

# 2. Load the tables into the graphrag schema (one table per file) and link each
#    table's TableMetadata node to classes and to EXISTING entities in key and
#    place columns (structured data never creates an entity; unknown places are
#    reported). Reads the cache -- no profiling calls when step 1 ran; class
#    proposals that match no existing class are reported (run step 1 to add
#    them). Every stored query is compiled and TESTED on the loaded data.
uv run python -m backend.app.cli extract-entities --structured-only --structured-data <DATA_DIR>

# 2b. Runs automatically after step 2 (or on its own): measure each loaded table
#    (grain, dependencies, repeat statistics as EVIDENCE of version columns),
#    define its measures (identity vs display columns; a version rule only with
#    a reason), test the EXACT stored SQL of every query on the data (a measure
#    must return every observation once; a join must hold its cardinality and
#    not multiply sums) -> passed / failed / not_exercised. Failed specs are
#    repaired once, failed measure definitions get one bounded repair (original,
#    failure and proposal are kept; unresolved ones stay in failed_measures),
#    then VERIFY independently (task
#    table_verify): a fresh call checks the column metadata against what was
#    measured (incl. which periods/reports a column is filled for), then each
#    stored query's compiled SQL -- with a program-written SHAPE line and a sample
#    result -- against its label and description: ok / re-describe / fix the query
#    (re-tested) / drop; a measure only ok / re-describe / drop. Items left
#    without a verdict stay pending and a later run verifies only those.
#    --no-verify skips it, --reverify repeats it; --relink re-compiles and
#    re-tests everything with no LLM (also migrates catalogs written before the
#    verified-catalog version).
uv run python -m backend.app.cli table-metadata-refine [--table NAME] [--reverify] [--relink]

# 3. Answer from the tables via SQL only: the model picks STORED queries
#    ({table, query_id, params}) or says no_match -- inline SQL or specs are
#    refused. Only queries whose exact SQL passed its test are offered; that
#    SQL runs with the parameters validated (names, types, allowed values) and
#    bound by the driver, read-only, timed out, at most qa.structured_max_rows
#    rows shown. Zero rows is an answer; a retry may only fix a value shown to
#    be invalid, never broaden the question.
uv run python -m backend.app.cli query --mode simple_qa --use-structured-data "..."

# What the catalog guarantees (all generic -- no dataset-specific rule):
#  - Wide tables: above `continuation.batch` columns (default 40) profiling runs
#    in column batches (every batch sees the whole schema plus measured
#    evidence: single-column keys, year-suffixed column families, indicator /
#    value pairs, unit-like columns), then a synthesis call (description,
#    grain, relationships, candidates) and capability calls batched by
#    candidate id. Each call is checkpointed (<cache>/table_metadata/partial/),
#    so a re-run resumes only unfinished work. table_refine continues by
#    candidate id the same way (no fixed number of rounds). Cut-off replies
#    keep their complete records; budgets (max_calls, max_output_tokens) and a
#    no-progress stop bound the work; anything unfinished is recorded as
#    incomplete_due_to_budget / incomplete_due_to_truncation / invalid_reply.
#  - Measures: version_order (column, direction, nulls, basis precedence |
#    tie_break) -- a tie at the winning precedence with different values keeps
#    the measure unavailable unless a tie_policy is given; population
#    (include / exclude predicates) is applied to the SQL, the parameter
#    domains and the test witness; subject / uniqueness / dimension columns
#    (identity columns no observation needs are measured and moved to
#    dimensions; a column with published total rows stays in the key).
#  - Tests: the witness reads REQUIRED parameters only (with every condition
#    of the compiled SQL); optional filters are tested one by one; identical
#    SQL under two names is aliased (same population) or failed (different);
#    unsafe parameter names (SQL key words, collisions) are renamed; dropped
#    templates are re-tested on --relink.
#  - Coverage ledger (meta.coverage_ledger): one row per capability with a
#    stable id and category dedicated_measure / generic_query / partial /
#    unexercised / verifier_drop / unsupported / unfinished / gap.
#  - Entity links: shortened or fuzzy matches must fit the column's type, a
#    place is never linked from a non-place column, close fuzzy runners-up are
#    ambiguous; rejected matches stay unresolved (meta.entity_matches).

# 4. Review / edit the metadata as Markdown.
uv run python -m backend.app.cli table-metadata-export -o review/
uv run python -m backend.app.cli table-metadata-import review/ --dry-run
uv run python -m backend.app.cli table-metadata-import review/

# 5. Build and run one query by hand -- no LLM (--sql-only prints the SQL).
uv run python -m backend.app.cli table-query prices --query-id latest_price_for_commodity \
  --param commodity="Copper" --param frequency=monthly --param price_basis=nominal_usd --param unit='($/mt)'
```

Models: `table_profile` / `table_refine` use `gpt-6.2-sol` in the OpenAI presets
(claude-sonnet-5-5 at high effort in Anthropic mode, the dedicated Qwen 27B in
DeepInfra mode); `table_lookups` / `table_verify` use `gpt-6.1-terra`
(claude-haiku-5-5 in Anthropic mode); `table_query_select` uses `gpt-6.1-terra`
(claude-sonnet-5-5 at medium effort in Anthropic mode, DeepSeek-V4.1-Flash in
DeepInfra mode). Code: `backend/app/services/structured/`.

Output caps: `max_tokens` per task, `max_tokens_by_model` per model (e.g.
table_profile 65,536 on models that allow it); the router clamps the request
to the model's output limit and remaining context window, logs requested vs
effective caps, and the cost report lists per task the caps, finish reasons,
retries and reasoning tokens (a subset of output tokens, never added twice).
`continuation: {batch, max_calls, max_output_tokens, no_progress_calls}` on
`table_profile` / `table_refine` sets the batch size and per-table budgets.

#### Supplementary sources

`source_documents/supplementary_download.py` covers six more public sources in
the same snapshot layout (so `hf_dataset.py` uploads them too). None needs a key.

| Source | What it gives |
|---|---|
| `worldbank-pinksheet` | World Bank commodity prices (monthly since 1960 + annual), incl. potash, phosphate, copper, iron ore |
| `owid-iea-ev` | IEA Global EV Outlook car series via Our World in Data (iea.org blocks scripted downloads) |
| `usgs-mcs` | USGS Mineral Commodity Summaries: US + world production / reserves by country |
| `cms-partd` | Medicare Part D spending by drug (national tables + a cut for `--drugs`) |
| `rxnorm` | NLM RxNorm ingredient -> branded / clinical products |
| `faers` | openFDA FAERS top reactions + report totals per drug (not evidence of causation) |

```bash
uv run --extra structured python source_documents/supplementary_download.py worldbank-pinksheet
uv run python source_documents/supplementary_download.py faers --drugs semaglutide,tirzepatide --dry-run
```

Release URLs are discovered at run time; `--url` pins them. `worldbank-pinksheet`
needs openpyxl (`uv sync --extra structured`).

#### Entity crosswalks

`source_documents/build_crosswalk.py` builds a small table linking a corpus to its
structured bundle: one row per company or drug with hand-curated identifiers (SEC
CIK, LEI, ChEMBL id, ...) from a JSON spec, how often the documents mention it, and
coverage counts looked up in the bundle's snapshots (SEC facts, LEI status, trials,
Part D rows, FAERS reports, ...). The repo ships one example spec,
`source_documents/crosswalks/example.json`; a dataset's own spec is stored in its
Hugging Face dataset repo and `hf_dataset.py pull` restores it to
`source_documents/crosswalks/<dataset>.json`.

```bash
uv run python source_documents/build_crosswalk.py source_documents/crosswalks/<dataset>.json --dry-run
```

### Saving datasets to Hugging Face (optional)

`source_documents/hf_dataset.py` uploads the corpora, structured downloads and
evaluation sets you choose to a **private** Hugging Face dataset repo, and
downloads a dataset back into a checkout. The app never needs it.

```bash
uv sync --extra hf                       # installs huggingface_hub
# add HF_TOKEN=... to .env ("write" token to push, "read" to pull)
uv run python source_documents/hf_dataset.py whoami
uv run python source_documents/hf_dataset.py push --repo yegi-pharma \
  --corpus source_documents/pharma-12-audit \
  --structured source_documents/structured_orangebook \
  --eval eval_questions/testsets/pharma12.json --dry-run
uv run python source_documents/hf_dataset.py list --repo <user>/yegi-pharma
uv run python source_documents/hf_dataset.py pull --repo <user>/yegi-pharma [--kind eval] [--dry-run]
```

- `push` creates the repo **private** and refuses to write to one that is not
  private. Re-pushing uploads only changed files (`--delete-missing` removes remote
  files you deleted locally; otherwise they are kept).
- A `yegi_manifest.json` in the repo lists every file with its SHA-256 and the path
  it came from. `pull` restores each item to that same path (so a test set's
  `"corpus": "source_documents/..."` still resolves), verifies every SHA-256, and
  never overwrites a local file that differs unless you pass `--overwrite`.
- Never uploaded: `.env*`, key/credential-looking files, `.part`/`.bak`/`.tmp`
  leftovers, `__pycache__`, `.git`. Symlinked files (subset corpora) are uploaded
  only when the link points inside the repo; `pull` restores them as plain files.
- A repo without `yegi_manifest.json` (not written by this tool) is downloaded whole
  to `source_documents/hf_<owner>__<name>/`.
- The repo card lists each item, and the attribution and terms of any structured
  source. Third-party data keeps its original licence, so keep these repos private
  unless every source allows redistribution.
- **Link-only files** (optional), for documents whose licence does not allow
  re-upload. The repo stores only their path, size, SHA-256 and source URL. Mark
  them with `push --link-only "<glob>"` and/or a `sources.json` next to the files:

  ```json
  {"format": "yegi-sources/1",
   "files": {"report.pdf": {"url": "https://publisher.example/report.pdf",
                            "link_only": true, "publisher": "...", "license": "..."}}}
  ```

  Put `sources.json` at the root of a `--corpus` folder (keys are paths inside it)
  or next to a single `--corpus` file (key is the file name). A `url` without
  `link_only` is only recorded; that file is still uploaded. `pull` downloads each
  link-only file from its URL and installs it only if the SHA-256 matches. If the
  download fails, or the publisher now serves different bytes, `pull` installs
  everything else and prints the path, URL and SHA-256 for a manual download;
  re-running `pull` then verifies the file you placed (`--skip-links` lists them
  without downloading). Switching an already-uploaded file to link-only deletes its
  copy from the repo on the next push. The card lists every link-only file. Items
  without `sources.json` or `--link-only` work exactly as before.
- **Rebuilt web articles** (optional). A `.txt` saved from a web page by
  `websearch_download.py` never matches a checksum when downloaded again, because
  the page changes and its header records the fetch time. Mark it link-only with
  `"rebuild": "web-text"` and `"anchors"`, short passages it must contain (for
  example the test-set quotes that cite it):

  ```json
  "article.txt": {"url": "https://news.example/a", "link_only": true,
                  "rebuild": "web-text", "anchors": ["a sentence the file must contain"]}
  ```

  `push` checks every anchor is in your local file and records the anchors and the
  file's title and snippet. `pull` fetches the page, extracts its text with the same
  extractor, writes the same `URL/Title/Fetched/Snippet` header, and installs the
  file only if every anchor is present (whitespace-insensitive). If the page has
  changed or is unreachable, the file goes to the manual-download list. A rebuilt
  file that is already present is accepted on later pulls if it still has every
  anchor.

You can also download standard ontologies into `source_ontologies/`:

```bash
uv run python source_ontologies/download_ontology.py \
  "https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/hp.owl" \
  "./source_ontologies/pharma_ontologies"
```

## Inspecting and editing an ontology

Open any generated `merged.owl` directly in [Protégé](https://protege.stanford.edu/). The full class taxonomy, properties, and instances are visible there with no further setup.

You can also edit it there and save. The next step that reads the folder finds the edits and stops; this command lists them and, after your confirmation, writes a new version folder with them:

```bash
uv run python -m backend.app.cli apply-ontology-edits --input output_ontologies/v<TS>-merge
```

Supported edits: rename a class, change its descriptions or comments, move it under other parents, add or delete a class, change a class address. Any other change is named and nothing is applied. `merged.json` stays the complete form: the OWL file leaves out the short descriptions, which is why edits are applied to the JSON and the OWL is not read back in. (`--use-owl` did that and was removed.)

When you load a changed ontology into an existing database (`db-init`), unused classes that were deleted are removed. A deleted class that entities or tables still use needs your decision: `--removed-class ADDRESS=keep`, `=parent`, or `=<address of a parent>`.

## Running in Docker

Four services from `docker-compose.yml`, with plain `docker compose` commands that are the same in PowerShell, zsh and bash. Only Docker is needed on your computer: no Python, uv or Node.

| Service | What | Port (127.0.0.1 only) |
|---|---|---|
| `ui` | the web app | 8080 |
| `chat` | questions: REST and MCP | 8000 |
| `ingestion` | builds the graph: the `ingest` engine, the CLI, the core ontologies | 8100 (`/health`, `/diagnose`) |
| `postgres` | Postgres 17 with pgvector | 5432 |

**One command does steps 1 to 5** (it needs Docker and Python 3.9 or newer, and installs nothing). Run it yourself, in your own terminal, in the clone:

```
python3 scripts/setup.py
```

On Windows: `python scripts\setup.py`. On a small computer add `--chat-only` (questions only, no graph building). It checks Docker and the ports, makes `.env` with a fresh token, asks for your documents folder, opens `.env` in your editor at `OPENAI_API_KEY` and waits while you paste the key, builds the images, checks the key with OpenAI's free model list, starts the stack and opens the browser. It never shows, logs or keeps a key, and Claude Code is denied from running it. Run it again at any time: what is set stays.

- **Your editor** is `$VISUAL` or `$EDITOR`, else VS Code, else the system's text editor (which opens the file at the top: the command names the line).
- **Two clones:** if another YEGI stack uses the ports, the command stops before it starts or writes anything, names that clone's folder and gives the command that stops it (`docker compose -p <name> stop`; its data is kept). To run both at once, give one other ports in `.env`. Two clones in folders of the same name also need a different `COMPOSE_PROJECT_NAME`, or Docker would mix their containers and data.

By hand:

1. Copy `.env.example` to `.env`, run `python3 scripts/new_token.py` to put a fresh `BEARER_TOKEN` in it, and set your provider keys. Each service gets only the keys it needs: `chat` never receives GPU or data-source keys.
2. Put your documents folder in `.env` as `YEGI_DOCUMENTS` (default `./source_documents`), and a separate folder of data tables as `YEGI_TABLES` if you have one (default: the documents folder). Both are attached read-only, at `/data/documents` and `/data/tables`; in the INGESTION tab you choose a folder inside each. Without a separate `YEGI_TABLES`, the tables folder must be a subfolder (such as `tables`), not the top of the documents folder. A run never loads as a table one of its own documents or a test set (a test set as a table would let CHAT read the answers); `.txt` files are documents, and are read as tables only when the run asks for it (**Also read .txt files as tables**, `--tables-txt`). The plan lists the table files and every file skipped, with the reason. Test sets (`graphrag-testset/1` JSON files) are read from the documents folder, or from `YEGI_TESTSETS_DIR` when set; run from source, from `eval_questions/testsets`.
3. Start: `docker compose up -d`. The images are built on your computer from this folder; they are not on any registry yet, so `up` never tries to download them. The first build needs several GB of disk and about 4 GB of memory; later starts reuse the build cache and only rebuild what changed.
4. Check: `docker compose run --rm ingestion diagnose`. It shows the system, memory, attached folders, the settings files in use, which keys are set (names only) and the databases. It changes nothing.
5. Open http://localhost:8080; the Settings popup opens: paste `BEARER_TOKEN` under Connection and press "Save and check".

**When something does not start, the browser says why** and what to run: a weak or missing token (CHAT and INGESTION then serve nothing but that reason), a key CHAT needs that is not set, no answer (stopped, or the port is in use), or two clones answering for each other. On Render a weak token still ends the service, with the reason in its log.

**Logs:** `docker compose logs chat` (or `ingestion`) shows the program's own lines from `LOG_LEVEL` up (`INFO` by default; the same on Render, in the service's Logs). They never hold a key or the token.

| To | Command |
|---|---|
| Run CHAT only (and its database) | `docker compose up -d chat ui` |
| Use an external database for CHAT | set `YEGI_DATABASE_URL` and `YEGI_CONVERSATIONS_DATABASE_URL` in `.env`, then `docker compose up -d --no-deps chat ui`. `migrate` never writes to an external database unless `YEGI_MIGRATE_EXTERNAL=yes` is set; it says so and skips. |
| Run an ingestion command | `docker compose run --rm ingestion ingest start --documents /data/documents ...` (any CLI command: `graph-stats`, `eval-corpus`, `db-size`, ...) |
| Run a helper script | `docker compose run --rm ingestion python scripts/<script>.py ...`: the image has the scripts and their packages, so nothing is installed on your computer. Examples below. |
| Back up | `docker compose --profile tools run --rm backup` |
| Restore | `docker compose stop chat ingestion`, then `docker compose --profile tools run --rm -e YEGI_RESTORE=<folder> restore` |
| Stop (data kept) | `docker compose down` |

- **Data** lives in named volumes: the database, the cache of summaries and tables, runs, built ontologies, and reports (`/app/.build`: graph statistics, evaluations, GPU records). Recreated or updated containers keep it, so `graph-stats` still prints the change since the last report (`+0` after a step that should have added something is a failure). `docker compose down -v` deletes it.
- **The UI and CHAT:** CHAT always lets the bundled UI call it (http://localhost:8080 and http://127.0.0.1:8080, or the port in `YEGI_UI_PORT`). Leave `FRONTEND_ORIGIN` unset unless another web page needs to call CHAT; `diagnose` warns if the UI's address is not allowed (the browser shows only "Failed to fetch").
- **Backup** writes `backups/yegi-<time>/`: every database, the volumes (cache, runs, ontologies, build reports and uploaded files), the row counts and a manifest with SHA-256 sums. Keys are never included. Stop running ingestion first.
- **Restore** first checks the sums, and that no database or volume it would fill already holds data. `-e YEGI_RESTORE_REPLACE=yes` replaces data that is there; back that up first. Afterwards it compares every table's row count with the backup.
- **Images** run as a non-root user (id 10001), have health checks, pin their base images and tools, and carry `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES` (in `/app`; in the UI image, `/usr/share/licenses/yegi/`).
- **`THIRD_PARTY_NOTICES`** is written while each image is built, from what that image contains: every Python, Debian, Alpine and npm package with its version, license and source, the license used for packages offered under several (`docker/licenses/choices.json`; pyphen: MPL-1.1), and the full LGPL and MPL texts. The build fails on a GPL-only, AGPL, SSPL or BUSL package outside the operating system's own packages, on a multi-licensed package with no recorded choice, on any file of Owlready2's bundled reasoners, and if an LGPL or MPL package differs from what it installed or one of its files is copied into YEGI's code. The ingestion image copies the core ontologies by name, never the whole `source_ontologies` folder.
- **Render** builds the `chat` image from `backend/Dockerfile`, the file's last stage. INGESTION is never deployed there.
- **GPUs:** the ingestion image includes Modal's client (Apache-2.0), so Modal rentals and the DeepInfra watchdog work from the container with `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` in `.env`.

**Helper scripts in the container** (`docker compose run --rm ingestion python scripts/...`):

| Script | Command |
|---|---|
| Check a deployment | `docker compose run --rm ingestion python scripts/deploy_smoke.py --backend https://<backend>.onrender.com --list-only` |
| Size concurrency from your rate limits | `docker compose run --rm ingestion python scripts/tpm_check.py /data/documents` |
| Deploy the GPU watchdog | `docker compose run --rm ingestion python scripts/modal_watchdog.py deploy`; `... status` shows its last check |

**Upgrading from Postgres 16.** Before this version, `docker compose` ran Postgres 16. Postgres 17 cannot read its data files, so it starts with an empty volume, and your data stays in the old volume until it is copied:

1. `docker compose down`. Then check `docker ps` for any other Postgres container still running, for example one started from another folder or an older checkout (it is not part of this folder's compose project, so `down` leaves it running). Stop it with `docker stop <name>`; don't remove it. The upgrade refuses a volume another Postgres is using.
2. `docker compose --profile upgrade run --rm pg-upgrade`. It says which volume it reads, starts Postgres 16 on that volume inside its own container (reachable by nothing else), copies every database by dump and restore, then compares the row count of every table. It stops Postgres 16 when it ends, also when it refuses, and the container is removed. It refuses if Postgres 17 already holds data, and if Postgres 16 holds none (no Postgres data in the volume, or no database with a row apart from migration versions).
3. `docker compose up -d`.

The old volume is named after the compose project (by default the folder name) plus `_ontologist_pg_data`. Run from another folder, compose finds a new, empty volume and the upgrade refuses. Then find yours with `docker volume ls` and set `YEGI_PG16_VOLUME=<its full name>` in `.env`.

The old volume is kept. Delete it yourself when you no longer need it: `docker volume rm <the name the upgrade printed>`.

**On each system**

- **Windows:** Docker Desktop with WSL 2. Write folders with forward slashes in `.env` (`YEGI_DOCUMENTS=C:/Users/me/docs`). Docker Desktop may ask to share the drive.
- **macOS:** Docker Desktop, on Apple silicon or Intel. A folder outside your home folder must be added in Settings → Resources → File sharing.
- **Linux:** Docker Engine. The containers run as user 10001. Your documents need to be readable by others (`chmod -R o+rX`), or set the folder's group.
- **Chromebook:** Docker Engine in the Linux environment. Share the documents folder with Linux first (Files → right-click → Share with Linux), then use its path under `/mnt/chromeos/...`. With about 3 GB of memory, start only CHAT: `docker compose up -d chat ui`.

## Layout

```
backend/
  app/
    api/         # FastAPI routes (auto-exposed via MCP at /mcp)
    core/        # config, db, logging
    db/          # SQLAlchemy models + Alembic migrations
    helpers/     # ontology parsing + pruning helpers
    ontology/    # OWL export, IRI utilities
    services/    # ontology I/O, persistence, embeddings, LLM router, retrieval, render client
    cli/         # all subcommands listed above
  Dockerfile     # images: `chat` (last stage; Render builds it) and `ingestion`
frontend/        # Vite + React + TS + Tailwind UI (+ Dockerfile, nginx.conf for the `ui` image)
docker/          # backup, restore and Postgres-upgrade scripts run by docker compose
docker-compose.yml   # ui, chat, ingestion, postgres; tools and upgrade profiles
config/          # *.example.yaml tracked; *.yaml gitignored
source_ontologies/   # drop .owl / .rdf / .ttl source files here (subfolders gitignored)
source_documents/    # drop PDFs / TXTs here (everything except notes.md gitignored)
output_ontologies/   # versioned merge / prune-expand outputs land here
render.yaml      # Render blueprint
```

## Appendix — how the ontology pipeline works

The LLM-driven subcommands (`prune`, `expand`, `prune-expand`, `build`) share a 4-stage pipeline; they differ only in which deterministic transformation Stage 4 applies. Lives in [backend/app/services/pipeline_llm.py](backend/app/services/pipeline_llm.py).

| Stage | Task | Model | What it does |
|---|---|---|---|
| 1 | `chunk_classification` | OpenAI · `gpt-6-luna` (Anthropic: `claude-haiku-5-5`) | Per chunk, asks the model which **top-level ontology branches** the chunk is plausibly relevant to. Returns a short IRI list. Narrowing step — the full classes_dict for a mid-size ontology is well over 1M tokens, so Stage 2 can't see it whole on every chunk. |
| 2 | `class_proposal` | OpenAI · `gpt-6.1-terra` (Anthropic: `claude-opus-5-5`, high effort) | Per chunk, with the chunk text + a **sliced sub-ontology** (every class within `max_hops` of any Stage-1 IRI), asks: which IRIs does this chunk talk about? what new classes does it need? what relationships does it assert? Outputs `MATCHES FOUND` / `MATCH NOT FOUND` / `MATCH NOT FOUND RELATIONS`. |
| 3 | `match_dedup` | OpenAI · `gpt-6.1-terra` (Anthropic: `claude-sonnet-5-5`; one call total) | Consolidates Stage 2 outputs: collapses proposed new classes that are the same concept under different labels; drops proposed classes that duplicate existing matches; dedups relation labels. |
| 4 | (none — pure Python) | — | Builds the keep-set: seeds from `MATCHES FOUND` + ancestor + descendant closure via `subClassOf` + relationship partners + `protected_iri_prefixes`. Mints new classes + relations from the deduped proposals. Writes `merged.json` + `merged.owl` + manifest + stats + audit log. |

The Stage 1 → Stage 2 narrowing is the whole reason this scales. Without it every chunk would either need to see the full ontology (won't fit in any model's context for mid-size ontologies) or have no ontology context at all (which collapses prune/expand into raw generation).

#### Multi-file merge details

`merge` handles:
- Single `.owl` / `.rdf` / `.ttl` — parsed directly via owlready2 in its own isolated `World()`.
- `.zip` archives (e.g. FIBO, OntoCAPE) — extracted to a temp directory; each file loaded into its own per-file `World()` so triples don't accumulate across files.
- Cross-file `owl:imports` — resolved to local copies via an IRI map (OASIS `catalog-v001.xml`, FIBO's HTTPS imports, OntoCAPE's `file:/C:/...` Windows-style imports).
- HTTP(S) imports owlready2 doesn't already know about — stripped from the extracted copies so owlready2 doesn't hang on a TCP SYN trying to fetch them.
- A file that cannot be read (defective XML, owlready2 incompatibility) — stops the merge, naming every such file. Repair it or leave it out.

## Prebuilt ontologies

A prebuilt ontology is a reviewed starting point for one kind of document, so a run does not have to grow one from the core ontologies alone. New run lists it under "Ontology to start from"; choose it and go straight to loading your documents. CHOOSE FOR ME uses it as it is (`keep`): no ontology is built, so there is no ontology cost, and no ontology review. GUIDED offers two ways: use it as it is (recommended), or expand it with your documents (expand-only: classes they need are added, paid, and none is removed). It is never pruned.

The first use merges its sources on your computer (free, no model calls; from seconds to a few minutes) and puts its classes into the graph (a fraction of a cent for their embeddings).

CHOOSE FOR ME suggests one only when it reads a sample of your documents (up to 10, the first pages of each) and most of them are clearly of its kind, and the plan says why. "Do not suggest a prebuilt ontology" (`--no-prebuilt`) turns that off.

### Finance

| | |
|---|---|
| Base | FIBO production release 2026Q1 (6 modules: FND, BE, FBC, SEC, IND, LOAN; code lists, examples and individuals left out), the OMG Commons library FIBO imports (20 modules), and YEGI's core ontologies, linked where they name the same thing |
| Core statement set | 68 financial-statement concepts (revenue, cost of sales, gross profit, operating income, net income, EPS, total assets, cash, debt, equity, operating cash flow, capital expenditure, ...), under income-statement, balance-sheet and cash-flow item classes, each with its period type (duration or instant), unit kind (monetary, shares, per share or ratio) and balance (debit or credit). Chosen from the facts 19 companies report to the SEC; each concept is reported by at least 5 of them |
| Other names | Each statement concept has other names (e.g. Revenue: sales, net sales, turnover, total revenues), so a data table's columns reach the right class whatever they are called |
| Classes from the filings | Proposed by expand-only from public SEC EDGAR filings only: 10-Ks, 20-Fs, 40-Fs, a 10-Q and annual reports filed there, US GAAP and IFRS; one is kept only when the filings of at least two companies support it. The forms, companies, years and standards it was built from are in the ontology file (`additions.owl`, `owl:Ontology` annotations), in `prebuilt_ontologies/finance/manifest.yaml` and in New run |
| Origin | Every class says where it comes from: core, FIBO, Commons, the core statement set, or the filings |
| Size | About 2,400 classes before the classes from the filings; about 40 MB in the graph database |
| Licences | YEGI Finance Ontology (c) 2026 Veerla Venkata Ram Rao. YEGI's additions and core ontologies are licensed under CC BY 4.0: you may share and adapt them, including commercially, with attribution to "Veerla Venkata Ram Rao, YEGI Finance Ontology", a link to the licence, and an indication of changes. Includes FIBO (c) EDM Council, Inc. and OMG Commons (c) Object Management Group, both under the MIT licence; their notices are in THIRD_PARTY_NOTICES. Built from public SEC EDGAR filings; contains no text from them. Every copyright holder is in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) |

No text from the filings is in it. Every description of a class from the filings is written fresh from its name and its parent only, and the build refuses a label or description that shares 8 or more words in a row with a filing or with the US GAAP and IFRS taxonomies' labels and definitions, or that is a company's or person's name. No US GAAP or IFRS element name is stored: the IFRS Foundation's terms do not allow it in a product, and the FASB's do not say.

The filings it was built from are the companies' own and are never in this repository or the images.

Adding another domain: see [prebuilt_ontologies/README.md](prebuilt_ontologies/README.md).

## Third-party ontologies

OCRe (Ontology of Clinical Research) has no stated license. Before its first use YEGI tells you so and asks you to confirm that you may use it. Earlier commits of this repository contain a copy of the Ontology of Clinical Research (OCRe), taken from its public source. It is no longer included. If its authors ask, it will also be removed from the history.

OntoCAPE is not included either; `fetch_ontology.py manufacturing` says where to request it. See [NOTICE](NOTICE) for what is included.

## Changelog

### v3 — 2026-07-27 · Claude Code extension: build the whole app by chatting

- **Claude Code skills** — clone the repo, open Claude Code, and set up and build conversationally over the INGESTION engine (preset and keys → GUIDED run with its reviews → publish → deploy). See [Build it by chatting with Claude Code](#build-it-by-chatting-with-claude-code).
- **Durable-run harness** — long, paid steps run detached (`scripts/run_detached.py`) so they survive a closed/killed session; monitor with `scripts/job_status.py`. Pure-Python (no `setsid`/bash), so it works on Linux, macOS and native Windows (WSL2 is still the smoothest Windows path; see [Platform support](#platform-support)).
- **Cross-session progress tracker** — completed steps are recorded to disk and resurfaced at the start of each session, so a restarted session knows what you did last ("what's the status" / "what did we do last").
- **Verified ontology downloads** — FIBO downloads live from EDM Council; OCRe ships bundled (its upstream is gated; no longer true, see [Third-party ontologies](#third-party-ontologies)); a small registry (`source_ontologies/fetch_ontology.py`) handles fetching with vendored fallbacks.
- **Credential firewall** — Claude is blocked from reading `.env` / secret files; keys are only presence-checked, never shown in chat.

### v2 — 2026-07-07 · added support for OpenAI-only mode and additional enhanced Artifact Generation

- **OpenAI-only mode** — a shipped preset (`config/models.openai.example.yaml`) runs the entire pipeline on OpenAI alone (no Groq/Anthropic key needed); Stage-1 ontology tagging is repointed to `gpt-4o-mini`. See [OpenAI-only mode](#openai-only-mode-no-groq--no-anthropic-key).
- **Enhanced artifact generation**
  - **Evaluated, near-lossless document summarizer** (summarize → question-gen → evaluate → revise loop) as the default ingestion summarizer, shared between `prune-expand` and `register-documents` via a common cache.
  - **Hierarchical clustered rollups** (`--rollup`): consolidate near-duplicate artifacts into new, additive rollup artifacts that inherit their children's entity links; **lossless** merges guaranteed by an evaluate→revise loop. `Summary` artifacts auto-roll-up.
  - **`artifact_only` retrieval mode** — answer purely from the intelligence-artifact layer.
- **Retrieval improvements** — entity-driven **probe fan-out** for "compare A vs many" queries (one probe per discovered entity → balanced coverage), configurable synthesis truncation (`qa.evidence_char_cap`), and Summary artifacts now entity-linked so they surface in `deep_research`.
- **Ingestion** — optional verbatim **full-text chunks** (`--full-text-chunks`) plus `--from-fulltext` on the extraction subcommands.

### v1 — 2026-06-28 · initial release

Initial end-to-end GraphRAG tool: document ingestion → OWL ontology merge / prune-expand → Postgres + pgvector knowledge graph → entity + intelligence-artifact extraction (`Claim`/`Finding`/`Observation`/`Event`/`Summary`/`Insight`/`Recommendation`/`StructuredTable`, backed by the VIAO ontology) → time/geography expansion → ontology-aware `simple_qa` / `deep_research` retrieval with automated evaluation → React UI + MCP server deployable to Render. Multi-LLM support (default Groq + OpenAI; Anthropic-only chat preset).
