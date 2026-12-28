---
name: deploy
description: >
  Deploy this GraphRAG app to Render — guide the user through forking the repo,
  setting RENDER_API_KEY + generating a BEARER_TOKEN in .env, running render-init
  to create the backend + frontend services, monitoring the build, and the final
  manual UI token paste. Use when the user wants to deploy, publish, or push the
  app to Render. Never accepts credentials in chat.
---

# Deploy to Render

The last step. It creates two Render services from `render.yaml` — a Docker
**backend** (FastAPI + MCP) and a static **frontend** (the React UI) — wired to a
cloud Postgres. Render pulls source from a GitHub repo, so the user deploys from
**their own fork**, and the CLI drives Render's **REST API** (no "Render MCP" and
no dashboard blueprint click-through required).

## SECURITY — credentials never touch the chat
- Never read `.env`; never ask the user to paste a key or token into the chat.
- The user generates `BEARER_TOKEN` and sets `RENDER_API_KEY` in `.env`
  **themselves**. You only presence-check that a var exists (exit code, never the
  value). Do NOT run a token generator yourself — its output would print the
  secret into this conversation.

## Step 0 — Preconditions (check all before doing anything)

**(a) They deploy from their OWN fork.** `render-init` reads the `origin` remote
and tells Render to build from it, so `origin` must be a repo on the user's own
GitHub account:
```bash
git remote get-url origin
```
If `origin` is the upstream project rather than the user's account, stop and tell
them to **fork it on GitHub**, then either clone their fork or
`git remote set-url origin <their-fork-url>`. A public fork lets Render deploy
straightaway; a private fork requires the user to connect GitHub in the Render
dashboard first.

**(b) YEGI_SERVER_DATABASE_URL is the server's database.** `render-init` gives the
Render backend `YEGI_SERVER_DATABASE_URL` from `.env` as its `DATABASE_URL` (the same
database a publish writes to; never `.env`'s own `DATABASE_URL`, which with the
containers is this computer's). Settings -> Ingestion -> Server (or
`docker compose run --rm ingestion ingest server-check`) checks it and says what to
do. A graph built on this computer goes there with `publish-to-server`. For a graph
built directly against a cloud database the old way, check the build tracker's
`database` line:
```bash
uv run python scripts/build_state.py show
```
If the database step was recorded `kind=local`, **STOP**: a local docker DB won't
work in production. The user must set `DATABASE_URL` to a cloud Postgres (e.g. a
Supabase Session Pooler URL) in `.env`; and if the ontology/corpus was built
against the local DB, the pipeline must be re-run against the cloud DB before
deploying (see **setup-database**).

**(b1) Database at the latest migration.** The deployed backend expects the
schema the code was written for; it never migrates the database itself. With
`DATABASE_URL` pointing at the cloud database:
```bash
uv run python -m backend.app.cli db-status
```
If the revision is not at head, run `uv run python -m backend.app.cli db-migrate`
(with the user's OK -- it changes the live database). Migration
`0016_chunk_keywords` matters most: the two BM25 keyword routes (corpus-wide
search and the summary -> full-text source bridge, `qa.keyword_search` /
`qa.keyword_bridge`, ON by default) are silently skipped on a database without
it. It fills the keyword column for existing chunks itself: no re-ingest, no
model calls.

**(b2) Alias table judged.** If the cloud database was built before migration
0013, its `term_aliases` holds unjudged pairs (on the web-search build ~70%
were false) and the deployed app will expand queries with them. Check with
`DATABASE_URL` pointing at it: `uv run python -m backend.app.cli db-status`
(revision at head) and `mine-aliases --dry-run --show 3` (no `unjudged` line in its report). If not,
follow **ingest-corpus**, "Upgrading a graph built before the judge", with the
user's OK -- it rewrites the live alias table.

**(c) Required secrets present** (presence-check only — never print a value):
```bash
uv run python scripts/check_env.py YEGI_SERVER_DATABASE_URL OPENAI_API_KEY BEARER_TOKEN RENDER_API_KEY
```
In **DeepInfra mode** check `DEEPINFRA_API_KEY` instead of `OPENAI_API_KEY`:
```bash
uv run python scripts/check_env.py YEGI_SERVER_DATABASE_URL DEEPINFRA_API_KEY BEARER_TOKEN RENDER_API_KEY
```

**(c2) The LLM mode the database was built in.** `render-init` deploys the mode
recorded by `select_llm_mode.py` (or `--llm-mode openai|groq-openai|anthropic|deepinfra`)
and sends the backend's COMPLETE env-var set, so switching mode on an existing
service (e.g. from DeepInfra back to OpenAI) also removes the old mode's
`MODELS_CONFIG_PATH` and keys. The mode must match how the database was built:
its stored vectors come from that mode's embedder, and the embedding guard
refuses queries from a different one.

**(d) DeepInfra mode only — the backend needs two more env vars.** The image
ships every preset but no `config/models.yaml`, so set on the backend service:
`MODELS_CONFIG_PATH=config/models.deepinfra.example.yaml` and `DEEPINFRA_API_KEY`
(both declared in `render.yaml`; `render-init` pushes them from `.env`). No GPU
is needed in production: every Q&A task runs on serverless DeepSeek-V4.1-Flash
and queries embed on serverless Qwen3-Embedding-4B. The database must be the
one built in DeepInfra mode (Qwen vectors) — the embedding guard refuses an
OpenAI-embedded database, so every query fails loudly until they match.

**(e) Structured data tables (only if the build loaded them).** If
`uv run python scripts/build_state.py show` lists `structured-data` /
`structured-tables`, the tables are already in the database the app uses (they
live in its `graphrag` schema). Each question chooses whether to read them:
- **UI:** the **Use data tables** checkbox next to the mode selector (Ask page and
  conversation page). It is remembered per browser and sent with every question.
- **MCP / REST:** `use_structured_data: true` on `qa_ask` / `conversation_turn`
  (and `POST /qa`, `POST /conversations/{iri}/turns`).
- When a caller leaves it unset, `qa.use_structured_data` in
  `config/config.example.yaml` decides (the image has no `config/config.yaml`);
  it is `false`. Only if the user wants tables on for every question by default,
  set it to `true` there -- a tracked file, so commit + push to their fork before
  `render-init` / `render-deploy`, with their explicit OK. Table questions cost
  more (the table step makes extra model calls).

## Step 1 — BEARER_TOKEN (the app's own API auth)
This token protects the deployed REST/MCP API and is later pasted into the UI. If
it's missing, ask the **user** to generate one and add it to `.env` themselves —
do not run this yourself:
> In your terminal, run this and paste the result into `.env` as
> `BEARER_TOKEN=...`:
> `python -c "import secrets; print(secrets.token_urlsafe(32))"`

## Step 2 — RENDER_API_KEY (auth to Render)
If missing, point the user to
https://dashboard.render.com/u/settings#api-keys → create a key → add
`RENDER_API_KEY=...` to `.env`. If they belong to more than one Render team/owner,
`render-init` will ask for `RENDER_OWNER_ID` — have them add that too.

## Step 3 — Create the services with render-init
```bash
uv run python -m backend.app.cli render-init
```
Reads `render.yaml` + `.env`, creates the `backend` + `frontend` services against
your fork's current branch, pushes the env vars, and triggers the first deploys.
Idempotent — existing services are picked up, not duplicated.
- Multiple Render owners reported → add `RENDER_OWNER_ID` to `.env` and re-run.
- `--branch <name>` deploys a branch other than the current one; `--no-deploy`
  creates services without triggering a build.

## Step 4 — Monitor the build
Builds take several minutes (Docker backend + static frontend). Poll:
```bash
uv run python -m backend.app.cli render-status
uv run python -m backend.app.cli render-logs --service backend --since 10m
```
Or block on one service until it reaches live/failed:
```bash
uv run python -m backend.app.cli render-deploy --service backend --wait
```
Report state transitions; if a build fails, surface the logs tail and diagnose
(missing env var, DB unreachable, Docker build error).

## Step 5 — Final manual step: connect the UI
`render-init` prints the frontend URL. This one is a browser action the user must
do themselves — you cannot. Tell them to:
1. open the **frontend URL** (the Settings popup opens by itself the first time),
2. under **Connection**, paste their `BEARER_TOKEN` (the value from `.env`), and
3. press **Save and check**: it should say "CHAT: token accepted (on Render)".
   There is no INGESTION tab on Render. Profile and CHAT settings need the
   deployed database at the newest migration (Step 0, b1).

## Step 6 — Record + confirm
Once both services are live, read the URLs from `render-status` and record the
step for the cross-session tracker:
```bash
uv run python scripts/build_state.py record deploy backend=<backend-url> frontend=<frontend-url>
```
Report both URLs and note the backend serves REST at `/`, MCP at `/mcp`, and a
health check at `/health`, and that the UI needs the bearer token pasted (Step 5).

## Step 7 — Check the live app (REST + MCP)
Once the backend is live, run the smoke check against it. The bearer token is
read from `.env` and never printed. The free part first (health + MCP tools):
```bash
uv run python scripts/deploy_smoke.py --backend <backend-url> --list-only
```
Then, with the user's OK (a few cents to under a dollar per question, depending
on the mode), one question the documents answer and one the data tables answer
-- take them from the corpus's test set if there is one:
```bash
uv run python scripts/deploy_smoke.py --backend <backend-url> --doc-question "<document question>" --table-question "<table question>"
```
It checks the document answer cites document passages, and that the table
question returns table rows (`sql_result` evidence) over REST and over MCP
`qa_ask`. Skip `--table-question` checks only when the build loaded no tables
(use `--list-only` plus a UI question then). Finally ask the user to try both
questions in the UI, ticking **Use data tables** for the table question; the
evidence list shows the table, the stored query and the rows.

## Deployed from a feature branch? Move to main before deleting it
`render-init` pins each service to the branch it was created from, with
auto-deploy on that branch. After the branch is merged, move both services to
`main` BEFORE deleting the branch -- otherwise the app keeps running its last
build but pushes to main never deploy and manual redeploys fail:
```bash
uv run python -m backend.app.cli render-init --branch main
```
On existing services this changes only the deployed branch (and pushes the
env vars, as always); without `--branch` a mismatch is only reported. Then
confirm with `render-status` and delete the branch.

## Managing a running deployment
- `render-status` — current state of both services.
- `render-logs --service <backend|frontend> --since 10m` — tail logs.
- `render-deploy --service <name> [--wait] [--clear-cache]` — redeploy.
- `render-suspend --all` / `render-resume --all` — pause / resume compute
  (free-tier hours stop accruing while suspended; fully reversible).
