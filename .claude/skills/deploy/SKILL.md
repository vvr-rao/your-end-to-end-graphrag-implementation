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

**(b) The server's database is ready.** `render-init` gives the Render backend
`YEGI_SERVER_DATABASE_URL` from `.env` as its `DATABASE_URL` (the database a publish
writes to; never `.env`'s own `DATABASE_URL`, which with the containers is this
computer's). Check it (writes nothing):
```
docker compose exec ingestion ingest server-check
```
It must say OK: the address, the password, encryption, the `vector` and `pg_trgm`
extensions and the migration are checked, each with what to do (the **setup**
skill, Step 4). Creating or migrating YEGI's tables there needs the user's own yes:
**Prepare the server** in Settings → Ingestion → Server, or
`docker compose exec ingestion ingest prepare-server` typed in their own terminal.
A graph gets there by a publish (the **run-ingestion** skill, Step 7), before or
after the deploy.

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
`docker compose exec ingestion ingest tables` lists data tables, the tables are already in the database the app uses (they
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
This token protects the deployed REST/MCP API (a public app that spends the
user's provider keys) and is later pasted into the UI. `render-init` and
`deploy_smoke.py` refuse an empty token, the example's placeholder and any token
under 32 characters. If it is missing or weak, ask the **user** to write a fresh
one into `.env` themselves — do not run this yourself (it is denied here):
> In your terminal, in the clone: `python3 scripts/new_token.py`
> (without Python: `docker run --rm -v "${PWD}:/w" -w /w python:3.12-slim python scripts/new_token.py`).
> It changes only the BEARER_TOKEN line and does not show the token; open `.env`
> in your editor to copy it into the browser.

On Render (`ENV=production`), an address that sends 10 wrong tokens within a
minute is refused for 5 minutes (HTTP 429); the backend log shows the count, the
address and the header it was read from (`cf-connecting-ip`, set by Cloudflare in
front of Render; else the last `x-forwarded-for` entry, which on Render can be a
proxy shared by everyone; `YEGI_CLIENT_IP_HEADER` names another), never the token.

## Step 2 — RENDER_API_KEY (auth to Render)
If missing, point the user to
https://dashboard.render.com/u/settings#api-keys → create a key → add
`RENDER_API_KEY=...` to `.env`. If they belong to more than one Render team/owner,
`render-init` will ask for `RENDER_OWNER_ID` — have them add that too.
Before it changes anything, `render-init` checks the key with one free Render call
and prints `RENDER_API_KEY: ok`, `refused` (create a new key) or `no access to the
owner` (the key's workspace is not `RENDER_OWNER_ID`); the key is never shown.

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

## Step 6 — Confirm
Once both services are live, read the URLs from `render-status`. Report both URLs and note the backend serves REST at `/`, MCP at `/mcp`, and a
health check at `/health`, and that the UI needs the bearer token pasted (Step 5).

## Step 7 — Check the live app (REST + MCP)
Once the backend is live, run the smoke check against it. The bearer token is
read from `.env` and never printed. The free part first (health + MCP tools):
```bash
docker compose run --rm --no-deps --entrypoint python ingestion scripts/deploy_smoke.py --backend <backend-url> --list-only
```
Then, with the user's OK (a few cents to under a dollar per question, depending
on the mode), one question the documents answer and one the data tables answer
-- take them from the corpus's test set if there is one:
```bash
docker compose run --rm --no-deps --entrypoint python ingestion scripts/deploy_smoke.py --backend <backend-url> --doc-question "<document question>" --table-question "<table question>"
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
