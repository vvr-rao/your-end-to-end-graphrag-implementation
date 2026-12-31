---
name: setup
description: Set YEGI up on this computer after a git clone, the same way the browser's first visit does — the containers, .env, the model preset and its keys, a check that the machine fits, and (optionally) the server a graph is published to. Then hand over to the run-ingestion skill. Use when the user wants to "build", "set up", "get started with", or "install" the app, choose or switch the LLM provider/preset, or fix a key or server problem. Never accepts credentials in chat.
---

# Set up YEGI (containers, preset, keys, server)

Users need only Docker. Everything below runs in bash, zsh and PowerShell. Keys
and passwords go in `.env`, typed by the user in their own editor: **never ask for
one in chat, never print one**, and never read `.env` (presence is checked by the
engine, which shows only a status).

## Step 1 — Docker and the stack

**The setup command does this whole step.** Ask the user to run it in their own
terminal window, in the clone (never here, also not with `!`: it opens `.env`, it is
denied in this project's settings, and it refuses to run without a terminal):
`python3 scripts/setup.py` (Windows: `python scripts\setup.py`; a small computer:
add `--chat-only`). It checks Docker and the ports (it names another YEGI clone that
uses them), makes `.env` with a fresh token, asks for the documents folder, opens
`.env` at the key, checks the key for free, starts the stack and opens the browser.
When it is done, go to Step 2. By hand, or to fix one part:

1. `docker compose version` must work. If not, the user installs Docker Desktop
   (Windows, macOS) or Docker Engine with the compose plugin (Linux).
2. If there is no `.env` yet, the user copies `.env.example` to `.env` (in their
   file manager or editor) and fills in, at least:
   - `BEARER_TOKEN`: the shared token (the browser asks for it). The user writes
     a fresh one into `.env` by running, in their own terminal (never here: you
     do not write `.env`, and the command is denied in this project's settings),
     `python3 scripts/new_token.py`, or without Python
     `docker run --rm -v "${PWD}:/w" -w /w python:3.12-slim python scripts/new_token.py`.
     With the example's placeholder or a token under 32 characters CHAT and
     INGESTION serve nothing, and the browser says why and what to run;
   - `YEGI_DOCUMENTS`: the folder with their documents (Windows: `C:/Users/me/docs`);
     `YEGI_TABLES`: their data tables, if they are elsewhere;
   - the keys of the preset they will choose (Step 2 lists them).
3. Start it (the first build downloads and builds the images; it takes a while):
   ```
   docker compose up -d --build
   ```
   Then `docker compose ps`: `chat`, `ui` and `ingestion` running, `migrate` exited 0.
4. Does the full setup fit this machine?
   ```
   docker compose run --rm ingestion diagnose
   ```
   If it says the full setup does not fit (small machines such as a Chromebook),
   offer CHAT only: `docker compose up -d chat ui` (asking questions works; building
   a graph does not), or the no-Docker form of the **run-ingestion** skill.
5. The browser: http://localhost:8080, paste the `BEARER_TOKEN`.

## Step 2 — Model preset (once; it can be changed later)

```
docker compose exec ingestion ingest preset
```
It lists each preset with its providers, cost, speed, whether it rents a GPU, the
numbers measured on the 2-document example, and the keys it needs. Relay them,
recommend the one the list marks recommended unless the user has a reason, and
let the user choose. Then:
```
docker compose exec ingestion ingest preset <name>
```
The browser's first visit asks the same question; either place stores it.

## Step 3 — Keys

```
docker compose exec ingestion ingest keys
```
It checks every key the preset needs with each provider's free model list (no
tokens) and prints, per provider: OK, missing, refused, or no access to a model the
preset uses. Nothing is planned, started or resumed until every key is OK. For any
other status, tell the user exactly:

1. edit `.env` (the key named in the message);
2. run `docker compose up -d` (a container reads `.env` only when it is created;
   this recreates the ones whose settings changed);
3. run `ingest keys` again (or press Check again in Settings).

If a refused key is reported as unchanged after that, the container still has the
old value: `docker compose up -d` was not run, or `.env` was saved elsewhere.

## Step 4 — The server (only if the graph will also be used on a server)

The server is a Supabase database behind a Render deployment (see the **deploy**
skill for Render itself). The user puts its address in `.env` as
`YEGI_SERVER_DATABASE_URL`: in Supabase, **Connect → Session pooler** (port 5432),
with the database password filled in. Then `docker compose up -d` and:
```
docker compose exec ingestion ingest server-check
```
Relay its state and what to do: no address, cannot connect, password refused, not
encrypted, the transaction pooler (port 6543: use the session pooler), missing
extensions (Supabase → Database → Extensions: enable `vector` and `pg_trgm`), not
migrated, or OK. Creating or migrating YEGI's tables there writes to the server and
needs the user's own yes: they press **Prepare the server** in Settings →
Ingestion → Server, or type in their own terminal (not here)
`docker compose exec ingestion ingest prepare-server` and confirm.

## Step 5 — Build the graph

Hand over to the **run-ingestion** skill.

## Switching the preset later

`ingest preset <name>`, then `ingest keys`. A run keeps the preset it started with.
A graph's passages are tied to the embedding model they were made with: a preset
with another embedding model refuses to add to that graph (start a new graph, or
keep the preset).
