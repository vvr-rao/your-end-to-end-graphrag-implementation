# Phase 1: acceptance by hand

One list to go through on a fresh clone, from installing to a graph published on Render.
Do it in order; tick a box when what you see matches. About $2 of model use in all.

- **Free**: no model is asked, or only a provider's free model list. A plan also sends a few
  tiny requests to read your rate limits (about $0.0003 in all).
- **PAID**: asks a model. The cost is what the same step cost when it was measured (December
  2026, OpenAI preset); every run has a spending limit it cannot pass.
- **LIVE**: writes to your Supabase database or uses your Render services.

| Part | Cost |
|---|---|
| A-C. Install, the port check, the browser's reasons | free |
| D. GUIDED run with the prebuilt Finance ontology, and 2 questions | about $1.20 (run limit $5) |
| E. A run driven from Claude Code | at most about $0.65 (limit $2) |
| F. Backup and restore | free, 1 question about $0.10 |
| G. Publish to Render | LIVE; free, 1 question about $0.10 |
| H. Chromebook, CHAT only | free, 1 question about $0.10 |

**You need:** Docker, Python 3.9 or newer (a Mac's own is enough), an OpenAI key, Claude Code,
and for G the Supabase project and Render services of the README's "Deploy to Render".

**A folder with two subfolders for the runs**, for example `~/yegi-check-docs`:

- `filings/documents` with two short financial filings (PDF), and `filings/tables` with one
  small CSV of figures from one of them;
- `live-small`, a copy of this repository's `examples/live-small`.

## A. Install with one command (free)

- [ ] A1. In your own terminal window, clone into a folder with a **new name** (Docker names
      the stack after the folder):
      ```
      git clone https://github.com/vvr-rao/your-end-to-end-graphrag-implementation yegi-check
      cd yegi-check
      ```
- [ ] A2. Leave an older clone's stack running and run the setup. It stops before anything is
      started or written, names that clone's folder and the ports, and gives the command that
      stops it:
      ```
      python3 scripts/setup.py
      ```
- [ ] A3. Run the command it gave (`docker compose -p <name> stop`: that clone keeps its data),
      then the setup again. It makes `.env` and says that a token was written, without showing it.
- [ ] A4. It asks for the documents folder. Drag `~/yegi-check-docs` into the terminal, press
      Enter: it shows the folder's path.
- [ ] A5. `.env` opens in your editor, at `OPENAI_API_KEY` if the editor can open at a line (set
      `EDITOR` to choose one), else the setup names the line. **First paste a wrong key**
      (`sk-wrong`), save, press Enter in the terminal. The images are built (several minutes the
      first time) and the check says that OpenAI refused the key. The key is not shown.
- [ ] A6. Answer Y, paste the right key, save, press Enter: "the key works".
- [ ] A7. The stack starts and the browser opens http://localhost:8080. Copy `BEARER_TOKEN` from
      `.env` (the setup names its line) into Settings, **Save and check**: both services accept it.
- [ ] A8. Choose the OpenAI preset: its key shows OK.
- [ ] A9. Scroll through the terminal: neither the key nor the token is anywhere in it.
- [ ] A10. In Claude Code, opened in this folder, ask it to run the setup command. It is denied.

## B. The browser says why something is not running (free)

- [ ] B1. In `.env`, put `short` in place of the token (keep the real one aside), then
      `docker compose up -d`. Within 15 seconds the browser says that CHAT and INGESTION are not
      running, that the token is 5 characters long, and what to run.
- [ ] B2. Put the token back, empty `OPENAI_API_KEY=` (keep the key aside), `docker compose up -d`.
      The browser says that CHAT cannot answer: `OPENAI_API_KEY` is not set. Put the key back,
      `docker compose up -d`: the message goes away.
- [ ] B3. `docker compose stop chat`. The browser says that nothing answers at the address, that the
      port may be in use, and what to run. `docker compose up -d` brings it back.

## C. The servers' log lines (free)

- [ ] C1. `docker compose logs chat` has one line `INFO backend.app.main: CHAT started (log level
      INFO, database ok)` for each start; `docker compose logs ingestion` has INGESTION's.

## D. GUIDED, with the prebuilt Finance ontology as it is (PAID, about $1; limit $5)

- [ ] D1. INGESTION, **New run**, GUIDED: documents `filings/documents`, tables `filings/tables`,
      ontology **Finance**, **use it as it is**, this computer only, limit $5.
- [ ] D2. Free: make the plan. It has **no ontology-building step, no ontology review and no
      ontology cost**. Two 10-Qs and one table were estimated at $1.05 ($0.31 to $2.37).
- [ ] D3. PAID: start. Measured: $0.95 to $0.99, 8 to 10 minutes.
- [ ] D4. The run waits for the table's metadata. A column such as "Total revenues" is linked to
      `Revenue`, and says how (exact name, other name or model). A query that lists one figure by
      period has the class of that figure's column. Approve it in the browser.
- [ ] D5. On the run's page that review says **approved by the user, in the browser**.
- [ ] D6. PAID, about $0.10 each: in CHAT, with **Use data tables** on, ask for one company's
      revenue and net income by name, then for "the company's". The figures match the filing and
      the sources open.

## E. A run driven from Claude Code (PAID, at most about $0.65; limit $2)

- [ ] E1. Open Claude Code in the clone and say: "Run an ingestion, GUIDED: documents
      `live-small/documents`, tables `live-small/tables`, test set `live-small/testset.json`,
      with the ontology already in the graph, unchanged, this computer only, limit $2."
- [ ] E2. It shows the plan and the estimate and waits. After your yes, Claude Code asks once more
      before `ingest start`. (The same example with an ontology built for it cost $0.61 to $0.64;
      this run builds none.)
- [ ] E3. The run shows in the browser too. It waits for the table metadata; Claude relays that and
      waits. Say yes.
- [ ] E4. `docker compose exec ingestion ingest status <run>` in your terminal: the review says
      **approved by Claude Code, for the user**, not "by the user".
- [ ] E5. The test set's report is on the run's page: 3 of 3 (2 of 3 can happen: answers vary).

A command typed after `!` in Claude Code has no terminal, so an approval given that way is
recorded as "a command without a terminal". For "the user, in a terminal", use your own window.

## F. Backup and restore (free, then one question)

- [ ] F1. No run is going on. `docker compose --profile tools run --rm backup` names a folder in
      `backups/`. It lists three databases and the volumes; its manifest says that keys are not
      included.
- [ ] F2. Change something: delete one conversation in CHAT.
- [ ] F3. `docker compose stop chat ingestion`, then restore. It **refuses**, because there is data:
      ```
      docker compose --profile tools run --rm -e YEGI_RESTORE=<folder> restore
      ```
- [ ] F4. The same with `-e YEGI_RESTORE_REPLACE=yes` added before `restore`. This replaces this
      clone's data. Every table's row count matches the backup.
- [ ] F5. `docker compose up -d`: the deleted conversation is back. PAID, about $0.10: a question is
      answered with sources.

## G. Publish to Render (LIVE)

This replaces the graph your Render app uses. The server's conversations stay, a backup is taken
first, and **Roll back the server** gives the old graph back.

- [ ] G1. LIVE: after the merge to `main`, both services show **Live** on Render.
- [ ] G2. The backend's Logs on Render have `INFO backend.app.main: CHAT started (log level INFO,
      database ok)`.
- [ ] G3. Put `YEGI_SERVER_DATABASE_URL` (Supabase, Session pooler, port 5432) in `.env`, then
      `docker compose up -d`. Settings, Ingestion, **Server** says OK. If it says "Not prepared
      yet" or asks for a migration, press **Prepare the server** (LIVE).
- [ ] G4. Free: on the last run's page, **Check what would be sent**: the size is within the quota
      and every check passes.
- [ ] G5. LIVE: **Publish to the server**. It names the backup and ends with the counts matching.
- [ ] G6. On the Render address, paste the token of the Render backend. There is no INGESTION tab.
      PAID, about $0.10: a question from D or E is answered from the new graph.
- [ ] G7. Free: the smoke check passes. It uses the `BEARER_TOKEN` in this clone's `.env`, so that
      must be the one on Render:
      ```
      docker compose run --rm ingestion python scripts/deploy_smoke.py --backend https://<backend>.onrender.com --list-only
      ```
- [ ] G8. LIVE, if you want the old graph back: **Roll back the server** on the run's page.

## H. Chromebook, CHAT only (free, then one question)

- [ ] H1. In the Linux terminal: clone as in A1, then `python3 scripts/setup.py --chat-only`. It asks
      for no documents folder and starts only CHAT, its database and the web app.
- [ ] H2. The browser shows CHAT, no INGESTION tab, and "CHAT only" at the top right.
- [ ] H3. Copy the backup folder of F1 into `backups/` there, then:
      ```
      docker compose stop chat
      docker compose --profile tools run --rm -e YEGI_RESTORE=<folder> restore
      docker compose up -d chat ui
      ```
- [ ] H4. The Mac's conversations are in History. PAID, about $0.10: a question is answered with
      sources.

## Afterwards

`docker compose stop` in `yegi-check` frees the ports and keeps its data. Start your usual clone
with `docker compose up -d` in its own folder.
