---
name: manage-documents
description: >
  List, add, replace, remove, restore or delete for good the documents and data
  tables of an already-built knowledge graph, through the INGESTION engine (the
  same commands and checks as the browser's Documents and Data tables pages).
  Shows what a deletion changes before doing it. Use when the corpus changes —
  new documents to add, or ones to remove, replace or bring back.
---

# Manage documents and data tables

Everything goes through `ingest` commands of the INGESTION engine, in the form the
**run-ingestion** skill describes ("How to run the commands"); the examples use
`docker compose exec ingestion ingest ...`. Never call `delete-document`,
`register-documents` or another pipeline command directly: the engine refuses a
change while a run is unfinished (publishing that run would undo it), and keeps the
browser's view the same.

**Every removal needs the user's explicit yes, after they have seen its effects.**

## List

```
docker compose exec ingestion ingest documents
docker compose exec ingestion ingest documents --status DELETED
docker compose exec ingestion ingest tables
```
Each document is listed with its status, its passages, its title and, on the next
line, its identifier (the IRI the other commands take). `documents` also lists the
files the last run could not read, with the reason.

## Add documents (or tables)

Put the new files in the documents (or tables) folder and start a run with the
**run-ingestion** skill, usually with the ontology already in the graph
(`--current-ontology --ontology-mode keep`, or `expand-only` to also add classes
from the new documents). Documents already in the graph are skipped at no cost, and
a removed (not deleted for good) document whose file is back is restored from what
is stored.

## Remove a document (it can be restored)

1. Show the effects (reads only):
   `docker compose exec ingestion ingest document-impact <iri>`
   Relay what is removed and what stays (information other documents support
   stays).
2. After the user's yes:
   `docker compose exec ingestion ingest delete-document <iri>`
   The file itself is never touched.

Restore it later (no model calls):
`docker compose exec ingestion ingest restore-document <iri>`

## Delete a document for good

Irreversible: what only this document supports is removed and it cannot be
restored. **Only the user deletes for good**, in the browser or their own
terminal: this project's settings deny it to Claude Code. Show the effects first
(free, allowed):
`docker compose exec ingestion ingest document-impact <iri> --hard`
Relay them, say plainly that this cannot be undone, then hand it over: the
browser's Documents page → the document → **Delete for good** (tick the box), or
in their own terminal (not here):
`docker compose exec ingestion ingest delete-document <iri> --hard`
Never try to run it from here, in any form.

## Replace a document with a new version

Remove the old one (above), put the new file in the documents folder, and start a
run (Add documents).

## Data tables

Effects first (free, allowed): `docker compose exec ingestion ingest table-impact <name>`.
Deleting a table is permanent, so **only the user does it**, in the browser (Data
tables → the table → Delete) or in their own terminal (not here; denied to Claude
Code): `docker compose exec ingestion ingest delete-table <name>` (its metadata and
links go too; the file is never touched). Loading it again is a new run with the
tables folder.

## On the server

These change the graph on this computer. The server's graph changes only when a run
is published to it (run-ingestion skill, Step 7).
