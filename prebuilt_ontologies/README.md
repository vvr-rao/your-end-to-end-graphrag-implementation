# Prebuilt ontologies

One folder per domain. INGESTION lists every folder here that has a
`manifest.yaml`; New run offers it once it is approved.

## What a domain folder holds

| File | What it is |
|---|---|
| `manifest.yaml` | Title and summary; the base (pinned source files, each with its sha256); links to the core ontologies; how it is built (`min_companies`, `wide_support`, `expected_classes` for the estimate, `corrections` a person made in the review, the files the copy check reads, as patterns inside a `check-sources` folder); what CHOOSE FOR ME looks for in a sample (`detect`); the licences and the exact licence statement; and `approved:` (the hash of `additions.owl`, set by `prebuilt approve`) |
| `statements.yaml` (or another set) | Hand-written classes every build keeps, with their other names. Written fresh, CC BY 4.0 |
| `corpus.yaml` | Which company, sector, source and filing each build document is, so support can be counted by company and sector |
| `LICENSES.txt` | Every licence and copyright holder of what is shipped. Its third-party parts are also in the repository's THIRD_PARTY_NOTICES, which goes into the ingestion image |
| `sources/` | Source files that are not elsewhere in the repository (e.g. the OMG Commons library) |
| `additions.owl` | Written by the build and saved by its last step after your review: the classes from the build documents, with their provenance, and the links judged between the base's own look-alike classes. Committed, so nobody who uses it has to build it |

## Adding a domain

1. Make a folder `prebuilt_ontologies/<id>/` with the files above. Only sources
   whose licence allows shipping them in the images; put each one's notices in
   `LICENSES.txt`.
2. Describe the build documents in `corpus.yaml`, and add the build task to
   every models preset if the domain needs a new one.
3. Put the build documents and a `check-sources` folder (the files the
   manifest's `check_sources` name) under one folder, set `YEGI_DOCUMENTS` to it
   and `docker compose up -d`. A missing check file stops the plan.
4. Build it (paid), in the containers:
   `docker compose exec ingestion ingest start --build-prebuilt <id> --documents /data/documents/<subfolder> --ontology-mode expand-only --corpus full --where local --max-cost-usd <limit>`
   (or the run-ingestion skill). It merges the base, runs expand-only, keeps
   the classes at least `min_companies` companies support (spellings counted
   together) that are finance or business concepts: they sit under one of
   `finance_parents`, are a reported concept of `finance_taxonomies`, or hold one
   of `finance_names` in their own name. Of those it keeps the ones `wide_support` companies
   support, or `min_companies` of one of the `financial_sectors` in `corpus.yaml`; merges synonyms, writes fresh descriptions, runs the copy
   and name check, and stops at the
   `review-prebuilt` review: the run's page in the browser lists the kept classes
   (parent, other names, description, companies) and the dropped ones with the
   reason. Protégé is optional: the page has `additions.owl` to download.
   Approving saves `additions.owl` and its hash in `manifest.yaml` (the
   working copy's `prebuilt_ontologies/` is mounted into the ingestion container).
5. Commit the domain folder: `additions.owl` and `manifest.yaml` together (neither is
   ignored by git, and both go into the ingestion image). A changed `additions.owl` or source file is
   refused until it is approved again.

The code is generic: `backend/app/prebuilt/` reads the manifest and does not
name a domain.
