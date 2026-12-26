# live-small: a two-document example with two data tables

A small corpus for checking a whole ingestion run end to end (documents, data
tables and a test set) in minutes and for under a dollar. Everything in it is
invented for YEGI's tests.

| Path | What it is |
|---|---|
| `documents/northfield_cells_review_2025.txt` | Annual review of an invented Finnish battery-cell maker |
| `documents/battery_metals_market_note.txt` | A market note on battery-metal prices |
| `tables/companies.csv` | 300 companies: id, name, country, sector, founded, employees |
| `tables/prices.csv` | 480 rows: monthly prices of four battery metals, 2016-01 to 2025-12 |
| `testset.json` | 3 questions: one from the documents, two that need a data table |
| `generate.py` | Writes the two tables again (fixed seed, same files) and prints the gold values |

The answers in the test set:
- q001: Kokkola, 8 GWh;
- q002: 15 companies in Chile, from `companies`;
- q003: 12,094.14 US$ a tonne of lithium carbonate in June 2025, from `prices`.

## Running it

In the UI: **New run**, then choose `examples/live-small/documents` as the
documents, `examples/live-small/tables` as the data tables and
`examples/live-small/testset.json` as the test set.

From the command line:

```
uv run python -m backend.app.cli ingest start --documents examples/live-small/documents --structured-data examples/live-small/tables --core-only --testset examples/live-small/testset.json --max-cost-usd 2
```

Measured cost of one GUIDED run on 2026-12-26, with an empty cache and an empty
database each time:

| Preset | Cost |
|---|---|
| OpenAI | $0.61 |
| Groq + OpenAI | $0.76 (with 16 tasks on Groq; the preset now keeps 2 there) |
| Anthropic | $1.79 |
| DeepInfra serverless | $0.18 |

The spending limit has to cover the largest request's worst case before that
request is sent. With Anthropic, one `class_proposal` request on Opus (64,000
output tokens) holds about $1.50, so that preset needs a limit of $3 or more,
even though the run spends less. Make the plan says so when the limit is too low,
with the lowest limit that works.
