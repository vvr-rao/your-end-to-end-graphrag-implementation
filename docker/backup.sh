#!/usr/bin/env bash
# docker compose --profile tools run --rm backup
#
# Every database on the compose Postgres (graph, control, conversations and
# any copies a run keeps), the data volumes (cache, runs, ontologies, build reports, uploaded files) and a
# manifest with SHA-256 sums, in ./backups/yegi-<time>/. Keys (.env) are never
# included. Stop running ingestion first, so the databases agree.
set -euo pipefail
source "$(dirname "$0")/common.sh"

stamp=$(date -u +%Y%m%dT%H%M%SZ)
name=yegi-$stamp
out=/backups/$name
mkdir -p "$out/databases" "$out/volumes"
host=$PGHOST

dbs=$(databases "$host")
echo "Backing up to backups/$name"
for db in $dbs; do
  pg_dump -h "$host" -d "$db" -Fc -f "$out/databases/$db.dump"
  counts "$host" "$db" >> "$out/counts.tsv"
  echo "  database $db: $(du -h "$out/databases/$db.dump" | cut -f1)"
done
for v in cache runs ontologies build staging; do
  if [ -d "/volumes/$v" ] && [ -n "$(ls -A "/volumes/$v")" ]; then
    tar -C "/volumes/$v" -czf "$out/volumes/$v.tar.gz" .
    echo "  volume $v: $(du -h "$out/volumes/$v.tar.gz" | cut -f1)"
  fi
done
server=$(psql -h "$host" -d postgres -AtX -c "SHOW server_version")
{
  echo "{"
  echo "  \"created_at\": \"$stamp\","
  echo "  \"postgres\": \"$server\","
  echo "  \"databases\": [$(for db in $dbs; do printf '"%s",' "$db"; done | sed 's/,$//')],"
  echo "  \"volumes\": [$(cd "$out/volumes" && for f in *.tar.gz; do [ -e "$f" ] && printf '"%s",' "${f%.tar.gz}"; done | sed 's/,$//')],"
  echo "  \"keys\": \"not included: .env stays on your computer\""
  echo "}"
} > "$out/manifest.json"
(cd "$out" && find . -type f ! -name SHA256SUMS -printf '%P\n' | sort | xargs sha256sum > SHA256SUMS)
# Files belong to whoever owns the backups folder (on Linux, you, not root).
chown -R "$(stat -c %u:%g /backups)" "$out"
echo "Done: backups/$name ($(du -sh "$out" | cut -f1)). Restore with:"
echo "  docker compose --profile tools run --rm -e YEGI_RESTORE=$name restore"
