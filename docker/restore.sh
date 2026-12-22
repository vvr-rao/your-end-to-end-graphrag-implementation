#!/usr/bin/env bash
# docker compose --profile tools run --rm -e YEGI_RESTORE=<folder> restore
#
# Restores a backup made by backup.sh. Checks first, changes nothing until all
# checks pass: the SHA-256 sums, and that no database or volume to be restored
# already holds data. YEGI_RESTORE_REPLACE=yes replaces data that is there.
# Stop chat and ingestion first (`docker compose stop chat ingestion`).
set -euo pipefail
source "$(dirname "$0")/common.sh"

if [ -z "${YEGI_RESTORE:-}" ]; then
  echo "Set YEGI_RESTORE to one of the backups:" >&2
  ls /backups >&2 || true
  exit 2
fi
case "$YEGI_RESTORE" in */*|*..*) echo "YEGI_RESTORE is a folder name in backups, not a path." >&2; exit 2;; esac
src=/backups/$YEGI_RESTORE
host=$PGHOST
[ -f "$src/SHA256SUMS" ] || { echo "backups/$YEGI_RESTORE is not a YEGI backup (no SHA256SUMS)." >&2; exit 2; }
(cd "$src" && sha256sum --quiet -c SHA256SUMS) || { echo "The backup's files do not match their sums: nothing restored." >&2; exit 1; }

refuse=()
for dump in "$src"/databases/*.dump; do
  db=$(basename "$dump" .dump)
  if exists "$host" "$db" && [ "$(user_rows "$host" "$db")" != 0 ]; then refuse+=("database $db"); fi
done
for archive in "$src"/volumes/*.tar.gz; do
  [ -e "$archive" ] || continue
  v=$(basename "$archive" .tar.gz)
  if [ -n "$(ls -A "/volumes/$v")" ]; then refuse+=("volume $v"); fi
done
if [ ${#refuse[@]} -gt 0 ] && [ "${YEGI_RESTORE_REPLACE:-no}" != yes ]; then
  echo "Nothing restored: these already hold data: ${refuse[*]}." >&2
  echo "Back them up first, then repeat with -e YEGI_RESTORE_REPLACE=yes to replace them." >&2
  exit 1
fi

for dump in "$src"/databases/*.dump; do
  db=$(basename "$dump" .dump)
  recreate "$host" "$db"
  pg_restore -h "$host" -d "$db" --exit-on-error "$dump"
  echo "  database $db restored"
done
for archive in "$src"/volumes/*.tar.gz; do
  [ -e "$archive" ] || continue
  v=$(basename "$archive" .tar.gz)
  find "/volumes/$v" -mindepth 1 -delete
  tar -C "/volumes/$v" -xzf "$archive"
  chown -R 10001:10001 "/volumes/$v"  # the images' user
  echo "  volume $v restored"
done

: > /tmp/now.tsv
for dump in "$src"/databases/*.dump; do counts "$host" "$(basename "$dump" .dump)" >> /tmp/now.tsv; done
if ! diff <(sort "$src/counts.tsv") <(sort /tmp/now.tsv) > /tmp/diff.txt; then
  echo "Restored, but these row counts differ from the backup:" >&2
  cat /tmp/diff.txt >&2
  exit 1
fi
echo "Restored backups/$YEGI_RESTORE: row counts match the backup ($(wc -l < /tmp/now.tsv) tables)."
