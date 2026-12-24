#!/usr/bin/env bash
# docker compose --profile upgrade run --rm pg-upgrade
#
# Copies every database from Postgres 16 (the volume of the `postgres` service
# before M6) to Postgres 17, by dump and restore: the data files of the two
# versions are not compatible. Postgres 16 runs only inside this container, on a
# local socket, and is stopped when the script ends, however it ends; the
# container is removed (--rm). The old volume is kept.
# Before: stop anything else using the old volume (`docker ps`).
set -euo pipefail
source "$(dirname "$0")/common.sh"

data=/var/lib/postgresql/data
volume=${OLD_VOLUME:-the Postgres 16 volume}
echo "Reading Postgres 16 from the volume $volume."
if [ ! -f "$data/PG_VERSION" ]; then
  echo "Nothing copied: the volume $volume holds no Postgres data." >&2
  echo "If your data is in another volume (docker volume ls: look for one ending in _ontologist_pg_data)," >&2
  echo "set YEGI_PG16_VOLUME=<its full name> in .env, or run from the folder that created it, and try again." >&2
  echo "(If Docker created $volume just now, it is empty; remove it with: docker volume rm $volume)" >&2
  exit 1
fi
if [ "$(cat "$data/PG_VERSION")" != 16 ]; then
  echo "Nothing copied: the volume $volume holds Postgres $(cat "$data/PG_VERSION") data, not 16." >&2
  exit 2
fi
if [ -f "$data/postmaster.pid" ]; then
  echo "Nothing copied: another Postgres may still be using the volume $volume (it has a postmaster.pid)." >&2
  echo "Stop it first: docker ps, then docker stop <name> (stop, not remove). Then try again." >&2
  echo "If nothing is using it, it was not shut down cleanly: start the old setup once and stop it." >&2
  exit 1
fi

old=/tmp/pg16
mkdir -p "$old" && chown postgres "$old"
stop_old() {
  if gosu postgres pg_ctl -D "$data" status > /dev/null 2>&1; then
    gosu postgres pg_ctl -D "$data" -m fast -w stop > /dev/null && echo "Stopped Postgres 16."
  fi
}
trap stop_old EXIT
gosu postgres pg_ctl -D "$data" -l "$old/server.log" -w -t 120 \
  -o "-c listen_addresses='' -c unix_socket_directories=$old" start > /dev/null \
  || { cat "$old/server.log" >&2; echo "Postgres 16 did not start." >&2; exit 1; }

new=$NEW_HOST
old_version=$(psql -h "$old" -d postgres -AtX -c "SHOW server_version_num")
new_version=$(psql -h "$new" -d postgres -AtX -c "SHOW server_version_num")
if [ "$old_version" -ge 170000 ] || [ "$new_version" -lt 170000 ]; then
  echo "Expected Postgres 16 in the volume and 17 on $new; found $old_version and $new_version." >&2
  exit 2
fi

dbs=$(databases "$old")
old_rows=0
for db in $dbs; do old_rows=$((old_rows + $(user_rows "$old" "$db"))); done
if [ "$old_rows" = 0 ]; then
  echo "Nothing copied: Postgres 16 in the volume $volume holds no user data (databases: ${dbs//$'\n'/, })." >&2
  echo "If your data is in another volume (docker volume ls: look for one ending in _ontologist_pg_data)," >&2
  echo "set YEGI_PG16_VOLUME=<its full name> in .env, or run from the folder that created it, and try again." >&2
  exit 1
fi
refuse=()
for db in $dbs; do
  if exists "$new" "$db" && [ "$(user_rows "$new" "$db")" != 0 ]; then refuse+=("$db"); fi
done
if [ ${#refuse[@]} -gt 0 ]; then
  echo "Nothing copied: Postgres 17 already has data in: ${refuse[*]}." >&2
  echo "Was the upgrade done before? If not, back up Postgres 17 and remove those databases first." >&2
  exit 1
fi

echo "Copying from Postgres $(psql -h "$old" -d postgres -AtX -c 'SHOW server_version') to $(psql -h "$new" -d postgres -AtX -c 'SHOW server_version'):"
: > /tmp/old.tsv
: > /tmp/new.tsv
for db in $dbs; do
  recreate "$new" "$db"
  pg_dump -h "$old" -d "$db" -Fc | pg_restore -h "$new" -d "$db" --exit-on-error
  counts "$old" "$db" >> /tmp/old.tsv
  counts "$new" "$db" >> /tmp/new.tsv
  echo "  $db: $(awk -F'\t' -v d="$db" '$1 == d { t++; n += $3 } END { printf "%d tables, %d rows", t, n }' /tmp/new.tsv)"
done
if ! diff /tmp/old.tsv /tmp/new.tsv > /tmp/diff.txt; then
  echo "Copied, but these row counts differ:" >&2
  cat /tmp/diff.txt >&2
  exit 1
fi
echo "Done: row counts match in every table ($(wc -l < /tmp/new.tsv) tables)."
echo "Postgres 16's volume $volume is kept. When you no longer need it: docker volume rm $volume"
