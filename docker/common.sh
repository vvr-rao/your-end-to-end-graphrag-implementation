# Shared by backup.sh, restore.sh and pg-upgrade.sh (sourced, not run).

# Databases of a server, without templates and without `postgres` unless it holds tables.
databases() {
  local host=$1
  for db in $(psql -h "$host" -d postgres -AtX -c \
      "SELECT datname FROM pg_database WHERE NOT datistemplate AND datallowconn ORDER BY 1"); do
    if [ "$db" = postgres ] && [ "$(user_tables "$host" postgres)" = 0 ]; then continue; fi
    echo "$db"
  done
}

user_tables() {
  psql -h "$1" -d "$2" -AtX -c "SELECT count(*) FROM pg_tables WHERE schemaname NOT IN ('pg_catalog', 'information_schema')"
}

exists() {
  [ "$(psql -h "$1" -d postgres -AtX -c "SELECT count(*) FROM pg_database WHERE datname = '$2'")" = 1 ]
}

# Exact rows of every table: "<database>\t<schema.table>\t<rows>", sorted.
counts() {
  local host=$1 db=$2
  psql -h "$host" -d "$db" -AtX -F $'\t' -c "
    SELECT '$db', format('%s.%s', table_schema, table_name),
           (xpath('/row/c/text()', query_to_xml(format('SELECT count(*) AS c FROM %I.%I', table_schema, table_name),
                                                 false, true, '')))[1]::text::bigint
    FROM information_schema.tables
    WHERE table_type = 'BASE TABLE' AND table_schema NOT IN ('pg_catalog', 'information_schema')
    ORDER BY 2" | sort
}

# Rows a user put there: a freshly migrated database has only its version rows.
user_rows() {
  counts "$1" "$2" | awk -F'\t' '$2 !~ /\.(alembic_version|graph_version_state)$/ { n += $3 } END { print n + 0 }'
}

recreate() {
  local host=$1 db=$2
  if exists "$host" "$db"; then psql -h "$host" -d postgres -qAtX -c "DROP DATABASE \"$db\" WITH (FORCE)"; fi
  createdb -h "$host" "$db"
}
