#!/bin/sh
# Sourced by the official image on an empty PGDATA.
(
    set -eu
    for value in "$POSTGRES_PASSWORD" "$CET433_SCHEMA_PASSWORD" "$CET433_RUNTIME_PASSWORD"; do
        case "$value" in
            REPLACE_*|*[!a-zA-Z0-9_-]*|'') printf '%s\n' 'Generate a unique URL-safe password for each database role.' >&2; exit 1 ;;
        esac
        if [ "${#value}" -lt 20 ]; then
            printf '%s\n' 'Database passwords must contain at least 20 characters.' >&2
            exit 1
        fi
    done
    if [ "$POSTGRES_PASSWORD" = "$CET433_SCHEMA_PASSWORD" ] || [ "$POSTGRES_PASSWORD" = "$CET433_RUNTIME_PASSWORD" ] ||
       [ "$CET433_SCHEMA_PASSWORD" = "$CET433_RUNTIME_PASSWORD" ]; then
        printf '%s\n' 'Database role passwords must be distinct.' >&2
        exit 1
    fi
    psql --no-psqlrc --set=ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<'SQL'
\getenv schema_password CET433_SCHEMA_PASSWORD
\getenv runtime_password CET433_RUNTIME_PASSWORD
BEGIN;
CREATE ROLE cet433_schema LOGIN PASSWORD :'schema_password';
CREATE ROLE cet433_runtime LOGIN PASSWORD :'runtime_password';
REVOKE ALL ON DATABASE :"DBNAME" FROM PUBLIC;
ALTER DATABASE :"DBNAME" OWNER TO cet433_schema;
GRANT CONNECT ON DATABASE :"DBNAME" TO cet433_runtime;
REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO cet433_runtime;
COMMIT;
SQL
)
