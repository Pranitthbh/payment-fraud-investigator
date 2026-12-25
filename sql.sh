#!/bin/bash
# Open the SQL prompt, or run one file: ./sql.sh queries/01_select.sql
# Read-only, so a wrong query cannot damage the data.
cd "$(dirname "$0")" || exit 1
run=(docker compose exec -e PGOPTIONS="-c default_transaction_read_only=on")
if [ $# -eq 0 ]; then
  exec "${run[@]}" db psql -U fraud_admin fraud
else
  exec "${run[@]}" -T db psql -U fraud_admin fraud -v ON_ERROR_STOP=1 < "$1"
fi
