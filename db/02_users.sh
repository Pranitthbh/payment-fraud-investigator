#!/bin/bash
# Two limited users. Nobody except fraud_admin can change payment data.
set -euo pipefail
psql -v ON_ERROR_STOP=1 -v agent_pw="$AGENT_PASSWORD" -v app_pw="$APP_PASSWORD" \
     --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<'SQL'
-- The agent's tools: read payment data only. No answers, no reports.
CREATE USER fraud_agent PASSWORD :'agent_pw';
GRANT SELECT ON customers, merchants, payments, model_scores TO fraud_agent;

-- The harness and dashboard: save progress, logs and approved reports.
CREATE USER fraud_app PASSWORD :'app_pw';
GRANT SELECT ON ALL TABLES IN SCHEMA public TO fraud_app;
GRANT INSERT, UPDATE ON investigations TO fraud_app;
GRANT INSERT ON agent_steps, case_reports TO fraud_app;
SQL
