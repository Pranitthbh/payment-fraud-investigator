"""Database connections. Each user has only the rights it needs (see db/02_users.sh)."""
import os

import psycopg

PASSWORDS = {
    "fraud_admin": "ADMIN_PASSWORD",
    "fraud_agent": "AGENT_PASSWORD",
    "fraud_app": "APP_PASSWORD",
}


def connect(user: str, **options) -> psycopg.Connection:
    return psycopg.connect(
        host=os.environ.get("DB_HOST", "127.0.0.1"),
        dbname="fraud",
        user=user,
        password=os.environ[PASSWORDS[user]],
        **options,
    )
