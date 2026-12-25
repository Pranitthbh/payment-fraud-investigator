"""Needs a running, loaded database. Run: uv run --env-file .env pytest"""
import os

import psycopg
import pytest
from psycopg.errors import InsufficientPrivilege, NotNullViolation


def connect(user, password_name):
    return psycopg.connect(
        host="127.0.0.1", dbname="fraud", user=user, password=os.environ[password_name]
    )


@pytest.fixture
def admin():
    with connect("fraud_admin", "ADMIN_PASSWORD") as conn:
        yield conn
        conn.rollback()


@pytest.fixture
def agent():
    with connect("fraud_agent", "AGENT_PASSWORD") as conn:
        yield conn
        conn.rollback()


@pytest.fixture
def app():
    with connect("fraud_app", "APP_PASSWORD") as conn:
        yield conn
        conn.rollback()


def test_agent_can_read_payments(agent):
    assert agent.execute("SELECT count(*) FROM payments").fetchone()[0] > 0


@pytest.mark.parametrize("table", ["customers", "merchants", "payments", "model_scores", "payment_labels"])
@pytest.mark.parametrize("user", ["agent", "app"])
@pytest.mark.parametrize("command", ["DELETE FROM {}", "TRUNCATE {} CASCADE", "DROP TABLE {}", "INSERT INTO {} DEFAULT VALUES"])
def test_payment_data_cannot_be_changed(request, user, table, command):
    with pytest.raises(InsufficientPrivilege):
        request.getfixturevalue(user).execute(command.format(table))


@pytest.mark.parametrize("user", ["agent", "app"])
def test_payment_amount_cannot_be_updated(request, user):
    with pytest.raises(InsufficientPrivilege):
        request.getfixturevalue(user).execute("UPDATE payments SET amount = 1")


@pytest.mark.parametrize("table", ["payment_labels", "case_reports", "investigations", "agent_steps"])
def test_agent_cannot_read_answers_or_reports(agent, table):
    with pytest.raises(InsufficientPrivilege):
        agent.execute(f"SELECT * FROM {table} LIMIT 1")


def test_report_needs_approval(app):
    investigation = app.execute(
        "INSERT INTO investigations (payment_id) VALUES (1) RETURNING investigation_id"
    ).fetchone()[0]
    with pytest.raises(NotNullViolation):
        app.execute(
            "INSERT INTO case_reports (investigation_id, recommendation, report) VALUES (%s, 'fraud', 'x')",
            [investigation],
        )


def test_every_payment_has_one_answer(admin):
    payments, labels = admin.execute(
        "SELECT (SELECT count(*) FROM payments), (SELECT count(*) FROM payment_labels)"
    ).fetchone()
    assert payments == labels > 0


def test_merchant_names_do_not_give_a_false_hint(admin):
    assert admin.execute("SELECT count(*) FROM merchants WHERE name LIKE 'fraud%'").fetchone()[0] == 0


def test_payment_numbers_follow_time(admin):
    out_of_order = admin.execute(
        "SELECT count(*) FROM (SELECT paid_at < lag(paid_at) OVER (ORDER BY payment_id) AS wrong FROM payments) AS p WHERE wrong"
    ).fetchone()[0]
    assert out_of_order == 0
