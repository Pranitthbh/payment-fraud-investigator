"""Tests the harness with a fake model that follows a script. Needs the database, but no AI."""
import json
from decimal import Decimal

import pytest

from agent import harness, tools
from fraud.db import connect

REPORT = {"recommendation": "fraud", "report": "The amount is far above what this customer normally pays. " * 3}


def call(name, **arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


class FakeModel:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.seen = []

    def __call__(self, messages, descriptions):
        self.seen.append(json.loads(json.dumps(messages)))
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer, 100


@pytest.fixture
def agent():
    with connect("fraud_agent", autocommit=True) as conn:
        yield conn


@pytest.fixture
def app(monkeypatch):
    """Real saving, but cleaned up after the test."""
    with connect("fraud_app") as conn:
        first = conn.execute("SELECT coalesce(max(investigation_id), 0) FROM investigations").fetchone()[0]
        conn.commit()
        yield conn
        conn.rollback()
    with connect("fraud_admin") as admin:
        for table in ("case_reports", "agent_steps", "investigations"):
            admin.execute(f"DELETE FROM {table} WHERE investigation_id > %s", [first])


@pytest.fixture
def case(app, agent):
    return harness.start(app, agent, 5000)


def run(app, agent, case, model, **options):
    return harness.run(app, agent, case, ask=model, wait=lambda seconds: None, **options)


def saved(app, case):
    row = app.execute("SELECT status, saved_state FROM investigations WHERE investigation_id = %s", [case]).fetchone()
    app.commit()
    return row


def test_report_waits_for_a_person(app, agent, case):
    model = FakeModel(call("customer_history", days=90), call("save_report", **REPORT))
    assert run(app, agent, case, model) == "waiting_for_approval"
    assert app.execute("SELECT count(*) FROM case_reports WHERE investigation_id = %s", [case]).fetchone()[0] == 0
    app.commit()

    harness.approve(app, case, "Pranith")
    saved_report = app.execute(
        "SELECT recommendation, approved_by FROM case_reports WHERE investigation_id = %s", [case]
    ).fetchone()
    app.commit()
    assert saved_report == ("fraud", "Pranith")
    with pytest.raises(ValueError, match="not waiting"):
        harness.approve(app, case, "Pranith")


def test_case_cannot_be_approved_early_or_without_a_name(app, agent, case):
    with pytest.raises(ValueError, match="not waiting"):
        harness.approve(app, case, "Pranith")
    with pytest.raises(ValueError, match="name"):
        harness.approve(app, case, " ")


def test_rejected_report_is_not_saved(app, agent, case):
    run(app, agent, case, FakeModel(call("save_report", **REPORT)))
    harness.reject(app, case)
    assert saved(app, case)[0] == "rejected"
    assert app.execute("SELECT count(*) FROM case_reports WHERE investigation_id = %s", [case]).fetchone()[0] == 0


def test_stopped_case_continues_from_saved_step(app, agent, case):
    # The computer stops after one tool call and one more answer from the model.
    first = FakeModel(call("customer_history", days=30), call("merchant_summary"), KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run(app, agent, case, first)
    status, state = saved(app, case)
    assert (status, state["steps"]) == ("running", 4)

    # A new connection and a new model: only the saved state is left.
    with connect("fraud_app") as new_app:
        second = FakeModel(call("save_report", **REPORT))
        assert run(new_app, agent, case, second) == "waiting_for_approval"
    assert second.seen[0] == state["messages"]
    assert saved(app, case)[1]["steps"] == 6
    steps = app.execute(
        "SELECT step_number, kind FROM agent_steps WHERE investigation_id = %s ORDER BY step_number", [case]
    ).fetchall()
    assert steps == [(1, "model"), (2, "tool"), (3, "model"), (4, "tool"), (5, "model"), (6, "tool")]


def test_stop_between_question_and_tool_runs_the_tool_next(app, agent, case, monkeypatch):
    real = harness.use_tool
    monkeypatch.setattr(harness, "use_tool", lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        run(app, agent, case, FakeModel(call("merchant_summary")))
    monkeypatch.setattr(harness, "use_tool", real)
    model = FakeModel(call("save_report", **REPORT))
    assert run(app, agent, case, model) == "waiting_for_approval"
    assert model.seen[0][-1]["tool_name"] == "merchant_summary"


@pytest.mark.parametrize("bad", [
    call("delete_payments"),
    call("customer_history", days="all"),
    call("customer_history", days=100000),
    call("customer_history", days=True),
    call("customer_history"),
    call("merchant_summary", merchant_id=5),
    call("save_report", recommendation="maybe", report=REPORT["report"]),
    call("save_report", recommendation="fraud", report="Bad."),
])
def test_wrong_tool_calls_are_refused_and_explained(app, agent, case, bad):
    model = FakeModel(bad, call("save_report", **REPORT))
    assert run(app, agent, case, model) == "waiting_for_approval"
    assert "error" in json.loads(model.seen[1][-1]["content"])


def test_two_tool_calls_in_one_answer(app, agent, case):
    both = call("merchant_summary")
    both["tool_calls"] += call("similar_payments")["tool_calls"]
    model = FakeModel(both, call("save_report", **REPORT))
    run(app, agent, case, model)
    assert [m.get("tool_name") for m in model.seen[1][-2:]] == ["merchant_summary", "similar_payments"]


def test_answer_without_a_tool_gets_a_reminder(app, agent, case):
    model = FakeModel({"role": "assistant", "content": "It looks like fraud."}, call("save_report", **REPORT))
    assert run(app, agent, case, model) == "waiting_for_approval"
    assert model.seen[1][-1]["content"] == harness.NUDGE


@pytest.mark.parametrize("limits", [harness.Limits(steps=3), harness.Limits(tokens=150)])
def test_limits_stop_the_case(app, agent, case, limits):
    model = FakeModel(*[call("merchant_summary")] * 10)
    assert run(app, agent, case, model, limits=limits) == "failed"
    kind = app.execute(
        "SELECT kind FROM agent_steps WHERE investigation_id = %s ORDER BY step_number DESC LIMIT 1", [case]
    ).fetchone()[0]
    assert kind == "limit_reached"


def test_model_is_asked_again_after_a_connection_problem(app, agent, case):
    model = FakeModel(ConnectionError("down"), TimeoutError(), call("save_report", **REPORT))
    assert run(app, agent, case, model) == "waiting_for_approval"


def test_case_stays_open_when_the_model_is_down(app, agent, case):
    with pytest.raises(ConnectionError):
        run(app, agent, case, FakeModel(*[ConnectionError("down")] * 3))
    assert saved(app, case)[0] == "running"
    assert run(app, agent, case, FakeModel(call("save_report", **REPORT))) == "waiting_for_approval"


def test_tools_only_show_the_past(agent):
    """Tool results must be the same as if later payments did not exist."""
    payment = tools.get_payment(agent, 2000)
    history = tools.customer_history(agent, payment, 365)
    before = agent.execute(
        "SELECT count(*) FROM payments WHERE customer_id = %s AND payment_id < 2000", [payment["customer_id"]]
    ).fetchone()[0]
    assert history["payments"] == before
    assert all(p["paid_at"] <= str(payment["paid_at"]) for p in history["last_payments_newest_first"])


def test_big_payments_are_recent_and_over_3_times_the_average(agent):
    payment = tools.get_payment(agent, 2000)
    earlier = agent.execute(
        "SELECT amount, paid_at > %s - INTERVAL '48 hours' FROM payments WHERE customer_id = %s AND payment_id < 2000 "
        "ORDER BY payment_id DESC", [payment["paid_at"], payment["customer_id"]]
    ).fetchall()
    # A small "average" of 1 cent makes every recent payment big, so the 48 hours are tested too.
    for average in (tools.customer_history(agent, payment, 365)["average_amount"], Decimal("0.01")):
        rows = agent.execute(tools.BIG_PAYMENTS, {**payment, "average_amount": average}).fetchall()
        assert [r[1] for r in rows] == [a for a, recent in earlier if recent and a >= 3 * average][:8]


def test_the_agent_user_is_the_one_reading(agent):
    assert agent.execute("SELECT current_user").fetchone()[0] == "fraud_agent"
