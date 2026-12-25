"""The harness: plain Python around the AI model that keeps it safe and restartable.

The model only suggests the next tool. This code decides if the call is allowed, runs it,
saves every step, and stops at the limits. One step is either one question to the
model or one tool call. Everything is saved after each step, so a stopped case continues
from the last saved step.
"""
import json
import time
from collections.abc import Callable
from dataclasses import dataclass

from psycopg import Connection
from psycopg.types.json import Jsonb

from agent import llm, tools

PROMPT = """You are a fraud investigator at a bank. Investigate one card payment and recommend "fraud" or "not_fraud".

How to work:
1. Call customer_history, similar_payments, merchant_summary and model_score, one at a time.
2. Compare this payment with how the customer normally pays: amount, time of day, category, and activity in the last 24 hours.
3. Call save_report with your recommendation and a short report.

Rules:
- Use only facts returned by the tools. Never invent a number.
- A stolen card is often used several times in a day or two. A small, normal-looking payment soon after unusually big payments can be part of the same fraud.
- One big payment is not enough to call fraud, because honest customers also make big payments. Check in similar_payments if this customer paid this much before.
- The model score is strong evidence, but it can be wrong. Only disagree with it when at least two facts from the other tools point the other way, and name those facts.
- A new merchant alone does not mean fraud. Most customers often pay at new merchants."""

NUDGE = "Use a tool. When you have enough facts, finish by calling save_report."


@dataclass(frozen=True)
class Limits:
    steps: int = 24
    tokens: int = 60_000
    attempts: int = 3  # tries for one question to the model


def start(app: Connection, agent: Connection, payment_id: int, notes: dict | None = None) -> int:
    """Open a new case and return its number."""
    payment = tools.get_payment(agent, payment_id)
    facts = {key: payment[key] for key in ("day_and_time", "amount", "category", "merchant", "customer_age", "job", "city", "state")}
    state = {
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": "Investigate this payment:\n" + as_text(facts)},
        ],
        "steps": 0,
        "tokens": 0,
        **(notes or {}),
    }
    with app.transaction():
        return app.execute(
            "INSERT INTO investigations (payment_id, saved_state) VALUES (%s, %s) RETURNING investigation_id",
            [payment_id, Jsonb(state)],
        ).fetchone()[0]


def run(app: Connection, agent: Connection, case: int, ask: Callable = llm.chat,
        limits: Limits = Limits(), wait: Callable = time.sleep) -> str:
    """Work on a case until it needs a person, finishes or fails. Returns the status."""
    status, payment_id, state = app.execute(
        "SELECT status, payment_id, saved_state FROM investigations WHERE investigation_id = %s", [case]
    ).fetchone()
    app.commit()
    if status != "running":
        return status
    payment = tools.get_payment(agent, payment_id)

    while status == "running":
        call = next_tool_call(state["messages"])
        if state["steps"] >= limits.steps or state["tokens"] >= limits.tokens:
            status = "failed"
            save_step(app, case, state, status, "limit_reached", {"steps": state["steps"], "tokens": state["tokens"]})
        elif call is None:
            status = ask_model(app, case, state, ask, limits, wait)
        else:
            status = use_tool(app, agent, case, state, payment, call)
    return status


def next_tool_call(messages: list[dict]) -> dict | None:
    """The first tool call that has no answer yet. After a restart, work continues here."""
    answers = 0
    for message in reversed(messages):
        if message["role"] == "tool":
            answers += 1
        else:
            calls = message.get("tool_calls") or []
            return calls[answers]["function"] if answers < len(calls) else None
    return None


def ask_model(app, case, state, ask, limits, wait) -> str:
    for attempt in range(1, limits.attempts + 1):
        try:
            message, tokens = ask(state["messages"], tools.descriptions())
            break
        except (OSError, ValueError, KeyError) as error:  # connection problem or broken answer
            if attempt == limits.attempts:
                # Not "failed": the case stays open and can continue when the model is back.
                raise ConnectionError(f"The AI model did not answer {attempt} times: {error}") from error
            wait(2 ** attempt)
    state["messages"].append({
        "role": "assistant",
        "content": message.get("content") or "",
        "tool_calls": message.get("tool_calls") or [],
    })
    if not message.get("tool_calls"):
        state["messages"].append({"role": "user", "content": NUDGE})
    state["tokens"] += tokens
    save_step(app, case, state, "running", "model", {"message": message, "attempts": attempt}, tokens)
    return "running"


def use_tool(app, agent, case, state, payment, call) -> str:
    name, arguments = call["name"], call.get("arguments")
    status, problem = "running", tools.check(name, arguments)
    if problem:
        result = {"error": problem}
    elif tools.TOOLS[name].needs_approval:
        # The agent can only suggest a report. approve() saves it, and only a person calls that.
        state["draft"] = arguments
        status, result = "waiting_for_approval", {"status": "waiting for a person to approve"}
    else:
        try:
            result = tools.TOOLS[name].run(agent, payment, **arguments)
        except ValueError as error:
            result = {"error": str(error)}
    result = json.loads(as_text(result))
    state["messages"].append({"role": "tool", "tool_name": name, "content": json.dumps(result)})
    save_step(app, case, state, status, "tool", {"name": name, "arguments": arguments, "result": result})
    return status


def save_step(app, case, state, status, kind, details, tokens=0) -> None:
    """Save the log line and the progress together, so they can never disagree."""
    state["steps"] += 1
    with app.transaction():
        app.execute(
            "INSERT INTO agent_steps (investigation_id, step_number, kind, details, tokens) VALUES (%s, %s, %s, %s, %s)",
            [case, state["steps"], kind, Jsonb(details), tokens],
        )
        app.execute(
            "UPDATE investigations SET saved_state = %s, status = %s, updated_at = now() WHERE investigation_id = %s",
            [Jsonb(state), status, case],
        )


def approve(app: Connection, case: int, person: str) -> None:
    """Save the report. Only a person may call this, from the dashboard."""
    if not person.strip():
        raise ValueError("Write your name to approve a report")
    with app.transaction():
        draft = close(app, case, "approved")
        app.execute(
            "INSERT INTO case_reports (investigation_id, recommendation, report, approved_by, approved_at) "
            "VALUES (%s, %s, %s, %s, now())",
            [case, draft["recommendation"], draft["report"], person.strip()],
        )


def reject(app: Connection, case: int) -> None:
    with app.transaction():
        close(app, case, "rejected")


def close(app: Connection, case: int, status: str) -> dict:
    row = app.execute(
        "UPDATE investigations SET status = %s, updated_at = now() "
        "WHERE investigation_id = %s AND status = 'waiting_for_approval' RETURNING saved_state",
        [status, case],
    ).fetchone()
    if row is None:
        raise ValueError(f"Case {case} is not waiting for approval")
    return row[0]["draft"]


def as_text(value: object) -> str:
    return json.dumps(value, default=lambda v: float(v) if hasattr(v, "is_finite") else str(v))
