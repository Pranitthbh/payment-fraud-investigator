"""The five tools the agent may use.

Reading tools connect as fraud_agent, which can only read payment data. They only
show what was known when the payment was made, never later payments.
"""
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from psycopg import Connection
from psycopg.rows import dict_row

MODELS_FILE = Path(__file__).parent.parent / "results" / "models.json"

PAYMENT = """
SELECT p.payment_id, p.paid_at, to_char(p.paid_at, 'FMDay HH24:MI') AS day_and_time, p.amount, p.category,
       m.name AS merchant, p.customer_id, p.merchant_id, c.job, c.city, c.state,
       extract(year FROM age(p.paid_at, c.birth_date))::int AS customer_age
FROM payments AS p
JOIN customers AS c USING (customer_id)
JOIN merchants AS m USING (merchant_id)
WHERE p.payment_id = %s
"""

CUSTOMER_SUMMARY = """
SELECT count(*) AS payments, round(avg(amount), 2) AS average_amount, max(amount) AS biggest_amount,
       round(100.0 * avg((extract(hour FROM paid_at) >= 22 OR extract(hour FROM paid_at) < 6)::int), 1)
           AS percent_at_night_22h_to_6h,
       count(*) FILTER (WHERE paid_at > %(paid_at)s - INTERVAL '24 hours') AS payments_last_24_hours,
       coalesce(sum(amount) FILTER (WHERE paid_at > %(paid_at)s - INTERVAL '24 hours'), 0) AS spent_last_24_hours
FROM payments
WHERE customer_id = %(customer_id)s AND payment_id < %(payment_id)s
  AND paid_at > %(paid_at)s - make_interval(days => %(days)s)
"""

LAST_PAYMENTS = """
SELECT to_char(paid_at, 'YYYY-MM-DD HH24:MI') AS paid_at, amount, category
FROM payments
WHERE customer_id = %(customer_id)s AND payment_id < %(payment_id)s
ORDER BY payment_id DESC
LIMIT 8
"""

BIG_PAYMENTS = """
SELECT to_char(paid_at, 'YYYY-MM-DD HH24:MI') AS paid_at, amount, category
FROM payments
WHERE customer_id = %(customer_id)s AND payment_id < %(payment_id)s
  AND paid_at > %(paid_at)s - INTERVAL '48 hours' AND amount >= 3 * %(average_amount)s
ORDER BY payment_id DESC
LIMIT 8
"""

SIMILAR = """
SELECT (SELECT json_build_object('payments', count(*), 'average_amount', round(avg(amount), 2),
                                 'biggest_amount', max(amount),
                                 'payments_this_big_or_bigger', count(*) FILTER (WHERE amount >= %(amount)s))
        FROM payments
        WHERE customer_id = %(customer_id)s AND category = %(category)s AND payment_id < %(payment_id)s
       ) AS this_customer_same_category_before,
       (SELECT json_build_object('payments', count(*), 'median_amount',
                                 percentile_cont(0.5) WITHIN GROUP (ORDER BY amount),
                                 'percent_smaller_than_this_payment',
                                 round(100.0 * avg((amount < %(amount)s)::int), 1))
        FROM payments
        WHERE category = %(category)s AND payment_id < %(payment_id)s
          AND paid_at > %(paid_at)s - INTERVAL '30 days'
       ) AS all_customers_same_category_last_30_days
"""

MERCHANT = """
SELECT count(*) AS payments_last_30_days, round(avg(amount), 2) AS average_amount, max(amount) AS biggest_amount,
       (SELECT count(*) FROM payments
        WHERE merchant_id = %(merchant_id)s AND customer_id = %(customer_id)s AND payment_id < %(payment_id)s
       ) AS earlier_payments_by_this_customer
FROM payments
WHERE merchant_id = %(merchant_id)s AND payment_id < %(payment_id)s
  AND paid_at > %(paid_at)s - INTERVAL '30 days'
"""


def get_payment(conn: Connection, payment_id: int) -> dict:
    with conn.cursor(row_factory=dict_row) as cur:
        payment = cur.execute(PAYMENT, [payment_id]).fetchone()
    if payment is None:
        raise ValueError(f"There is no payment {payment_id}")
    return payment


def customer_history(conn: Connection, payment: dict, days: int) -> dict:
    with conn.cursor(row_factory=dict_row) as cur:
        summary = cur.execute(CUSTOMER_SUMMARY, {**payment, "days": days}).fetchone()
        last = cur.execute(LAST_PAYMENTS, payment).fetchall()
        big = cur.execute(BIG_PAYMENTS, {**payment, "average_amount": summary["average_amount"]}).fetchall()
    return {
        "days": days, **summary, "last_payments_newest_first": last,
        "payments_over_3_times_average_in_last_48_hours": big,
    }


def similar_payments(conn: Connection, payment: dict) -> dict:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(SIMILAR, payment).fetchone()


def merchant_summary(conn: Connection, payment: dict) -> dict:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(MERCHANT, payment).fetchone()


def alert_level() -> float:
    """The cut-off chosen on validation data."""
    return model_facts()["threshold"]


def model_facts() -> dict:
    return json.loads(MODELS_FILE.read_text())["pytorch"]


def model_score(conn: Connection, payment: dict) -> dict:
    row = conn.execute(
        "SELECT score FROM model_scores WHERE payment_id = %s ORDER BY scored_at DESC LIMIT 1",
        [payment["payment_id"]],
    ).fetchone()
    if row is None:
        raise ValueError("This payment has no model score")
    level, earlier = alert_level(), model_facts()["validation"]  # earlier months, never the test period
    return {
        "risk_score": round(row[0], 3),
        "alert_level": round(level, 3),
        "model_says": "fraud" if row[0] >= level else "not_fraud",
        "earlier_months": f"{earlier['frauds_caught']} of {earlier['flagged']} payments at or above the alert level were "
                          f"fraud. {earlier['frauds'] - earlier['frauds_caught']} frauds were below it.",
        "note": "0 is low risk, 1 is high risk. The model can be wrong.",
    }


@dataclass(frozen=True)
class Tool:
    description: str
    parameters: dict  # name -> JSON schema of that argument. All are required.
    run: Callable | None = None
    needs_approval: bool = False


TOOLS = {
    "customer_history": Tool(
        "How this customer normally pays: number of payments, usual and biggest amount, "
        "activity in the last 24 hours, the last 8 payments, and unusually big payments in the last 48 hours. Only shows payments before this one.",
        {"days": {"type": "integer", "minimum": 1, "maximum": 365, "description": "How many days to look back, e.g. 90"}},
        customer_history,
    ),
    "similar_payments": Tool(
        "Compares the amount with this customer's earlier payments in the same category, "
        "and with all customers' payments in that category.",
        {},
        similar_payments,
    ),
    "merchant_summary": Tool(
        "Activity at this merchant in the last 30 days, and if this customer has paid there before.",
        {},
        merchant_summary,
    ),
    "model_score": Tool("The risk score from the fraud model for this payment.", {}, model_score),
    "save_report": Tool(
        "Finish the case. A person must approve the report before it is saved.",
        {
            "recommendation": {"type": "string", "enum": ["fraud", "not_fraud"]},
            "report": {
                "type": "string", "minLength": 80, "maxLength": 2000,
                "description": "3 to 6 simple sentences: the main facts with numbers, then the reason for the recommendation",
            },
        },
        needs_approval=True,
    ),
}


def descriptions() -> list[dict]:
    """The tools in the format the model expects."""
    return [
        {"type": "function", "function": {
            "name": name,
            "description": tool.description,
            "parameters": {"type": "object", "properties": tool.parameters, "required": list(tool.parameters)},
        }}
        for name, tool in TOOLS.items()
    ]


def check(name: str, arguments: object) -> str | None:
    """Return what is wrong with a tool call, or None if it is fine."""
    if name not in TOOLS:
        return f"There is no tool called {name!r}. Use one of: {', '.join(TOOLS)}"
    rules = TOOLS[name].parameters
    if not isinstance(arguments, dict):
        return "Arguments must be an object"
    if set(arguments) != set(rules):
        return f"{name} needs exactly these arguments: {', '.join(rules) or 'none'}"
    for key, rule in rules.items():
        value = arguments[key]
        if rule["type"] == "integer":
            if type(value) is not int or not rule["minimum"] <= value <= rule["maximum"]:
                return f"{key} must be a whole number from {rule['minimum']} to {rule['maximum']}"
        elif not isinstance(value, str):
            return f"{key} must be text"
        elif "enum" in rule and value not in rule["enum"]:
            return f"{key} must be one of: {', '.join(rule['enum'])}"
        elif not rule.get("minLength", 0) <= len(value.strip()) <= rule.get("maxLength", 10_000):
            return f"{key} must have {rule['minLength']} to {rule['maxLength']} characters"
    return None
