"""Build the model inputs from the database and split them by time."""
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.db import connect

SQL = Path(__file__).with_name("features.sql").read_text()
CACHE = Path(__file__).parent.parent / "data" / "features.parquet"

# Train on the past, tune on the next 3 months, test on the last 6 months.
VALIDATION_START = pd.Timestamp("2020-04-01")
TEST_START = pd.Timestamp("2020-07-01")

CATEGORIES = [
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
    "health_fitness", "home", "kids_pets", "misc_net", "misc_pos", "personal_care",
    "shopping_net", "shopping_pos", "travel",
]


def load() -> pd.DataFrame:
    """Read the features and the answers. The slow query runs once, then comes from a file."""
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    with connect("fraud_admin") as conn, conn.cursor() as cur:
        cur.execute(SQL)
        frame = pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])
        labels = pd.DataFrame(
            cur.execute("SELECT payment_id, is_fraud FROM payment_labels").fetchall(),
            columns=["payment_id", "is_fraud"],
        )
    frame = frame.merge(labels, on="payment_id", validate="one_to_one")
    CACHE.parent.mkdir(exist_ok=True)
    frame.to_parquet(CACHE)
    return frame


def split(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "train": frame[frame.paid_at < VALIDATION_START],
        "validation": frame[(frame.paid_at >= VALIDATION_START) & (frame.paid_at < TEST_START)],
        "test": frame[frame.paid_at >= TEST_START],
    }


def model_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Numbers only. Uses one row at a time, so nothing can leak between train and test."""
    amount = frame.amount
    no_history = frame.earlier_payments == 0
    usual = frame.usual_amount.fillna(amount)
    usual_in_category = frame.usual_in_category.fillna(usual)
    out = pd.DataFrame({
        "log_amount": np.log1p(amount),
        "amount_vs_usual": np.log(amount / usual),
        "amount_vs_maximum": np.log(amount / frame.usual_maximum.fillna(amount)),
        "amount_vs_category": np.log(amount / usual_in_category),
        "weekend": (frame.weekday >= 6).astype(float),
        "customer_age": frame.customer_age.astype(float),
        "log_city_pop": np.log1p(frame.city_pop),
        "distance_km": frame.distance_km,
        "no_history": no_history.astype(float),
        "log_earlier_payments": np.log1p(frame.earlier_payments),
        "category_share": frame.earlier_in_category / frame.earlier_payments.clip(lower=1),
        "payments_last_hour": frame.payments_last_hour.astype(float),
        "payments_last_day": frame.payments_last_day.astype(float),
        "log_spent_last_day": np.log1p(frame.spent_last_day),
        # A customer with no earlier payment gets 30 days.
        "log_hours_since_last": np.log1p(frame.hours_since_last.fillna(720)),
    })
    for category in CATEGORIES:
        out[f"category_{category}"] = (frame.category == category).astype(float)
    for hour in range(24):
        out[f"hour_{hour:02}"] = (frame.hour == hour).astype(float)
    return out.astype("float32")
