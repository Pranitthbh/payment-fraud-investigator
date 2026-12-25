"""Has later data changed since training? Compares each month with the training data.

PSI (population stability index) compares two histograms. Common rule of thumb:
under 0.1 = stable, 0.1 to 0.25 = some change, over 0.25 = big change.

Run: uv run --env-file .env python -m fraud.drift
"""
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from fraud import features
from fraud.train import TRACKING

ROOT = Path(__file__).parent.parent
WATCHED = ["amount", "hour", "distance_km", "customer_age", "payments_last_day", "hours_since_last", "category"]


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    if pd.api.types.is_numeric_dtype(expected):
        edges = np.unique(expected.quantile(np.linspace(0, 1, bins + 1)[1:-1]))
        expected, actual = (np.searchsorted(edges, s.dropna(), side="right") for s in (expected, actual))
    old = pd.Series(expected).value_counts(normalize=True)
    new = pd.Series(actual).value_counts(normalize=True)
    old, new = old.align(new, fill_value=0)
    old, new = old.clip(lower=1e-4), new.clip(lower=1e-4)  # avoids log(0) for empty bins
    return float(((new - old) * np.log(new / old)).sum())


def main() -> None:
    frame = features.load()
    train = frame[frame.paid_at < features.VALIDATION_START]
    later = frame[frame.paid_at >= features.VALIDATION_START]
    months = []
    for month, rows in later.groupby(later.paid_at.dt.strftime("%Y-%m")):
        months.append({
            "month": month,
            "payments": len(rows),
            "fraud_percent": 100 * float(rows.is_fraud.mean()),
            "psi": {name: psi(train[name], rows[name]) for name in WATCHED},
        })
    result = {"training_fraud_percent": 100 * float(train.is_fraud.mean()), "months": months}
    (ROOT / "results" / "drift.json").write_text(json.dumps(result, indent=2) + "\n")

    mlflow.set_tracking_uri(TRACKING)
    mlflow.set_experiment("payment-fraud-drift")
    with mlflow.start_run(run_name="monthly-drift"):
        for step, month in enumerate(months):
            mlflow.log_metrics({f"psi_{k}": v for k, v in month["psi"].items()}, step=step)
        mlflow.log_dict(result, "drift.json")
    for month in months:
        print(month["month"], f"fraud {month['fraud_percent']:.2f}%",
              {k: round(v, 3) for k, v in month["psi"].items()})


if __name__ == "__main__":
    main()
