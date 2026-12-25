"""How sure are we about the results, and does PyTorch really beat the baselines?

We resample whole customers, not single payments: the frauds of one customer
happen together, so they are not independent (customer bootstrap).

Run: uv run python -m fraud.compare
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
ROUNDS = 1000


def pr_auc(truth: np.ndarray, weight: np.ndarray) -> float:
    """Average precision for rows already sorted from highest to lowest score."""
    caught = np.cumsum(truth * weight)
    flagged = np.cumsum(weight)
    keep = truth & (weight > 0)
    return float((caught[keep] / flagged[keep] * weight[keep]).sum() / caught[-1])


def interval(values: list[float]) -> list[float]:
    return np.percentile(values, [2.5, 97.5]).tolist()


def compare(scores: pd.DataFrame, thresholds: dict[str, float], rounds: int = ROUNDS) -> dict:
    """95% intervals per model, and for PyTorch minus each baseline on the same samples."""
    truth = scores.is_fraud.to_numpy()
    codes, customers = pd.factorize(scores.customer_id)
    names = list(thresholds)
    # Add a tiny tie-break by row order so every model has one fixed order.
    orders = {n: np.argsort(-scores[n].to_numpy(), kind="stable") for n in names}
    # Per-customer totals make precision and recall quick to recompute.
    frauds = np.bincount(codes, truth)
    flagged = {n: np.bincount(codes, scores[n].to_numpy() >= thresholds[n]) for n in names}
    caught = {n: np.bincount(codes, (scores[n].to_numpy() >= thresholds[n]) & truth) for n in names}

    samples = {n: {"precision": [], "recall": [], "pr_auc": []} for n in names}
    random = np.random.default_rng(0)
    for _ in range(rounds):
        times = np.bincount(random.integers(len(customers), size=len(customers)), minlength=len(customers))
        for n in names:
            samples[n]["precision"].append((times @ caught[n]) / (times @ flagged[n]))
            samples[n]["recall"].append((times @ caught[n]) / (times @ frauds))
            samples[n]["pr_auc"].append(pr_auc(truth[orders[n]], times[codes[orders[n]]]))

    result = {
        "customers": len(customers), "payments": len(scores), "frauds": int(truth.sum()), "rounds": rounds,
        "models": {
            n: {
                "precision": caught[n].sum() / flagged[n].sum(),
                "recall": caught[n].sum() / frauds.sum(),
                "pr_auc": pr_auc(truth[orders[n]], np.ones(len(truth))),
                **{f"{metric}_95": interval(values) for metric, values in samples[n].items()},
            }
            for n in names
        },
        "pytorch_minus": {},
    }
    for n in names:
        if n != "pytorch":
            gap = np.subtract(samples["pytorch"]["pr_auc"], samples[n]["pr_auc"])
            result["pytorch_minus"][n] = {
                "pr_auc": result["models"]["pytorch"]["pr_auc"] - result["models"][n]["pr_auc"],
                "pr_auc_95": interval(gap),
            }
    return result


def main() -> None:
    models = json.loads((ROOT / "results" / "models.json").read_text())
    thresholds = {name: model["threshold"] for name, model in models.items()}
    scores = pd.read_parquet(ROOT / "data" / "test_scores.parquet")
    # Some simulated customers have only fraud payments, which makes them easier to catch.
    only_fraud = scores.groupby("customer_id").is_fraud.transform("all")
    result = {
        "all_customers": compare(scores, thresholds),
        "without_only_fraud_customers": compare(scores[~only_fraud], thresholds),
    }
    (ROOT / "results" / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
