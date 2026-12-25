"""Scores for a rare event. Accuracy is useless here: 'never fraud' is over 99% accurate."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def best_threshold(truth, score) -> float:
    """The cut-off with the best F1. Only use this on validation data."""
    precision, recall, thresholds = precision_recall_curve(truth, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1[:-1].argmax()])


def report(truth, score, threshold: float) -> dict:
    truth = np.asarray(truth, dtype=bool)
    flagged = np.asarray(score) >= threshold
    caught = int((flagged & truth).sum())
    return {
        "payments": len(truth),
        "frauds": int(truth.sum()),
        "flagged": int(flagged.sum()),
        "frauds_caught": caught,
        "precision": caught / max(int(flagged.sum()), 1),
        "recall": caught / max(int(truth.sum()), 1),
        "pr_auc": float(average_precision_score(truth, score)),
    }
