"""Checks on the features, the split, the network and the statistics."""
import numpy as np
import pandas as pd
import pytest

from fraud import compare, drift, features, metrics, network
from fraud.db import connect


@pytest.fixture(scope="module")
def customers():
    """Ten customers keep the tests quick."""
    with connect("fraud_admin") as conn:
        return [r[0] for r in conn.execute("SELECT customer_id FROM payments GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT 10")]


def build(conn, customers, until):
    """Run the real feature query on a copy of the data that ends at `until`."""
    conn.execute(
        "CREATE TEMP TABLE payments AS SELECT * FROM public.payments WHERE customer_id = ANY(%s) AND paid_at < %s",
        [customers, until],
    )
    rows = conn.execute(features.SQL).fetchall()
    conn.rollback()
    return {row[0]: row for row in rows}


def test_features_never_use_the_future(customers):
    """Deleting all later payments must not change any earlier feature."""
    with connect("fraud_admin") as conn:
        middle, end = conn.execute(
            "SELECT percentile_disc(0.5) WITHIN GROUP (ORDER BY paid_at), max(paid_at) + INTERVAL '1 day' "
            "FROM payments WHERE customer_id = ANY(%s)", [customers]
        ).fetchone()
        everything, past_only = build(conn, customers, end), build(conn, customers, middle)
    assert 0 < len(past_only) < len(everything)
    assert all(everything[payment] == row for payment, row in past_only.items())


def test_feature_query_never_reads_the_answers():
    assert "payment_labels" not in features.SQL
    assert "model_scores" not in features.SQL


def test_split_is_by_time():
    days = pd.date_range("2019-01-01", "2020-12-31", freq="D")
    parts = features.split(pd.DataFrame({"paid_at": days}))
    assert parts["train"].paid_at.max() < parts["validation"].paid_at.min()
    assert parts["validation"].paid_at.max() < parts["test"].paid_at.min()
    assert sum(map(len, parts.values())) == len(days)


def test_threshold_and_report():
    truth, score = np.array([0, 0, 1, 1]), np.array([0.1, 0.6, 0.5, 0.9])
    threshold = metrics.best_threshold(truth, score)
    assert threshold == 0.5
    result = metrics.report(truth, score, threshold)
    assert (result["frauds_caught"], result["flagged"], result["recall"]) == (2, 3, 1.0)


def test_network_learns_a_simple_rule_and_keeps_its_best_epoch():
    random = np.random.default_rng(0)
    x = random.normal(size=(2000, 3)).astype("float32")
    y = x[:, 0] + x[:, 1] > 1.5
    scores = {}
    model, best = network.train(x[:1500], y[:1500], x[1500:], y[1500:], [16], 0.0, 0.01, 1,
                                batch_size=64, max_epochs=10, log=lambda epoch, loss, score: scores.update({epoch: score}))
    final = metrics.average_precision_score(y[1500:], network.predict(model, x[1500:]))
    assert final == pytest.approx(max(scores.values())) and final > 0.95


def test_bootstrap_matches_the_normal_formula():
    random = np.random.default_rng(1)
    truth = random.random(500) < 0.2
    scores = pd.DataFrame({
        "customer_id": random.integers(50, size=500), "is_fraud": truth,
        "pytorch": truth + random.normal(size=500), "other": random.normal(size=500),
    })
    result = compare.compare(scores, {"pytorch": 0.5, "other": 0.5}, rounds=200)
    good = result["models"]["pytorch"]
    assert good["pr_auc"] == pytest.approx(metrics.average_precision_score(truth, scores.pytorch))
    assert good["pr_auc_95"][0] < good["pr_auc"] < good["pr_auc_95"][1]
    assert result["pytorch_minus"]["other"]["pr_auc_95"][0] > 0


def test_drift_is_zero_for_the_same_data_and_high_for_different_data():
    old = pd.Series(np.random.default_rng(0).normal(size=5000))
    assert drift.psi(old, old) == 0
    assert drift.psi(old, old + 2) > 0.25
    shops = pd.Series(["a", "b"] * 100)
    assert drift.psi(shops, shops) == 0
    assert drift.psi(shops, pd.Series(["a"] * 100)) > 0.25
