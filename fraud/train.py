"""Train the two baselines and the PyTorch model, and track every run with MLflow.

Settings and thresholds are chosen on validation data only.
The test period is scored once per model, at the end.

Run: uv run --env-file .env python -m fraud.train
"""
import json
from pathlib import Path

import mlflow
import numpy as np
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud import features, metrics, network
from fraud.db import connect

ROOT = Path(__file__).parent.parent
TRACKING = f"sqlite:///{ROOT / 'mlflow.db'}"
AGENT_MODEL = "pytorch"  # the model whose scores the agent and the dashboard use

SETTINGS = {
    "logistic_regression": [{"alpha": 100.0}, {"alpha": 1.0}],
    # Without min_samples_leaf and l2_regularization this model was unstable, because fraud is so rare.
    "gradient_boosting": [
        {"learning_rate": rate, "max_iter": rounds, "max_leaf_nodes": leaves, "min_samples_leaf": 200, "l2_regularization": 10}
        for rate, rounds, leaves in [(0.1, 200, 31), (0.05, 500, 31), (0.05, 500, 63)]
    ],
    "pytorch": [
        {"hidden": [64, 32], "dropout": 0.1, "learning_rate": 1e-3, "fraud_weight": 1},
        {"hidden": [256, 128], "dropout": 0.2, "learning_rate": 1e-3, "fraud_weight": 1},
        {"hidden": [256, 128], "dropout": 0.2, "learning_rate": 1e-3, "fraud_weight": 10},
    ],
}


def fit(name, settings, x, y, x_val, y_val):
    """Return the trained model and a function that gives risk scores."""
    if name == "pytorch":
        def log(epoch, loss, score):
            mlflow.log_metrics({"loss": loss, "epoch_validation_pr_auc": score}, step=epoch)

        model, best_epoch = network.train(x, y, x_val, y_val, log=log, **settings)
        mlflow.log_metric("best_epoch", best_epoch)
        return model, lambda data: network.predict(model, data)
    if name == "logistic_regression":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **settings))
    else:
        model = HistGradientBoostingClassifier(early_stopping=False, random_state=0, **settings)
    model.fit(x, y)
    return model, lambda data: model.predict_proba(data)[:, 1]


def save_model(name, model, example) -> str:
    """Save the model in the MLflow registry and return its version number."""
    options = {"name": "model", "registered_model_name": f"fraud-{name}"}
    if name == "pytorch":
        signature = infer_signature(example, network.predict(model, example))
        info = mlflow.pytorch.log_model(model, signature=signature, serialization_format="pickle", **options)
    else:
        info = mlflow.sklearn.log_model(model, input_example=example, serialization_format="cloudpickle", **options)
    return str(info.registered_model_version)


def save_scores(version: str, payment_ids, scores) -> None:
    """Replace the scores in the database that the agent and the dashboard read."""
    with connect("fraud_admin") as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM model_scores WHERE model_version = %s", [version])
        with cur.copy("COPY model_scores (payment_id, model_version, score) FROM STDIN") as copy:
            for payment_id, score in zip(payment_ids.tolist(), scores.tolist()):
                copy.write_row((payment_id, version, score))


def main() -> None:
    (ROOT / "results").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING)
    mlflow.set_experiment("payment-fraud")
    parts = features.split(features.load())
    inputs = {part: features.model_inputs(frame).to_numpy() for part, frame in parts.items()}
    truth = {part: frame.is_fraud.to_numpy() for part, frame in parts.items()}

    results, test_scores = {}, {}
    for name, choices in SETTINGS.items():
        best = None
        for settings in choices:
            with mlflow.start_run(run_name=name) as run:
                mlflow.log_params({"model": name, **settings})
                model, score = fit(name, settings, inputs["train"], truth["train"],
                                   inputs["validation"], truth["validation"])
                pr_auc = average_precision_score(truth["validation"], score(inputs["validation"]))
                mlflow.log_metric("validation_pr_auc", pr_auc)
                print(f"{name} {settings}: validation PR-AUC {pr_auc:.4f}", flush=True)
            if best is None or pr_auc > best["pr_auc"]:
                best = {"pr_auc": pr_auc, "model": model, "score": score, "settings": settings, "run": run.info.run_id}

        validation = best["score"](inputs["validation"])
        threshold = metrics.best_threshold(truth["validation"], validation)
        test = best["score"](inputs["test"])
        test_scores[name] = test
        with mlflow.start_run(run_id=best["run"]):
            version = save_model(name, best["model"], inputs["train"][:5])
            result = {
                "settings": best["settings"],
                "version": version,
                "threshold": threshold,
                "validation": metrics.report(truth["validation"], validation, threshold),
                "test": metrics.report(truth["test"], test, threshold),
            }
            for part in ("validation", "test"):
                mlflow.log_metrics({f"final_{part}_{key}": value for key, value in result[part].items()})
            mlflow.log_metric("threshold", threshold)
        results[name] = result
        print(f"{name} version {version} on test:", result["test"], flush=True)

        if name == AGENT_MODEL:
            ids = np.concatenate([parts[p].payment_id for p in ("validation", "test")])
            save_scores(f"fraud-{name}-v{version}", ids, np.concatenate([validation, test]))

    test_frame = parts["test"]
    scores = test_frame[["payment_id", "customer_id", "is_fraud"]].assign(**test_scores)
    scores.to_parquet(ROOT / "data" / "test_scores.parquet")
    (ROOT / "results" / "models.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
