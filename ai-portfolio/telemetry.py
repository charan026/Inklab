"""Unsupervised telemetry anomaly detection; synthetic reproducible benchmark."""
import argparse
import json
from functools import lru_cache
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["cpu_pct", "latency_ms", "error_pct", "requests_per_sec"]


def normal(rng, n):
    load = rng.uniform(0.15, 0.85, n)
    return np.column_stack([30+65*load+rng.normal(0, 3, n), 40+70*load+rng.normal(0, 8, n),
        rng.uniform(0.05, 1.0, n), 50+800*load+rng.normal(0, 20, n)]).clip(min=0)


@lru_cache(maxsize=1)
def train():
    rng = np.random.default_rng(42)
    training = normal(rng, 2000)
    calibration = normal(rng, 500)
    regular = normal(rng, 500)
    anomalous = normal(rng, 150)
    anomalous[:50, 1] += rng.uniform(150, 400, 50)
    anomalous[50:100, 2] += rng.uniform(5, 12, 50)
    anomalous[100:, 0] = rng.uniform(1, 12, 50)
    test = np.vstack([regular, anomalous])
    truth = np.r_[np.zeros(len(regular), dtype=int), np.ones(len(anomalous), dtype=int)]
    model = make_pipeline(StandardScaler(), IsolationForest(n_estimators=150, random_state=42))
    model.fit(training)
    threshold = float(np.quantile(-model.score_samples(calibration), 0.95))
    scores = -model.score_samples(test)
    flags = (scores >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(truth, flags, average="binary", zero_division=0)
    return model, threshold, {"training_normal": len(training), "calibration_normal": len(calibration),
        "test_normal": len(regular), "test_anomaly": len(anomalous), "threshold": threshold,
        "precision": float(p), "recall": float(r), "f1": float(f),
        "roc_auc": float(roc_auc_score(truth, scores)), "average_precision": float(average_precision_score(truth, scores)),
        "false_positive_rate": float(flags[:len(regular)].mean())}


def predict(features):
    values = np.asarray(features, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all() or (values < 0).any() or values[0] > 100 or values[2] > 100:
        raise ValueError("Provide 4 nonnegative values in feature order; percentages must be <= 100")
    model, threshold, _ = train()
    score = float(-model.score_samples(values.reshape(1, -1))[0])
    return {"features": dict(zip(FEATURES, values.tolist())), "anomaly_score": score,
            "threshold": threshold, "alert": score >= threshold}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--values", nargs=4, type=float, default=[65, 450, 8, 500])
    args = parser.parse_args()
    print(json.dumps(train()[2] if args.evaluate else predict(args.values), indent=2))


if __name__ == "__main__":
    main()
