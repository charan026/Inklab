"""Handwritten digit recognition with held-out evaluation using scikit-learn digits."""
import argparse
import json
from functools import lru_cache
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@lru_cache(maxsize=1)
def train():
    data = load_digits()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.25, stratify=data.target, random_state=42)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, random_state=42))
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)
    metrics = {"train_samples": len(y_train), "test_samples": len(y_test),
               "accuracy": float(accuracy_score(y_test, prediction)),
               "macro_f1": float(f1_score(y_test, prediction, average="macro")),
               "confusion_matrix": confusion_matrix(y_test, prediction, labels=list(range(10))).tolist()}
    return model, metrics, x_test, y_test


def predict(pixels):
    pixels = np.asarray(pixels, dtype=float)
    if pixels.shape not in {(64,), (8, 8)} or not np.isfinite(pixels).all() or not ((0 <= pixels) & (pixels <= 16)).all():
        raise ValueError("Expected 8x8 or 64 finite pixel intensities in [0, 16]")
    model, _, _, _ = train()
    probabilities = model.predict_proba(pixels.reshape(1, -1))[0]
    ranked = np.argsort(-probabilities)[:3]
    return {"digit": int(ranked[0]), "top3": [{"digit": int(i), "model_probability": float(probabilities[i])} for i in ranked]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()
    _, metrics, x_test, y_test = train()
    if args.evaluate:
        print(json.dumps(metrics, indent=2))
    else:
        if not 0 <= args.sample < len(y_test):
            parser.error("sample must be a valid held-out index")
        print(json.dumps({"actual": int(y_test[args.sample]), "pixels": x_test[args.sample].reshape(8, 8).tolist(),
                          **predict(x_test[args.sample])}, indent=2))


if __name__ == "__main__":
    main()
