"""Calibrate on validation, evaluate on test, export compact inference resources."""

import hashlib
import json

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.optimize import minimize_scalar
from torch.nn import functional as F

from .models import ARTIFACTS, build_models
from .scoring import ANGLES, THRESHOLD, rotate, vote
from .train import BATCH, EPOCHS, SEED, dataset, split_train


def metrics(p, y):
    confidence, pred = p.max(1)
    correct = (pred == y).float()
    bins = (confidence * 10).long().clamp(max=9)
    reliability = []
    for i in range(10):
        mask = bins == i
        if mask.any():
            reliability.append(
                {
                    "bin": i,
                    "n": mask.sum().item(),
                    "accuracy": correct[mask].mean().item(),
                    "confidence": confidence[mask].mean().item(),
                }
            )
    ece = sum(b["n"] * abs(b["accuracy"] - b["confidence"]) for b in reliability) / len(y)
    confusion = torch.bincount(10 * y + pred, minlength=100).reshape(10, 10)
    return {
        "accuracy": correct.mean().item(),
        "ece": ece,
        "reliability": reliability,
        "nll": F.nll_loss(p.clamp_min(1e-12).log(), y).item(),
        "confusion": confusion.tolist(),
    }


def sweep(probs, y):
    """Replay confidence policies under a fixed unanimity requirement."""
    p, agreement, _ = vote(probs)
    confidence, predicted = p.max(1)
    results = {}
    for threshold in range(50, 101):
        accept = (agreement == len(probs)) & (confidence >= threshold / 100)
        results[threshold] = {
            "accepted": int(accept.sum()),
            "errors": int((accept & (predicted != y)).sum()),
        }
    return results


def examples(p, review, y):
    # Preserve ordinary input order and include failures at different confidence levels.
    errors = p.argmax(1) != y
    groups = {}
    for digit in range(10):
        groups[str(digit)] = (y == digit).nonzero().flatten()[:20].tolist()
    groups["mistakes"] = errors.nonzero().flatten().tolist()
    groups["missed"] = (errors & ~review).nonzero().flatten().tolist()
    groups["review"] = review.nonzero().flatten()[:40].tolist()
    return groups


@torch.inference_mode()
def evaluate():
    torch.set_num_threads(4)
    models = build_models().eval()
    path = ARTIFACTS / "models.safetensors"
    models.load_state_dict(load_file(path))
    train_x, train_y, vx, vy = split_train()
    x, y = dataset("t10k")
    report = {
        "seed": SEED,
        "epochs": EPOCHS,
        "train": len(train_y),
        "validation": len(vy),
        "test": len(y),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "threshold": THRESHOLD,
        "models": {},
        "angles": ANGLES,
        "rotation": {},
        "sweep": {},
    }

    def predict(m, images):
        return torch.cat([m(b) for b in images.split(BATCH)])

    scores = {}
    for name, m in models.items():
        val = predict(m, vx)
        t = float(
            minimize_scalar(
                lambda z, logits=val: F.cross_entropy(logits / z, vy).item(),
                bounds=(0.25, 4.0),
                method="bounded",
            ).x
        )
        logits = predict(m, x)
        scores[name] = (logits / t).softmax(1)
        raw = metrics(logits.softmax(1), y)
        report["models"][name] = dict(
            **metrics(scores[name], y),
            temperature=t,
            parameters=sum(a.numel() for a in m.parameters()),
            raw_ece=raw["ece"],
            raw_nll=raw["nll"],
        )
    p, _, review = vote(scores)
    report["models"]["ensemble"] = metrics(p, y)
    correct = p.argmax(1) == y
    report["route"] = {
        "accepted": (~review).sum().item(),
        "reviewed": review.sum().item(),
        "accepted_correct": correct[~review].sum().item(),
        "caught_errors": (~correct & review).sum().item(),
        "total_errors": (~correct).sum().item(),
    }
    groups = examples(p, review, y)
    ids = sorted({idx for group in groups.values() for idx in group})
    report["samples"] = groups
    # Reference gallery uses only the training partition.
    gallery = train_x[:2000]
    embeddings = F.normalize(predict(models["cnn"].features, gallery))
    np.savez_compressed(
        ARTIFACTS / "examples.npz",
        ids=ids,
        images=(x[ids] * 255).byte().numpy(),
        labels=y[ids].numpy(),
        refs=(gallery * 255).byte().numpy(),
        ref_labels=train_y[: len(gallery)].numpy(),
        embeddings=embeddings.numpy(),
    )
    for a in ANGLES:
        transformed = rotate(x, a)
        probs = {
            k: (predict(m, transformed) / report["models"][k]["temperature"]).softmax(1)
            for k, m in models.items()
        }
        if a in (0, 30):
            report["sweep"][a] = sweep(probs, y)
        probs["ensemble"] = vote(probs)[0]
        report["rotation"][a] = {
            k: (v.argmax(1) == y).float().mean().item() for k, v in probs.items()
        }
    (ARTIFACTS / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: round(v["accuracy"], 5) for k, v in report["models"].items()}, report["route"])


if __name__ == "__main__":
    evaluate()
