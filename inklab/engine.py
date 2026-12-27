"""Read-only inference engine. Per-drawing state lives inside one graph invocation."""

import hashlib
import json
from functools import wraps
from operator import add
from time import perf_counter
from typing import Annotated, TypedDict

import numpy as np
import torch
from langgraph.graph import END, START, StateGraph
from safetensors.torch import load_file
from torch.nn import functional as F

from .models import ARTIFACTS, build_models
from .scoring import ANGLES, rotate, vote


class Run(TypedDict, total=False):
    pixels: list[int]
    image: torch.Tensor
    probs: dict
    models: dict
    ensemble: dict
    review: bool
    alternatives: list
    neighbors: list
    maps: dict
    stress: list
    trace: Annotated[list, add]


def prepare(pixels):
    """Preserve native MNIST samples. Fit square sketches to the MNIST 20px box."""
    x = torch.tensor(pixels, dtype=torch.float32).reshape(1, 1, -1) / 255
    if len(pixels) == 784:
        return x.view(1, 1, 28, 28)
    x = x.view(112, 112)
    ink = (x > 0.1).nonzero()
    low, high = ink.amin(0), ink.amax(0) + 1
    h, w = (high - low).tolist()
    crop = x[low[0] : high[0], low[1] : high[1]]
    shape = (max(1, round(h * 20 / max(h, w))), max(1, round(w * 20 / max(h, w))))
    resized = F.interpolate(crop[None, None], size=shape, mode="bilinear", antialias=True)[0, 0]
    positions = torch.arange(28)
    out = torch.zeros(28, 28)
    offsets = []
    for axis, size in enumerate(shape):
        center = (positions[:size] * resized.sum(1 - axis)).sum() / resized.sum()
        offsets.append(min(max(round(13.5 - center.item()), 0), 28 - size))
    r, c = offsets
    out[r : r + shape[0], c : c + shape[1]] = resized
    return out[None, None]


def describe(p):
    return {"digit": p.argmax().item(), "confidence": p.max().item(), "probabilities": p.tolist()}


def measured(fn):
    @wraps(fn)
    @torch.inference_mode()
    def invoke(state):
        start = perf_counter()
        result = fn(state)
        result["trace"] = [{"node": fn.__name__, "ms": round((perf_counter() - start) * 1000, 2)}]
        return result

    return invoke


class Engine:
    def __init__(self):
        self.report = json.loads((ARTIFACTS / "report.json").read_text())
        weights = ARTIFACTS / "models.safetensors"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != self.report["sha256"]:
            raise ValueError("Weights and report differ. Run python -m inklab.evaluate")
        self.models = build_models().eval()
        self.models.load_state_dict(load_file(weights))
        with np.load(ARTIFACTS / "examples.npz") as data:
            self.samples = {
                int(i): {"id": int(i), "label": int(y), "pixels": x.flatten().tolist()}
                for i, x, y in zip(data["ids"], data["images"], data["labels"])
            }
            self.refs = data["refs"].reshape(-1, 784)
            self.labels = torch.from_numpy(data["ref_labels"])
            self.features = torch.from_numpy(data["embeddings"])
        # One 5x5 occlusion per 2px step in each direction.
        axis = torch.arange(28)
        covers = (axis[None, :] - axis[::2, None]).abs() <= 2
        self.keep = ~(covers[:, None, :, None] & covers[None, :, None, :]).reshape(196, 1, 28, 28)
        graph = StateGraph(Run)
        for node in [
            self.normalize,
            self.classify,
            self.consensus,
            self.review_case,
            self.retrieve,
            self.occlude,
            self.rotate_test,
        ]:
            graph.add_node(node.__name__, measured(node))
        graph.add_edge(START, "normalize")
        graph.add_edge("normalize", "classify")
        graph.add_edge("classify", "consensus")
        graph.add_conditional_edges(
            "consensus", lambda state: state["review"], {True: "review_case", False: "retrieve"}
        )
        graph.add_edge("review_case", "retrieve")
        graph.add_edge("retrieve", "occlude")
        graph.add_edge("occlude", "rotate_test")
        graph.add_edge("rotate_test", END)
        self.graph = graph.compile()

    def predict(self, images):
        return {
            key: (net(images) / self.report["models"][key]["temperature"]).softmax(1)
            for key, net in self.models.items()
        }

    def normalize(self, state):
        return {"image": prepare(state["pixels"])}

    def classify(self, state):
        probs = self.predict(state["image"])
        return {"probs": probs, "models": {k: describe(p[0]) for k, p in probs.items()}}

    def consensus(self, state):
        p, agree, review = vote(state["probs"])
        return {"ensemble": dict(**describe(p[0]), agree=agree.item()), "review": review.item()}

    def review_case(self, state):
        # Quantify competing hypotheses and which networks support them.
        p = state["ensemble"]["probabilities"]
        digits = sorted(range(10), key=p.__getitem__, reverse=True)[:2]
        return {
            "alternatives": [
                {
                    "digit": i,
                    "probability": p[i],
                    "supporters": [k for k, m in state["models"].items() if m["digit"] == i],
                }
                for i in digits
            ]
        }

    def retrieve(self, state):
        embedding = F.normalize(self.models["cnn"].features(state["image"]))
        similarity = (self.features @ embedding.T).flatten()
        indices = similarity.topk(6).indices.tolist()
        return {
            "neighbors": [
                {
                    "label": self.labels[i].item(),
                    "similarity": similarity[i].item(),
                    "pixels": self.refs[i].tolist(),
                }
                for i in indices
            ]
        }

    def occlude(self, state):
        # Reductions in the winning *logit* retain signal even at near-100% probability.
        images = torch.cat([state["image"], state["image"] * self.keep])
        maps = {}
        for key, net in self.models.items():
            values = net(images)[:, state["models"][key]["digit"]]
            impact = (values[0] - values[1:]).relu()
            maps[key] = (impact / impact.max().clamp_min(1e-6)).tolist()
        return {"maps": maps}

    def rotate_test(self, state):
        batch = torch.cat([rotate(state["image"], a) for a in ANGLES])
        p, _, _ = vote(self.predict(batch))
        return {"stress": [dict(angle=a, **describe(v)) for a, v in zip(ANGLES, p)]}

    def analyze(self, pixels):
        result = self.graph.invoke({"pixels": pixels})
        result["input"] = (result.pop("image") * 255).round().byte().flatten().tolist()
        del result["probs"], result["pixels"]
        return result
