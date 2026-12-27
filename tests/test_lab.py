import math

import pytest
import torch
from fastapi.testclient import TestClient

from inklab.api import app
from inklab.engine import prepare
from inklab.evaluate import metrics, sweep
from inklab.scoring import vote


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def image(client, sample_id=0):
    res = client.get(f"/api/samples/{sample_id}")
    res.raise_for_status()
    return res.json()["pixels"]


@pytest.mark.parametrize("pixels", [[0] * 784, [True] * 784, [256] * 784, [30] * 785, [-1] * 784])
def test_bad_input(client, pixels):
    assert client.post("/api/analyze", json={"pixels": pixels}).status_code == 422


def test_sketch_translation_invariance():
    sketch = torch.zeros(112, 112)
    sketch[10:70, 10:16] = 255
    sketch[50:58, 10:45] = 255
    shifted = sketch.roll((30, 20), (0, 1))
    a, b = [prepare(s.flatten().tolist()) for s in (sketch, shifted)]
    assert torch.equal(a, b)
    assert a.shape == (1, 1, 28, 28)
    assert (a[0, 0].amax(1) > 0).sum() == 20


def test_scoring_and_policy():
    scores = {
        "a": torch.tensor([[0.91, 0.09], [0.85, 0.15], [0.95, 0.05]]),
        "b": torch.tensor([[0.89, 0.11], [0.85, 0.15], [0.41, 0.59]]),
    }
    mean, counts, review = vote(scores)
    assert counts.tolist() == [2, 2, 1]
    assert review.tolist() == [False, True, True]
    labels = torch.tensor([1, 0, 0])
    assert sweep(scores, labels)[90] == {"accepted": 1, "errors": 1}
    m = metrics(mean, labels)
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["nll"] == pytest.approx(-math.log(0.1 * 0.85 * 0.68) / 3, abs=1e-6)


def test_correct_image_explanations(client):
    run = client.post("/api/analyze", json={"pixels": image(client)}).json()
    assert run["ensemble"]["digit"] == 7
    assert not run["review"]
    assert "review_case" not in {node["node"] for node in run["trace"]}
    assert set(run["maps"]) == {"cnn", "mlp", "vit"}
    for k, heat in run["maps"].items():
        assert len(heat) == 196 and min(heat) >= 0 and max(heat) == 1
        assert sum(run["models"][k]["probabilities"]) == pytest.approx(1)
    sims = [n["similarity"] for n in run["neighbors"]]
    assert sims == sorted(sims, reverse=True) and len(sims) == 6
    assert run["stress"][3]["angle"] == 0
    assert run["stress"][3]["probabilities"] == pytest.approx(
        run["ensemble"]["probabilities"], abs=1e-6
    )


def test_review_and_failure_gallery(client):
    report = client.get("/api/report").json()
    policy = report["route"]
    assert policy["accepted"] + policy["reviewed"] == report["test"]
    assert report["sweep"]["0"]["90"]["errors"] == len(report["samples"]["missed"])
    for sample_id in report["samples"]["missed"]:
        row = client.get(f"/api/samples/{sample_id}").json()
        run = client.post("/api/analyze", json=row).json()
        assert not run["review"] and run["ensemble"]["digit"] != row["label"]
    pixels = image(client, report["samples"]["review"][0])
    run = client.post("/api/analyze", json={"pixels": pixels}).json()
    assert run["review"] and "review_case" in {n["node"] for n in run["trace"]}
    assert run["alternatives"][0]["digit"] == run["ensemble"]["digit"]
    assert client.get("/api/samples/-1").status_code == 404


@pytest.mark.parametrize(
    ("question", "source"),
    [
        ("Which strokes matter?", "Occlusion"),
        ("Why this prediction?", "Prediction"),
        ("Do all models agree?", "Consensus"),
        ("How stable is it?", "Rotation test"),
        ("Nearest training examples?", "Similar digits"),
        ("What is the test accuracy?", "Benchmarks"),
        ("Tell me about the weather", None),
    ],
)
def test_local_retrieval(client, question, source, monkeypatch):
    monkeypatch.setattr(app.state.assistant, "generator", None)
    result = client.post("/api/ask", json={"pixels": image(client), "question": question}).json()
    assert result["mode"] == "Local retrieval"
    if source:
        assert result["sources"][0] == source
    else:
        assert result["sources"] == []


def test_generation_falls_back_when_server_unavailable(client, monkeypatch):
    from langchain_core.runnables import RunnableLambda

    def offline(payload):
        assert "ensemble picked 7" in payload["context"]
        raise ConnectionError

    monkeypatch.setattr(app.state.assistant, "generator", RunnableLambda(offline))
    result = client.post(
        "/api/ask", json={"pixels": image(client), "question": "Why this prediction?"}
    ).json()
    assert result["mode"].endswith("Ollama unavailable")
    assert "ensemble picked 7" in result["text"]
