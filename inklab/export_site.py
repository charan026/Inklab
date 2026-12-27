"""Build a serverless edition with the trained networks and local ONNX Runtime Web."""

import hashlib
import json
import shutil

import numpy as np
import onnx
import torch
from safetensors.torch import load_file
from torch import nn

from .models import ARTIFACTS, ROOT, build_models

OUT = ROOT / "_site"


class BrowserEnsemble(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.models = build_models()
        self.models.load_state_dict(load_file(path))

    def forward(self, images):
        features = self.models["cnn"].features(images)
        return (
            self.models["cnn"].head(features),
            self.models["mlp"](images),
            self.models["vit"](images),
            features,
        )


def export():
    report = json.loads((ARTIFACTS / "report.json").read_text())
    weights = ARTIFACTS / "models.safetensors"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != report["sha256"]:
        raise ValueError("Rebuild the benchmark report before export")
    OUT.mkdir(exist_ok=True)
    shutil.copytree(ROOT / "web", OUT, dirs_exist_ok=True)
    index = OUT / "index.html"
    index.write_text(index.read_text().replace('<html lang="en">', '<html lang="en" data-browser>'))
    (OUT / ".nojekyll").touch()
    shutil.copy(ARTIFACTS / "report.json", OUT)
    for script in (ROOT / "site").glob("*.js"):
        shutil.copy(script, OUT)
    runtime = ROOT / "site/node_modules/onnxruntime-web"
    for name in ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
        shutil.copy(runtime / "dist" / name, OUT)
    for notice in (ROOT / "site").glob("ONNX-*"):
        shutil.copy(notice, OUT)
    with np.load(ARTIFACTS / "examples.npz") as data:
        samples = {
            int(i): {"id": int(i), "label": int(y), "pixels": x.flatten().tolist()}
            for i, y, x in zip(data["ids"], data["labels"], data["images"], strict=True)
        }
        (OUT / "samples.json").write_text(json.dumps(samples, separators=(",", ":")))
        # Flat arrays let the browser read the gallery directly with typed views.
        with (OUT / "gallery.bin").open("wb") as file:
            data["embeddings"].astype("<f4").tofile(file)
            data["ref_labels"].astype("uint8").tofile(file)
            data["refs"].tofile(file)
    # Disable the fused transformer fast path, which lacks an ONNX equivalent.
    torch.backends.mha.set_fastpath_enabled(False)
    outputs = ["cnn", "mlp", "vit", "features"]
    torch.onnx.export(
        BrowserEnsemble(weights).eval(),
        torch.zeros(2, 1, 28, 28),
        OUT / "ensemble.onnx",
        input_names=["images"],
        output_names=outputs,
        opset_version=17,
        dynamo=False,
        dynamic_axes={key: {0: "batch"} for key in ["images", *outputs]},
    )
    onnx.checker.check_model(str(OUT / "ensemble.onnx"))


if __name__ == "__main__":
    export()
