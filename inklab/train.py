"""Rebuild weights with python -m inklab.train. No test examples used here."""

import gzip
import hashlib
from urllib.request import urlopen

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from .models import ARTIFACTS, ROOT, build_models

SEED = 2026
EPOCHS = {"cnn": 7, "mlp": 12, "vit": 14}
BATCH = 256


def dataset(split):
    folder = ROOT / "data"
    folder.mkdir(exist_ok=True)
    checksums = {
        name: sha
        for sha, name in (
            row.split() for row in (ROOT / "inklab/mnist.sha256").read_text().splitlines()
        )
    }

    def read(name, header):
        path = folder / f"{split}-{name}-ubyte.gz"
        if path.exists():
            blob = path.read_bytes()
        else:
            url = "https://raw.githubusercontent.com/fgnt/mnist/master/" + path.name
            with urlopen(url, timeout=60) as response:
                blob = response.read()
        if hashlib.sha256(blob).hexdigest() != checksums[path.name]:
            raise ValueError(f"MNIST checksum mismatch for {path}")
        if not path.exists():
            path.write_bytes(blob)
        return torch.from_numpy(
            np.frombuffer(gzip.decompress(blob), np.uint8, offset=header).copy()
        )

    return read("images-idx3", 16).view(-1, 1, 28, 28).float() / 255, read("labels-idx1", 8).long()


def split_train():
    x, y = dataset("train")
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(SEED))
    return x[order[:55000]], y[order[:55000]], x[order[55000:]], y[order[55000:]]


def augment(x):
    # Small translations, zoom and rotation to approximate variation in drawings.
    angle, scale, dx, dy = torch.rand(4, len(x)) * 2 - 1
    angle *= 0.22
    scale = 1 + 0.12 * scale
    a, b = scale * angle.cos(), scale * angle.sin()
    t = torch.stack([a, -b, dx * 0.12, b, a, dy * 0.12], dim=1).view(-1, 2, 3)
    return F.grid_sample(x, F.affine_grid(t, x.shape, align_corners=False), align_corners=False)


def train():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    ARTIFACTS.mkdir(exist_ok=True)
    x, y, vx, vy = split_train()
    models = build_models()
    for key, model in models.items():
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=0.002,
            epochs=EPOCHS[key],
            steps_per_epoch=(len(y) + BATCH - 1) // BATCH,
            pct_start=0.15,
        )
        for epoch in range(EPOCHS[key]):
            model.train()
            for ids in torch.randperm(len(y)).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(augment(x[ids])), y[ids])
                loss.backward()
                optimizer.step()
                schedule.step()
            model.eval()
            with torch.inference_mode():
                logits = torch.cat([model(part) for part in vx.split(BATCH)])
                print(
                    key,
                    epoch + 1,
                    "validation accuracy",
                    (logits.argmax(1) == vy).float().mean().item(),
                    flush=True,
                )
    save_file(models.state_dict(), ARTIFACTS / "models.safetensors")


if __name__ == "__main__":
    train()
