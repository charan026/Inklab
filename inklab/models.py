"""All models consume [batch, 1, 28, 28] grayscale ink in [0, 1]."""

from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


class PatchEncoder(nn.Module):
    """16 non-overlapping patches with learned absolute position embeddings."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(49, 64)
        self.position = nn.Parameter(torch.randn(1, 16, 64) * 0.2)
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    64, 4, 128, dropout=0.05, activation="gelu", batch_first=True, norm_first=True
                )
                for _ in range(2)
            ]
        )
        self.norm = nn.LayerNorm(64)

    def forward(self, x):
        patches = x.reshape(-1, 4, 7, 4, 7).transpose(2, 3).reshape(-1, 16, 49)
        return self.norm(self.blocks(self.embed(patches) + self.position).mean(1))


class Classifier(nn.Module):
    def __init__(self, encoder, width):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(width, 10)

    def features(self, x):
        return self.encoder((x - 0.1307) / 0.3081)

    def forward(self, x):
        return self.head(self.features(x))


def build_models():
    return nn.ModuleDict(
        {
            "cnn": Classifier(
                nn.Sequential(
                    nn.Conv2d(1, 16, 5, padding=2),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(16, 32, 3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Flatten(),
                    nn.Linear(32 * 7 * 7, 96),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                ),
                96,
            ),
            "mlp": Classifier(
                nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(784, 256),
                    nn.GELU(),
                    nn.Dropout(0.2),
                    nn.Linear(256, 96),
                    nn.GELU(),
                    nn.Dropout(0.1),
                ),
                96,
            ),
            "vit": Classifier(PatchEncoder(), 64),
        }
    )
