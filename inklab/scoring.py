import math

import torch
from torch.nn import functional as F

THRESHOLD = 0.90
ANGLES = [-45, -30, -15, 0, 15, 30, 45]


def rotate(x, degrees):
    if not degrees:
        return x
    t = math.radians(degrees)
    a, b = math.cos(t), math.sin(t)
    matrix = x.new_tensor([[a, -b, 0], [b, a, 0]]).expand(len(x), -1, -1)
    return F.grid_sample(
        x, F.affine_grid(matrix, x.shape, align_corners=False), align_corners=False
    )


def vote(probs):
    stack = torch.stack(list(probs.values()))
    mean = stack.mean(0)
    confidence, digit = mean.max(1)
    agreement = (stack.argmax(2) == digit).sum(0)
    review = (agreement < len(probs)) | (confidence < THRESHOLD)
    return mean, agreement, review
