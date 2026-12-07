"""Minimal classic gating test: cos(pi*sigmoid(x)) vs tanh vs sigmoid.

No claim of advantage. Same hidden width, binary classification, optimizer,
learning rate, epochs, initialization per seed. Measures accuracy, saturation,
initialization gradient variance, runtime and final grad norm. Register the
hypothesis and Holm correction before multi-seed results.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import nn


class CosSigmoidGate(nn.Module):
    """Bounded, nonmonotone `cos(pi * sigmoid(x))`; no qang runtime."""

    def forward(self, x):
        return torch.cos(math.pi * torch.sigmoid(x))


class SigmoidGate(nn.Module):
    def forward(self, x):
        return torch.sigmoid(x)


def gate(name: str) -> nn.Module:
    if name == "tanh":
        return nn.Tanh()
    if name == "sigmoid":
        return SigmoidGate()
    if name == "cos_sigmoid_qg":
        return CosSigmoidGate()
    raise ValueError(name)


def make_data(seed: int, n: int = 300):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    # Bounded nonlinear binary task; no claim that qg fits it better.
    y = ((x[:, 0] * x[:, 1] > 0.15) ^ (x[:, 0] ** 2 + x[:, 1] ** 2 > 1.4)).astype(float)
    split = int(0.7 * n)
    return (
        torch.tensor(x[:split], dtype=torch.float32),
        torch.tensor(y[:split], dtype=torch.float32).unsqueeze(1),
        torch.tensor(x[split:], dtype=torch.float32),
        torch.tensor(y[split:], dtype=torch.float32).unsqueeze(1),
    )


def initial_gradient_variance(activation: nn.Module, seed: int, width: int = 32) -> float:
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, width), activation, nn.Linear(width, 1))
    x = torch.randn(128, 2)
    target = torch.randint(0, 2, (128, 1)).float()
    nn.BCEWithLogitsLoss()(model(x), target).backward()
    grad = model[0].weight.grad
    return float(grad.var(unbiased=False).item()) if grad is not None else 0.0


def run_one(name: str, seed: int, epochs: int = 150, width: int = 32):
    Xtr, ytr, Xte, yte = make_data(seed)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, width), gate(name), nn.Linear(width, 1))

    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    start = time.perf_counter()
    grad_variance_init = initial_gradient_variance(gate(name), seed, width)

    for _ in range(epochs):
        opt.zero_grad()
        logits = model(Xtr)
        loss = loss_fn(logits, ytr)
        loss.backward()
        opt.step()

    elapsed = time.perf_counter() - start
    with torch.no_grad():
        hidden_input = model[0](Xte)
        hidden = model[1](hidden_input)
        logits = model[2](hidden)
        pred = (logits.squeeze(1) > 0.0).float()
        accuracy = float((pred == yte.squeeze(1)).float().mean().item())
        saturation = float((hidden.abs() > 0.99).float().mean().item())
    # Separate final gradient measurement on training data.
    opt.zero_grad()
    loss_fn(model(Xtr), ytr).backward()
    final_grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item())

    return {
        "accuracy": accuracy,
        "saturation": saturation,
        "grad_var_init": grad_variance_init,
        "grad_norm_final": final_grad_norm,
        "seconds": elapsed,
        "train_loss": float(loss.item()),
    }


def compare_gates(seeds=(0, 1, 2), epochs=150):
    """Paired seeds; return mean/std per arm. No hypothesis test built in."""
    out = {}
    for name in ("tanh", "sigmoid", "cos_sigmoid_qg"):
        rows = [run_one(name, seed, epochs=epochs) for seed in seeds]
        out[name] = {
            key: {
                "mean": float(np.mean([row[key] for row in rows])),
                "std": float(np.std([row[key] for row in rows])),
            }
            for key in rows[0]
        }
    return out


if __name__ == "__main__":
    for arm, metrics in compare_gates().items():
        print(arm, {key: format(value["mean"], ".6g") for key, value in metrics.items()})
