"""Optional PyTorch hybrid layer on top of ``qang.integrations.torch.WeightQNNTorch``.

Requires ``qang[torch]`` (``torch>=2.0`` + PennyLane). ``qang`` rescales ``qg_Z`` and filters
weight-1; it does not train a classical meta-learner, replace PyTorch, or prove quantum advantage.
"""
from __future__ import annotations

from . import require

torch = require("torch", "torch")
from .torch import WeightQNNTorch  # noqa: E402

__all__ = ["QangFewShotTorch", "QangPrototypeTorch"]


class QangFewShotTorch(torch.nn.Module):
    """Hybrid ``qang`` readout + classical PyTorch head.

    No native few-shot/meta-learning. Use classical training loops, support/query splits,
    baselines, and ``qang.qfalsify`` externally. ``m-qg`` is not physical calibration.
    """

    def __init__(self, n_features: int, output_dim: int = 1, layers: int = 3, qang: bool = True, t1: float = 0.0):
        super().__init__()
        self.n_features = int(n_features)
        self.encoder = WeightQNNTorch(self.n_features, layers=layers, qang=qang, t1=t1)
        self.head = torch.nn.Linear(self.n_features + 1, int(output_dim), dtype=torch.float64)

    def readout(self, x):
        """Differentiable ``qg_Z`` readout from ``WeightQNNTorch.readout``; no ``m-qg`` physical units."""
        return self.encoder.readout(x)

    def forward(self, x):
        return self.head(self.readout(x))

    def milliqang(self, x):
        """``m-qg=1000*qg_Z``; not Tesla/mHa/``$``; no native calibration."""
        return 1000.0 * self.readout(x)


class QangPrototypeTorch(torch.nn.Module):
    """Nearest-prototype head over ``qang`` ``qg`` readout; not a native metric-learning API."""

    def __init__(self, n_features: int, layers: int = 3, qang: bool = True, t1: float = 0.0):
        super().__init__()
        self.encoder = WeightQNNTorch(int(n_features), layers=layers, qang=qang, t1=t1)
        self.n_features = int(n_features)

    def prototypes(self, support_x, support_y):
        """Compute class prototypes externally; no leakage; no native meta-learning."""
        support_x = torch.as_tensor(support_x, dtype=torch.float64)
        support_y = torch.as_tensor(support_y)
        z = self.encoder.readout(support_x)
        classes = sorted(set(int(v) for v in support_y.tolist()))
        protos = []
        for c in classes:
            mask = (support_y == c)
            protos.append(z[mask].mean(dim=0))
        self.classes = torch.tensor(classes)
        self.prototype_table = torch.stack(protos).detach()
        return self.prototype_table

    def forward(self, x, support_x=None, support_y=None):
        if support_x is not None and support_y is not None:
            self.prototypes(support_x, support_y)
        if not hasattr(self, "prototype_table"):
            raise ValueError("call prototypes(support_x, support_y) first")
        z = self.encoder.readout(x)
        dist = torch.cdist(z, self.prototype_table.to(z.dtype))
        return -dist
