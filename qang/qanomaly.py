"""qang.qanomaly -- detección de anomalías con un núcleo de fidelidad frente a líneas base.

Puntuación de un punto: ``1 - media k(x, referencia)``. Núcleo de ángulos producto:
``k(x,y) = prod_i (1 + qg_Z)/2`` con ``qg_Z = cos(x_i - y_i)``; es clásicamente
calculable, así que no hay ventaja cuántica posible. Datos sintéticos.
"""
from __future__ import annotations

import numpy as np

__all__ = ["make_data", "fidelity_kernel", "sampled_kernel", "scores", "auc"]


def make_data(seed: int, n_ref: int = 100, n_normal: int = 100, n_anomaly: int = 20, dim: int = 4):
    """(referencia, prueba, etiquetas): dos grupos gaussianos y anomalías uniformes."""
    rng = np.random.default_rng(seed)

    def normal(size):
        centres = rng.integers(0, 2, size=size)[:, None] * 1.6 - 0.8
        return centres + 0.35 * rng.standard_normal((size, dim))

    reference = normal(n_ref)
    test = np.vstack([normal(n_normal), rng.uniform(-1.8, 1.8, (n_anomaly, dim))])
    labels = np.r_[np.zeros(n_normal), np.ones(n_anomaly)].astype(int)
    return reference, test, labels


def fidelity_kernel(a, b) -> np.ndarray:
    qg_z = np.cos(np.asarray(a)[:, None, :] - np.asarray(b)[None, :, :])
    return np.prod((1.0 + qg_z) / 2.0, axis=2)


def sampled_kernel(kernel, shots: int, rng) -> np.ndarray:
    """Estimación con ``shots`` disparos por entrada."""
    return rng.binomial(shots, np.clip(kernel, 0.0, 1.0)) / shots


def scores(kernel) -> np.ndarray:
    return 1.0 - np.asarray(kernel).mean(axis=1)


def auc(score, labels) -> float:
    """Probabilidad de puntuar más alto una anomalía que un normal (empates: 1/2)."""
    s, y = np.asarray(score), np.asarray(labels)
    diff = s[y == 1][:, None] - s[y == 0][None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())
