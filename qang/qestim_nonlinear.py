from __future__ import annotations

import math

import numpy as np


def delta_method_var(gradient, covariance) -> float:
    g = np.asarray(gradient, dtype=float)
    c = np.atleast_2d(np.asarray(covariance, dtype=float))
    return float(g @ c @ g)


def delta_bias(hessian, covariance) -> float:
    h = np.atleast_2d(np.asarray(hessian, dtype=float))
    c = np.atleast_2d(np.asarray(covariance, dtype=float))
    return float(0.5 * np.trace(h @ c))


def fisher_efficiency(fisher, covariance) -> float:
    f = np.atleast_2d(np.asarray(fisher, dtype=float))
    c = np.atleast_2d(np.asarray(covariance, dtype=float))
    return float(np.trace(f @ c) / f.shape[0])


def binary_entropy(p: float) -> float:
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must lie in [0, 1]")
    if p in (0.0, 1.0):
        return 0.0
    return float(-p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p))


def acceptance_fisher(p: float, dp_dtheta: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie in (0, 1)")
    return float(dp_dtheta ** 2 / (p * (1.0 - p)))
