from __future__ import annotations

import numpy as np

from .qfalsify import holm, register_with_code, verify_registration_with_code


def batch_z(successes, trials, p0: float = 0.5) -> np.ndarray:
    hits = np.asarray(successes, dtype=float)
    counts = np.asarray(trials, dtype=float)
    if hits.shape != counts.shape:
        raise ValueError("successes and trials must have the same shape")
    if np.any(counts <= 0.0):
        raise ValueError("trials must be positive")
    if not 0.0 < p0 < 1.0:
        raise ValueError("p0 must lie in (0, 1)")
    return (hits / counts - p0) / np.sqrt(p0 * (1.0 - p0) / counts)


def q_statistic(observed, expected, variance) -> float:
    values = np.asarray(observed, dtype=float)
    reference = np.asarray(expected, dtype=float)
    var = np.asarray(variance, dtype=float)
    if not values.shape == reference.shape == var.shape:
        raise ValueError("observed, expected and variance must have the same shape")
    if np.any(var <= 0.0):
        raise ValueError("variance must be positive")
    return float(np.sum((values - reference) ** 2 / var))


def lag1_autocorr(values) -> float:
    sample = np.asarray(values, dtype=float)
    if sample.ndim != 1 or sample.size < 3:
        raise ValueError("values must be a one-dimensional sequence of at least three points")
    first = sample[:-1]
    second = sample[1:]
    first_centered = first - first.mean()
    second_centered = second - second.mean()
    denominator = np.sqrt(np.sum(first_centered ** 2) * np.sum(second_centered ** 2))
    if denominator <= 0.0:
        return 0.0
    return float(np.sum(first_centered * second_centered) / denominator)


def prereg_with_code(payload: dict, code_path: str) -> tuple:
    return register_with_code(payload, code_path)


def holm_mask(pvalues, alpha: float = 0.05) -> np.ndarray:
    return np.asarray(holm(pvalues, alpha), dtype=bool)
