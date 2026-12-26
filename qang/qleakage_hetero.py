from __future__ import annotations

import numpy as np


def hetero_filter_bias(weights, e01: float, e10: float) -> tuple:
    probability = np.asarray(weights, dtype=float)
    if probability.ndim != 1 or probability.size < 2:
        raise ValueError("weights must be a one-dimensional sequence of at least two values")
    if np.any(probability < 0.0):
        raise ValueError("weights must be non-negative")
    if not 0.0 <= e01 < 1.0 or not 0.0 <= e10 < 1.0:
        raise ValueError("error rates must lie in [0, 1)")
    probability = probability / probability.sum()
    n = probability.size
    stay = (1.0 - e10) * (1.0 - e01) ** (n - 1)
    hop = e10 * e01 * (1.0 - e01) ** (n - 2)
    filtered = np.zeros(n)
    for index in range(n):
        filtered[index] += probability[index] * stay
        for target in range(n):
            if target != index:
                filtered[target] += probability[index] * hop
    filtered /= filtered.sum()
    # Sesgo exacto: hop*(1 - n*p_i)/(stay + (n-1)*hop); la cota es su peor caso (p = delta).
    ratio = e01 * e10 / ((1.0 - e01) * (1.0 - e10))
    bound = (n - 1) * ratio / (1.0 + (n - 1) * ratio)
    return filtered, float(np.max(np.abs(filtered - probability))), float(bound)


def acceptance_fraction(weights, mask) -> float:
    probability = np.asarray(weights, dtype=float)
    keep = np.asarray(mask, dtype=bool)
    if probability.shape != keep.shape:
        raise ValueError("weights and mask must have the same shape")
    total = float(np.sum(probability))
    if total <= 0.0:
        raise ValueError("weights must have a positive sum")
    return float(np.sum(probability[keep]) / total)


def zz_coherence_factor(weights, mask=None) -> float:
    probability = np.asarray(weights, dtype=float)
    if mask is not None:
        probability = probability[np.asarray(mask, dtype=bool)]
    total = float(np.sum(probability))
    if total <= 0.0:
        raise ValueError("weights must have a positive sum")
    probability = probability / total
    return float(np.sum(probability ** 2))


def t1_ratio_bias(t1_values, time: float) -> float:
    values = np.asarray(t1_values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("t1_values must be a non-empty one-dimensional sequence")
    if np.any(values <= 0.0):
        raise ValueError("T1 values must be positive")
    common = np.exp(-float(time) / float(np.mean(values)))
    hetero = float(np.mean(np.exp(-float(time) / values)))
    return hetero / common - 1.0
