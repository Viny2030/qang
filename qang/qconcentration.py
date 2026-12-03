from __future__ import annotations

import math

import numpy as np


def levy_tail(x: float, scale: float, location: float = 0.0) -> float:
    distance = float(x) - location
    if distance <= 0.0:
        return 1.0
    if scale <= 0.0:
        raise ValueError("scale must be positive")
    return math.erfc(math.sqrt(scale / (2.0 * distance)))


def haar_exceedance(values, threshold: float) -> float:
    sample = np.asarray(values, dtype=float)
    if sample.size == 0:
        raise ValueError("values must be non-empty")
    return float(np.mean(sample > threshold))


def moment_ratio(values, order: float) -> float:
    sample = np.asarray(values, dtype=float)
    if sample.size == 0:
        raise ValueError("values must be non-empty")
    second = float(np.mean(np.abs(sample) ** 2))
    if second <= 0.0:
        return 0.0
    return float(np.mean(np.abs(sample) ** order) / second ** (order / 2.0))


def tail_exponent(values, tail_fraction: float = 0.1) -> float:
    sample = np.sort(np.asarray(values, dtype=float))[::-1]
    if sample.size < 2:
        raise ValueError("values must contain at least two points")
    if not 0.0 < tail_fraction <= 1.0:
        raise ValueError("tail_fraction must lie in (0, 1]")
    count = max(2, int(sample.size * tail_fraction))
    top = sample[:count]
    survival = np.array([(rank + 0.5) / sample.size for rank in range(count)])
    slope = np.polyfit(np.log(np.maximum(top, 1e-300)), np.log(survival), 1)[0]
    return float(-slope)
