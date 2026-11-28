from __future__ import annotations

import math
from statistics import NormalDist


def ar1_effective_n(rho: float, n: int) -> float:
    if n <= 0:
        raise ValueError("n must be positive")
    if not -1.0 < rho < 1.0:
        raise ValueError("rho must lie in (-1, 1)")
    correlation_sum = sum((1.0 - k / n) * rho ** k for k in range(1, n))
    factor = 1.0 + 2.0 * correlation_sum
    if factor <= 0.0:
        raise ValueError("the AR(1) variance factor must be positive")
    return n / factor


def drift_bias_mqg(drift_per_batch: float, batches: int) -> float:
    if batches <= 0:
        raise ValueError("batches must be positive")
    return float(drift_per_batch) * (batches - 1) / 2.0


def coverage_halfwidth_mqg(sigma_mqg: float, n: int, alpha: float = 0.05) -> float:
    if sigma_mqg < 0.0:
        raise ValueError("sigma_mqg must be non-negative")
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    return float(z * sigma_mqg / math.sqrt(n))


def drift_interval_mqg(
    sigma_mqg: float,
    rho: float,
    n: int,
    drift_per_batch: float,
    batches: int,
    alpha: float = 0.05,
) -> float:
    n_eff = ar1_effective_n(rho, n)
    return coverage_halfwidth_mqg(sigma_mqg, int(round(n_eff)), alpha) + abs(
        drift_bias_mqg(drift_per_batch, batches)
    )
