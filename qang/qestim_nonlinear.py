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


def entropy_derivatives(qg_z: float):
    if not -1.0 < qg_z < 1.0:
        raise ValueError("qg_z must lie in (-1, 1)")
    first = 0.5 * math.log2((1.0 - qg_z) / (1.0 + qg_z))
    second = -1.0 / (math.log(2.0) * (1.0 - qg_z ** 2))
    third = -2.0 * qg_z / (math.log(2.0) * (1.0 - qg_z ** 2) ** 2)
    return first, second, third


def kept_inverse_moments(n_shots: int, acceptance: float):
    if n_shots <= 0:
        raise ValueError("n_shots must be positive")
    if not 0.0 <= acceptance <= 1.0:
        raise ValueError("acceptance must lie in [0, 1]")
    if acceptance == 1.0:
        return 1.0 / n_shots, 1.0 / (n_shots * n_shots)
    complementary = 1.0 - acceptance
    zero_mass = complementary ** n_shots
    if zero_mass >= 1.0 - 1e-15:
        raise ValueError("acceptance too small for a stable inverse-moment estimate")
    mass = zero_mass
    first = 0.0
    second = 0.0
    for kept in range(1, n_shots + 1):
        mass *= (n_shots - kept + 1) * acceptance / (kept * complementary)
        first += mass / kept
        second += mass / (kept * kept)
    denominator = 1.0 - zero_mass
    return first / denominator, second / denominator


def entropy_bias_bits(qg_z: float, n_shots: int, acceptance: float = 1.0) -> float:
    _, second, third = entropy_derivatives(qg_z)
    inverse_mean, inverse_square = kept_inverse_moments(n_shots, acceptance)
    variance = (1.0 - qg_z ** 2) * inverse_mean
    third_central = -2.0 * qg_z * (1.0 - qg_z ** 2) * inverse_square
    return float(0.5 * second * variance + third_central * third / 6.0)


def entropy_corrected(qg_z: float, n_shots: int, acceptance: float = 1.0) -> float:
    return binary_entropy(0.5 * (1.0 + qg_z)) - entropy_bias_bits(qg_z, n_shots, acceptance)
