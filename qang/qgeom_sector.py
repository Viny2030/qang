from __future__ import annotations

import math

from .qga import FISHER_PER_QGA2, fubini_study_metric_qga, radians_from_qga


def sector_dimension(n: int, weight: int) -> int:
    if n < 0 or weight < 0 or weight > n:
        raise ValueError("require 0 <= weight <= n")
    return math.comb(n, weight)


def induced_metric_rbs(theta_qga: float, n: int, weight: int) -> tuple:
    polar, azimuthal = fubini_study_metric_qga(theta_qga)
    dimension = sector_dimension(n, weight)
    return polar * dimension, azimuthal * dimension


def z_fisher_polar(qg_z: float, n_shots: int) -> float:
    if not -1.0 <= qg_z <= 1.0:
        raise ValueError("qg_z must lie in [-1, 1]")
    if abs(qg_z) >= 1.0:
        return math.inf
    if n_shots <= 0:
        raise ValueError("n_shots must be positive")
    return n_shots / (1.0 - qg_z ** 2)


def azimuth_fisher_z(theta_qga: float, n_shots: int) -> float:
    return 0.0


def transverse_fisher_qga(theta_qga: float, n_shots: int) -> float:
    if n_shots < 0:
        raise ValueError("n_shots must be non-negative")
    return n_shots * FISHER_PER_QGA2 * math.sin(radians_from_qga(theta_qga)) ** 2
