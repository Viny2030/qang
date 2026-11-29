from __future__ import annotations

import math

from .qga import qga_from_radians
from .qgeom_sector import azimuth_fisher_z

RAPIDITY_ETA_UPPER = math.log(2.0)


def rapidity_from_z(qg_z: float) -> float:
    if not -1.0 < qg_z < 1.0:
        raise ValueError("qg_z must lie in (-1, 1)")
    return math.atanh(qg_z)


def z_from_rapidity(rapidity: float) -> float:
    return math.tanh(rapidity)


def composition_gap_qga(rapidity_a: float, rapidity_b: float) -> float:
    z_a = math.tanh(rapidity_a)
    z_b = math.tanh(rapidity_b)
    denominator = 1.0 + z_a * z_b
    if denominator <= 0.0:
        raise ValueError("degenerate boost composition")
    composed = math.atanh((z_a + z_b) / denominator)
    additive = rapidity_a + rapidity_b
    return abs(qga_from_radians(composed - additive))


def parameter_deficit(total_parameters: int = 6, accessible_parameters: int = 1) -> float:
    if total_parameters <= 0 or not 0 <= accessible_parameters <= total_parameters:
        raise ValueError("invalid parameter counts")
    return accessible_parameters / total_parameters


def eta_upper() -> float:
    return RAPIDITY_ETA_UPPER


def azimuth_blindness(theta_qga: float, n_shots: int) -> float:
    return float(azimuth_fisher_z(theta_qga, n_shots))


def covariant_axiom_score(rapidity_a: float, rapidity_b: float, tolerance_qga: float = 1e-9) -> bool:
    if tolerance_qga < 0.0:
        raise ValueError("tolerance_qga must be non-negative")
    return composition_gap_qga(rapidity_a, rapidity_b) <= tolerance_qga
