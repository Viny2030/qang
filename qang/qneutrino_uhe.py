from __future__ import annotations

import math

GPC_METERS = 3.085677581491367e25


def separation_m(distance_m: float, energy_ev: float, delta_m2_ev2: float) -> float:
    if distance_m <= 0.0 or energy_ev <= 0.0 or delta_m2_ev2 <= 0.0:
        raise ValueError("distance, energy and delta_m2 must be positive")
    return distance_m * delta_m2_ev2 / (2.0 * energy_ev ** 2)


def coherence_length_m(sigma_x_m: float, energy_ev: float, delta_m2_ev2: float) -> float:
    if sigma_x_m <= 0.0 or energy_ev <= 0.0 or delta_m2_ev2 <= 0.0:
        raise ValueError("sigma_x, energy and delta_m2 must be positive")
    return 2.0 * sigma_x_m * energy_ev ** 2 / delta_m2_ev2


def qg_tau_from_overlap(overlap: float) -> float:
    if not 0.0 <= overlap <= 1.0:
        raise ValueError("overlap must lie in [0, 1]")
    return math.sqrt(max(0.0, 1.0 - overlap ** 2))


def resolution_report(
    distance_m: float,
    energy_ev: float,
    delta_m2_ev2: float,
    sigma_x_m: float,
    target_m: float = 4.0e-8,
):
    if target_m <= 0.0:
        raise ValueError("target_m must be positive")
    separation = separation_m(distance_m, energy_ev, delta_m2_ev2)
    coherence = coherence_length_m(sigma_x_m, energy_ev, delta_m2_ev2)
    return {
        "separation_m": separation,
        "coherence_m": coherence,
        "target_m": target_m,
        "resolved": separation >= target_m,
        "qg_tau": qg_tau_from_overlap(min(1.0, separation / sigma_x_m)),
    }
