"""qang/qdecibel.py - Exact algebra of the decibel analogy in qang units.

The decibel turns multiplicative power gains into an additive log scale. The
qang reading m = 1000(2 p0 - 1) is affine in probability: its gaps telescope
across stages but depend on the input population. This module verifies that
algebra only; it is not a quantum channel, a metrological gain or a hardware
model.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

from .core import MILLIQANG_PER_QANG

__all__ = [
    "transmission_to_db",
    "db_to_transmission",
    "cascade_db",
    "cascade_probability",
    "qg_z_from_probability",
    "theta_from_probability",
    "milliqang_from_probability",
    "milliqang_gap",
    "staged_milliqang_gaps",
    "decibel_vs_qang",
]


def _check_probability(p0: float, name: str = "p0") -> float:
    value = float(p0)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {value}.")
    return value


def _check_transmission(tau: float) -> float:
    value = _check_probability(tau, "tau")
    if value <= 0.0:
        raise ValueError(f"tau must lie in (0, 1], got {value}.")
    return value


def transmission_to_db(tau: float) -> float:
    """10 log10(tau) for a passive transmission tau in (0, 1]; <= 0 dB."""
    return 10.0 * math.log10(_check_transmission(tau))


def db_to_transmission(db: float) -> float:
    """Inverse of transmission_to_db for passive transmissions (db <= 0)."""
    tau = 10.0 ** (float(db) / 10.0)
    if tau > 1.0 + 1e-12:
        raise ValueError(f"db must be <= 0 for a passive transmission, got {db}.")
    return min(1.0, tau)


def cascade_db(transmissions: Iterable[float]) -> float:
    """Additive dB gain of a chain: sum_i 10 log10(tau_i); empty chain gives 0."""
    return math.fsum(transmission_to_db(tau) for tau in transmissions)


def cascade_probability(p0: float, transmissions: Iterable[float]) -> float:
    """Final population after applying passive transmissions multiplicatively."""
    p = _check_probability(p0)
    for tau in transmissions:
        p *= _check_transmission(tau)
    return p


def qg_z_from_probability(p0: float) -> float:
    """qg_Z = 2 p0 - 1 = cos(theta), exact for one measured population."""
    return 2.0 * _check_probability(p0) - 1.0


def theta_from_probability(p0: float) -> float:
    """Born angle theta = 2 arccos(sqrt(p0)) in [0, pi]."""
    return 2.0 * math.acos(math.sqrt(_check_probability(p0)))


def milliqang_from_probability(p0: float) -> float:
    """m = 1000 qg_Z = 2000 p0 - 1000 in m-qg."""
    return MILLIQANG_PER_QANG * qg_z_from_probability(p0)


def milliqang_gap(p0: float, transmissions: Iterable[float]) -> float:
    """Reading change in m-qg between input p0 and the cascaded population."""
    taus = list(transmissions)
    return milliqang_from_probability(cascade_probability(p0, taus)) - milliqang_from_probability(p0)


def staged_milliqang_gaps(p0: float, transmissions: Iterable[float]) -> list[float]:
    """m-qg gap after each stage; the sum telescopes to milliqang_gap."""
    p = _check_probability(p0)
    previous = milliqang_from_probability(p)
    gaps: list[float] = []
    for tau in transmissions:
        p *= _check_transmission(tau)
        current = milliqang_from_probability(p)
        gaps.append(current - previous)
        previous = current
    return gaps


def decibel_vs_qang(p0: float, transmissions: Iterable[float]) -> dict[str, float]:
    """Deterministic contrast of the dB gain and the qang readings of one chain."""
    taus = list(transmissions)
    p_in = _check_probability(p0)
    p_out = cascade_probability(p_in, taus)
    gaps = staged_milliqang_gaps(p_in, taus)
    return {
        "p0": p_in,
        "p_out": p_out,
        "delta_p": p_out - p_in,
        "db_gain": cascade_db(taus),
        "qg_z_in": qg_z_from_probability(p_in),
        "qg_z_out": qg_z_from_probability(p_out),
        "theta_in_rad": theta_from_probability(p_in),
        "theta_out_rad": theta_from_probability(p_out),
        "delta_theta_rad": theta_from_probability(p_out) - theta_from_probability(p_in),
        "m_in_mqg": milliqang_from_probability(p_in),
        "m_out_mqg": milliqang_from_probability(p_out),
        "delta_m_mqg": milliqang_gap(p_in, taus),
        "staged_gap_sum_mqg": math.fsum(gaps),
        "staged_gap_residual_mqg": math.fsum(gaps) - milliqang_gap(p_in, taus),
    }
