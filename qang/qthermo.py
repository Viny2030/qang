"""qang.qthermo -- work and heat fluctuations, entropy and ergotropy in qg/qga.

The module is NumPy/math only.  For a qubit with H = omega |1><1| (ground
state |0>) and qg_Z = p0 - p1:

    p0 = (1 + qg_Z)/2,  p1 = (1 - qg_Z)/2.

The identities in this module are exact for the stated qubit models; they
name or rescale standard thermodynamics and claim no computational gain.
"""

from __future__ import annotations

import math
from typing import Optional

from .core import qg_s_from_qg_z

__all__ = [
    "work_variance_qg",
    "heat_entropy_qg",
    "ergotropy_fraction_qga",
]


def _check_qg_z(qg_z: float) -> float:
    value = float(qg_z)
    if not -1.0 <= value <= 1.0:
        raise ValueError(f"qg_Z must lie in [-1, 1], got {qg_z}.")
    return value


def _check_radius(r: float) -> float:
    value = float(r)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"r must lie in [0, 1], got {r}.")
    return value


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _kl_binary(p: float, q: float) -> float:
    if p <= 0.0:
        return math.inf if q >= 1.0 else -math.log2(1.0 - q)
    if p >= 1.0:
        return math.inf if q <= 0.0 else -math.log2(q)
    if q <= 0.0 or q >= 1.0:
        return math.inf
    return p * math.log2(p / q) + (1.0 - p) * math.log2((1.0 - p) / (1.0 - q))


def work_variance_qg(delta_omega: float, qg_z: float, r2: Optional[float] = None) -> float:
    """Variance of the work of a sudden quench by delta_omega, in omega^2.

    The two work outcomes are 0 and delta_omega with probabilities p0 and p1,
    so Var(W) = delta_omega^2 p0 p1 = delta_omega^2 (1 - qg_Z^2)/4.  The
    optional r2 = qg_X^2 + qg_Y^2 + qg_Z^2 is checked against qg_Z (it does
    not change the diagonal work distribution).
    """
    qg_z = _check_qg_z(qg_z)
    if r2 is not None:
        radius2 = float(r2)
        if not 0.0 <= radius2 <= 1.0 + 1e-12:
            raise ValueError(f"r2 must lie in [0, 1], got {r2}.")
        if radius2 + 1e-12 < qg_z * qg_z:
            raise ValueError("r2 must be at least qg_Z^2.")
    return float(delta_omega) ** 2 * (1.0 - qg_z * qg_z) / 4.0


def heat_entropy_qg(beta: float, omega: float, qg_z: float, r: float) -> dict:
    """Heat moments and entropy production under a complete-reset thermal map.

    The reference state is thermal at beta, with qg_Z^th = tanh(beta*omega/2).
    The heat exchanged with the bath has mean and variance

        <Q> = omega/2 (qg_Z - qg_Z^th),
        Var(Q) = omega^2/4 [(1 - qg_Z^2) + (1 - (qg_Z^th)^2)].

    The entropy production is the relative entropy to the thermal state,
    D(rho || tau_beta) = D_cl(p || p_th) + [qg_S - S(rho)], in bits, with
    qg_S = H((1 + qg_Z)/2) and S(rho) = H((1 + r)/2).
    """
    beta = float(beta)
    omega = float(omega)
    qg_z = _check_qg_z(qg_z)
    r = _check_radius(r)
    if beta < 0.0:
        raise ValueError(f"beta must be non-negative, got {beta}.")
    if omega < 0.0:
        raise ValueError(f"omega must be non-negative, got {omega}.")
    if r + 1e-12 < abs(qg_z):
        raise ValueError("r must be at least |qg_Z|.")

    thermal_qg_z = math.tanh(0.5 * beta * omega)
    p = (1.0 + qg_z) / 2.0
    p_thermal = (1.0 + thermal_qg_z) / 2.0
    qg_s = qg_s_from_qg_z(qg_z)
    s_rho = _binary_entropy((1.0 + r) / 2.0)
    relative_entropy = _kl_binary(p, p_thermal) + (qg_s - s_rho)
    if relative_entropy < 0.0 and relative_entropy > -1e-12:
        relative_entropy = 0.0

    return {
        "mean_heat": 0.5 * omega * (qg_z - thermal_qg_z),
        "var_heat": 0.25 * omega**2 * (
            (1.0 - qg_z * qg_z) + (1.0 - thermal_qg_z * thermal_qg_z)
        ),
        "qg_s": qg_s,
        "s_rho": s_rho,
        "thermal_qg_z": thermal_qg_z,
        "relative_entropy": relative_entropy,
    }


def ergotropy_fraction_qga(qg_z: float, r: float, omega: float = 1.0) -> float:
    """Extractable fraction of the stored energy of a qubit, in qga terms.

    With H = omega |1><1| and Bloch radius r, the ergotropy is
    W = omega/2 (r - qg_Z), so eta = W/(omega r) = (r - qg_Z)/(2r).  For a
    pure state qg_Z = r cos(theta), this is sin^2(theta/2), i.e.
    sin^2(pi * theta_qga / 1000).  The stored-energy fraction is
    W/(E - E0) = (r - qg_Z)/(1 - qg_Z), which is 1 minus the passive fraction.
    """
    qg_z = _check_qg_z(qg_z)
    r = _check_radius(r)
    omega = float(omega)
    if omega <= 0.0:
        raise ValueError(f"omega must be positive, got {omega}.")
    if r + 1e-12 < abs(qg_z):
        raise ValueError("r must be at least |qg_Z|.")
    if r == 0.0:
        return 0.0
    return max(0.0, min(1.0, (r - qg_z) / (2.0 * r)))
