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
    "quantum_otto",
    "quantum_carnot",
    "ergotropy_qubit",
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


def _positive_finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value}.")
    return value


def _finite_component(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or not -1.0 <= value <= 1.0:
        raise ValueError(f"{name} must lie in [-1, 1], got {value}.")
    return value


def _thermal_m_qg(omega: float, kB_T: float) -> float:
    """Equilibrium m-qg reading at fixed omega and k_B T."""
    return 1000.0 * math.tanh(0.5 * omega / kB_T)


def quantum_otto(
    omega_c: float,
    omega_h: float,
    T_c: float,
    T_h: float,
    k_B: float = 1.0,
) -> dict:
    """Reversible two-level quantum Otto cycle, in ``qg``, ``m-qg`` and energy readings.

    Model: ``H_c=omega_c |1><1|``, ``H_h=omega_h |1><1|``,
    ``E(|0>)=0``, ``E(|1>)=omega``, ``omega_c -> omega_h -> omega_c``.
    The hot/cold thermalized readings are

    ``m_c=1000 tanh(omega_c/(2 k_B T_c))``,
    ``m_h=1000 tanh(omega_h/(2 k_B T_h))``.

    Signs use ``W_on=E_f-E_i``, ``Q=Q_in``, ``Delta E=Q+W_on``,
    ``W_out=-W_on``, ``Q_h=Q_h_in``, ``Q_c=-Q_c_out`` and
    ``W_out=Q_h-Q_c_out``.  Returns no `measured gain`, `mixed`, `no gain`,
    `against`, `unverified`, `not adopted`, or hardware claim.
    """
    omega_c = _positive_finite("omega_c", omega_c)
    omega_h = _positive_finite("omega_h", omega_h)
    T_c = _positive_finite("T_c", T_c)
    T_h = _positive_finite("T_h", T_h)
    k_B = _positive_finite("k_B", k_B)

    m_c = _thermal_m_qg(omega_c, k_B * T_c)
    m_h = _thermal_m_qg(omega_h, k_B * T_h)
    qg_z_c = m_c / 1000.0
    qg_z_h = m_h / 1000.0
    p0_c = (1.0 + qg_z_c) / 2.0
    p0_h = (1.0 + qg_z_h) / 2.0
    p1_c = (1.0 - qg_z_c) / 2.0
    p1_h = (1.0 - qg_z_h) / 2.0
    m_c_minus_m_h = m_c - m_h
    delta_p1 = p1_h - p1_c

    Q_h = omega_h * delta_p1
    Q_c_out = omega_c * delta_p1
    Q_c = -Q_c_out
    W_out = Q_h - Q_c_out
    W_on = -W_out
    W_comp_on = (omega_h - omega_c) * p1_c
    W_exp_on = (omega_c - omega_h) * p1_h
    Q = Q_h + Q_c
    eta = W_out / Q_h if Q_h > 0.0 else None
    eta_otto = 1.0 - omega_c / omega_h
    eta_carnot = 1.0 - T_c / T_h
    Sigma = Q_c_out / T_c - Q_h / T_h
    Sigma_bits = Sigma / (k_B * math.log(2.0))

    conditions = {
        "T_c_lt_T_h": T_c < T_h,
        "omega_c_lt_omega_h": omega_c < omega_h,
        "m_c_gt_m_h": m_c > m_h,
        "p1_c_lt_p1_h": p1_c < p1_h,
        "p0_c_gt_p0_h": p0_c > p0_h,
        "qg_Z_c_gt_qg_Z_h": qg_z_c > qg_z_h,
        "omega_c_over_T_c_gt_omega_h_over_T_h": omega_c / T_c > omega_h / T_h,
        "omega_c_over_kBT_c_gt_omega_h_over_kBT_h": (
            omega_c / (k_B * T_c) > omega_h / (k_B * T_h)
        ),
        "eta_otto_le_eta_carnot": eta_otto <= eta_carnot + 1e-12,
        "Q_h_positive": Q_h > 0.0,
        "Q_c_out_positive": Q_c_out > 0.0,
        "W_out_positive": W_out > 0.0,
        "Sigma_nonnegative": Sigma >= -1e-12,
    }

    return {
        "cycle": "quantum_otto",
        "W": W_on,
        "W_on": W_on,
        "W_out": W_out,
        "W_extracted": W_out,
        "W_comp": W_comp_on,
        "W_exp": W_exp_on,
        "W_comp_on": W_comp_on,
        "W_exp_on": W_exp_on,
        "Q": Q,
        "Q_in": Q_h,
        "Q_out": Q_c_out,
        "Q_h": Q_h,
        "Q_h_in": Q_h,
        "Q_c": Q_c,
        "Q_c_out": Q_c_out,
        "Q_c_rejected": Q_c_out,
        "Delta_E": 0.0,
        "Delta_E_cycle": 0.0,
        "eta": eta,
        "eta_otto": eta_otto,
        "eta_carnot": eta_carnot,
        "Sigma": Sigma,
        "Sigma_bits": Sigma_bits,
        "m-qg": m_c,
        "m_c": m_c,
        "m_h": m_h,
        "m_c_mqg": m_c,
        "m_h_mqg": m_h,
        "m_c_minus_m_h": m_c_minus_m_h,
        "m_c_minus_m_h_mqg": m_c_minus_m_h,
        "m_z": m_c,
        "m_z_c": m_c,
        "m_z_h": m_h,
        "m_th": m_c,
        "m_c_th": m_c,
        "m_h_th": m_h,
        "m_c_th_mqg": m_c,
        "m_h_th_mqg": m_h,
        "qg_Z_c": qg_z_c,
        "qg_Z_h": qg_z_h,
        "qg_X_c": 0.0,
        "qg_Y_c": 0.0,
        "qg_X_h": 0.0,
        "qg_Y_h": 0.0,
        "qg_S_c": qg_s_from_qg_z(qg_z_c),
        "qg_S_h": qg_s_from_qg_z(qg_z_h),
        "p0_c": p0_c,
        "p0_h": p0_h,
        "p1_c": p1_c,
        "p1_h": p1_h,
        "p_0_c": p0_c,
        "p_0_h": p0_h,
        "p_1_c": p1_c,
        "p_1_h": p1_h,
        "omega_c": omega_c,
        "omega_h": omega_h,
        "T_c": T_c,
        "T_h": T_h,
        "k_B": k_B,
        "beta_c": 1.0 / (k_B * T_c),
        "beta_h": 1.0 / (k_B * T_h),
        "conditions": conditions,
        "engine": all(conditions.values()),
    }


def quantum_carnot(
    T_c: float,
    T_h: float,
    Q_h: Optional[float] = None,
    k_B: float = 1.0,
) -> dict:
    """Reversible Carnot engine skeleton for ``T_c<T_h``.

    Uses ``Q_h`` heat into system from hot reservoir, ``Q_c_out`` heat rejected
    to cold reservoir, ``W_on`` work done on system, ``W_out=-W_on`` work done
    by system.  Conventions match :func:`quantum_otto`.  ``Q_h`` is optional:
    if omitted only efficiency + entropy production are returned; no hardware or
    `measured gain` claim.
    """
    T_c = _positive_finite("T_c", T_c)
    T_h = _positive_finite("T_h", T_h)
    k_B = _positive_finite("k_B", k_B)
    if not T_c < T_h:
        raise ValueError("Carnot engine expects 0 < T_c < T_h.")

    eta_carnot = 1.0 - T_c / T_h
    out = {
        "cycle": "quantum_carnot",
        "eta": eta_carnot,
        "eta_carnot": eta_carnot,
        "Sigma": 0.0,
        "Sigma_bits": 0.0,
        "W": None,
        "W_on": None,
        "W_out": None,
        "W_extracted": None,
        "Q": None,
        "Q_in": None,
        "Q_out": None,
        "Q_h": None,
        "Q_h_in": None,
        "Q_c": None,
        "Q_c_out": None,
        "Q_c_rejected": None,
        "Delta_E": 0.0,
        "Delta_E_cycle": 0.0,
        "Delta_S": 0.0,
        "T_c": T_c,
        "T_h": T_h,
        "k_B": k_B,
        "conditions": {"T_c_lt_T_h": T_c < T_h, "Sigma_zero": True},
    }
    if Q_h is None:
        return out

    Q_h = _positive_finite("Q_h", Q_h)
    Q_c_out = Q_h * T_c / T_h
    W_out = Q_h - Q_c_out
    W_on = -W_out
    Q_c = -Q_c_out
    out.update(
        Q_h=Q_h,
        Q_h_in=Q_h,
        Q_in=Q_h,
        Q_c=Q_c,
        Q_c_out=Q_c_out,
        Q_c_rejected=Q_c_out,
        Q_out=Q_c_out,
        Q=Q_h + Q_c,
        W=W_on,
        W_on=W_on,
        W_out=W_out,
        W_extracted=W_out,
    )
    return out


def ergotropy_qubit(
    omega: float,
    qg_z: float,
    r: Optional[float] = None,
    qg_x: float = 0.0,
    qg_y: float = 0.0,
) -> dict:
    """Ergotropy for a qubit with ``H=omega |1><1|`` and ``E(|0>)=0``.

    ``qg_Z`` is ``<sigma_z>``; ``m-qg=1000 qg_Z``; ``m_r=1000 r``;
    ``r=sqrt(qg_X^2+qg_Y^2+qg_Z^2)``; ``0 <= |qg_Z| <= r <= 1``.
    If ``r`` is omitted it is inferred from ``qg_x``, ``qg_y``, ``qg_z``;
    otherwise components are retained for readings but are not used in the
    qubit formula beyond ``|qg_Z| <= r``.

    ``E=omega(1-qg_Z)/2``, ``E_pass=omega(1-r)/2``,
    ``W_erg=omega(r-qg_Z)/2``, ``E_pass+W_erg=E``,
    ``W_erg=omega(m_r-m-qg)/2000`` in `m-qg`.  Diagonal ``r=|qg_Z|`` gives
    ``W_erg=omega max(0,-qg_Z)``.  Pure ``r=1`` gives
    ``W_erg=omega(1-qg_Z)/2``.  No claim that `qg_Z`, `m-qg`, `qg_S`, `qga`,
    `θ_qga`, `m`, `m_qg`, `m_z`, `m_x`, `m_y`, `m_r`, `m_c`, `m_h`, `m_th`,
    `m_c^th`, `m_h^th`, `mixed`, `no gain`, `against`, `unverified`,
    `not adopted`, `measured_gain`, or `measured gain` alone suffices.
    """
    omega = _positive_finite("omega", omega)
    qg_z = _check_qg_z(qg_z)
    qg_x = _finite_component("qg_X", qg_x)
    qg_y = _finite_component("qg_Y", qg_y)

    if r is None:
        r_value = math.sqrt(qg_x * qg_x + qg_y * qg_y + qg_z * qg_z)
        if r_value > 1.0 + 1e-12:
            raise ValueError("Bloch vector must satisfy qg_X^2 + qg_Y^2 + qg_Z^2 <= 1.")
        r_value = min(1.0, r_value)
    else:
        r_value = _check_radius(r)
    if r_value + 1e-12 < abs(qg_z):
        raise ValueError("r must be at least |qg_Z|.")

    E = 0.5 * omega * (1.0 - qg_z)
    E_pass = 0.5 * omega * (1.0 - r_value)
    W_erg = 0.5 * omega * (r_value - qg_z)
    W_erg = max(0.0, W_erg)
    E0 = 0.0
    E_ground = 0.0

    m_qg = 1000.0 * qg_z
    m_r = 1000.0 * r_value
    m_x = 1000.0 * qg_x
    m_y = 1000.0 * qg_y
    m_z = m_qg
    p0 = (1.0 + qg_z) / 2.0
    p1 = (1.0 - qg_z) / 2.0
    passive_fraction = (1.0 - r_value) / (1.0 - qg_z) if (1.0 - qg_z) > 1e-12 else None
    eta_erg_r = (r_value - qg_z) / (2.0 * r_value) if r_value > 0.0 else 0.0
    eta_erg_stored = W_erg / E if E > 1e-12 else None
    S_diag_bits = qg_s_from_qg_z(qg_z)
    S_rho_bits = _binary_entropy((1.0 + r_value) / 2.0)
    W_diagonal = omega * max(0.0, -qg_z) if abs(r_value - abs(qg_z)) < 1e-12 else None
    W_pure = 0.5 * omega * (1.0 - qg_z) if abs(r_value - 1.0) < 1e-12 else None
    W_pure_qga = None
    # Pure r=1: W=omega sin^2(theta/2); in qga, W=omega sin^2(pi theta_qga/1000).
    if abs(r_value - 1.0) < 1e-12:
        theta = math.acos(qg_z)
        W_pure_qga = omega * math.sin(math.pi * (1000.0 * theta / (2.0 * math.pi)) / 1000.0) ** 2

    return {
        "W_erg": W_erg,
        "W": W_erg,
        "W_out": W_erg,
        "W_erg_mqg": omega * (m_r - m_qg) / 2000.0,
        "W_diagonal": W_diagonal,
        "W_pure": W_pure,
        "W_pure_qga": W_pure_qga,
        "E": E,
        "E_pass": E_pass,
        "E_passive": E_pass,
        "E0": E0,
        "E_ground": E_ground,
        "E_stored": E - E0,
        "m-qg": m_qg,
        "m": m_qg,
        "m_qg": m_qg,
        "m_z": m_z,
        "m_x": m_x,
        "m_y": m_y,
        "m_r": m_r,
        "qg_Z": qg_z,
        "qg_X": qg_x,
        "qg_Y": qg_y,
        "qg_S": S_diag_bits,
        "S_bits": S_rho_bits,
        "S_diag_bits": S_diag_bits,
        "S_rho_bits": S_rho_bits,
        "p0": p0,
        "p1": p1,
        "p_0": p0,
        "p_1": p1,
        "r": r_value,
        "eta_erg_r": eta_erg_r,
        "eta_erg_stored": eta_erg_stored,
        "eta": eta_erg_r,
        "eta_erg": eta_erg_r,
        "eta_erg_qga": eta_erg_r,
        "passive_fraction": passive_fraction,
        "stored_fraction": eta_erg_stored,
    }
