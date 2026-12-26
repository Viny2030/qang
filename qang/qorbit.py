"""qang.qorbit -- propagación orbital simplificada leída en unidades qg.

Módulo de **simulación física estándar** (NumPy). No añade dinámica orbital nueva:
implementa propagación Kepleriana (dos cuerpos, circular/elíptica por anomalía
media) y una perturbación secular J2 de primer orden (solo RAAN/argumento/perigeo
y anomalía media; aproximación estándar). Lee observables en `qg_Z/m-qg/qga`.

No afirma desempeño de misión, ni usa datos reales, ni reemplaza propagadores
operacionales (SPICE/GMAT/SGP4). `m-qg` no es km, m/s ni rad.
"""
from __future__ import annotations

import math
from typing import Dict

from .qga import qga_from_radians

__all__ = [
    "MU_EARTH_KM3_S2",
    "R_EARTH_KM",
    "J2_EARTH",
    "circular_orbit_period_s",
    "mean_motion_rad_s",
    "propagate_circular",
    "propagate_j2_secular",
    "radial_qg",
    "phase_qga",
    "track_error_qg",
    "shot_noise_milliqang_orbit",
    "shots_for_resolution_orbit",
    "compare_without_qang",
    "compare_with_qang",
]

MU_EARTH_KM3_S2 = 398600.4418
R_EARTH_KM = 6378.1363
J2_EARTH = 1.08262668e-3


def _check_pos(value: float, name: str) -> float:
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} must be positive, got {v}.")
    return v


def _check_finite(value: float, name: str) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v}.")
    return v


def _qg_in_range(value: float, name: str) -> float:
    v = _check_finite(value, name)
    if not -1.0 <= v <= 1.0:
        raise ValueError(f"{name} must lie in [-1, 1], got {v}.")
    return v


def circular_orbit_period_s(a_km: float, mu: float = MU_EARTH_KM3_S2) -> float:
    """Periodo orbital circular [s]."""
    a_km = _check_pos(a_km, "a_km")
    mu = _check_pos(mu, "mu")
    return 2.0 * math.pi * math.sqrt(a_km ** 3 / mu)


def mean_motion_rad_s(a_km: float, mu: float = MU_EARTH_KM3_S2) -> float:
    """Movimiento medio n [rad/s]."""
    a_km = _check_pos(a_km, "a_km")
    mu = _check_pos(mu, "mu")
    return math.sqrt(mu / a_km ** 3)


def propagate_circular(
    a_km: float,
    t_s: float,
    phase0_rad: float = 0.0,
    mu: float = MU_EARTH_KM3_S2,
) -> Dict[str, float]:
    """Propaga órbita circular (2 cuerpos). Devuelve fase, posición plana y velocidad."""
    a_km = _check_pos(a_km, "a_km")
    t_s = _check_finite(t_s, "t_s")
    phase0_rad = _check_finite(phase0_rad, "phase0_rad")
    n = mean_motion_rad_s(a_km, mu)
    phase = (phase0_rad + n * t_s) % (2.0 * math.pi)
    r = a_km
    x = r * math.cos(phase)
    y = r * math.sin(phase)
    v = math.sqrt(mu / a_km)
    vx = -v * math.sin(phase)
    vy = v * math.cos(phase)
    return {
        "a_km": a_km,
        "t_s": t_s,
        "n_rad_s": n,
        "phase_rad": phase,
        "r_km": r,
        "x_km": x,
        "y_km": y,
        "v_km_s": v,
        "vx_km_s": vx,
        "vy_km_s": vy,
    }


def propagate_j2_secular(
    a_km: float,
    e: float,
    i_rad: float,
    raan0_rad: float,
    argp0_rad: float,
    m0_rad: float,
    t_s: float,
    mu: float = MU_EARTH_KM3_S2,
    j2: float = J2_EARTH,
    r_body_km: float = R_EARTH_KM,
) -> Dict[str, float]:
    """Perturbación secular J2 de primer orden (solo ángulos/mean motion).

    Aproximación estándar para órbitas no singulares (e no 0/1). No propaga
    arrastre, tercer cuerpo ni maniobras. Devuelve elementos/ángulos actualizados.
    """
    a_km = _check_pos(a_km, "a_km")
    e = float(e)
    if not 0.0 <= e < 1.0:
        raise ValueError(f"e must be in [0,1), got {e}.")
    i_rad = _check_finite(i_rad, "i_rad")
    for name, v in ("raan0_rad", raan0_rad), ("argp0_rad", argp0_rad), ("m0_rad", m0_rad):
        _check_finite(v, name)
    t_s = _check_finite(t_s, "t_s")
    mu = _check_pos(mu, "mu")
    j2 = _check_finite(j2, "j2")
    r_body_km = _check_pos(r_body_km, "r_body_km")

    n0 = mean_motion_rad_s(a_km, mu)
    p = a_km * (1.0 - e * e)
    if p <= 0.0:
        raise ValueError("semi-latus rectum must be positive.")
    factor = 1.5 * j2 * (r_body_km / p) ** 2 * n0
    cos_i = math.cos(i_rad)
    sin_i2 = math.sin(i_rad) ** 2
    raan_dot = -factor * cos_i
    argp_dot = 0.5 * factor * (4.0 - 5.0 * sin_i2)
    m_dot = n0 + 0.5 * factor * math.sqrt(1.0 - e * e) * (2.0 - 3.0 * sin_i2)

    raan = (raan0_rad + raan_dot * t_s) % (2.0 * math.pi)
    argp = (argp0_rad + argp_dot * t_s) % (2.0 * math.pi)
    m_anom = (m0_rad + m_dot * t_s) % (2.0 * math.pi)
    return {
        "a_km": a_km,
        "e": e,
        "i_rad": i_rad,
        "n0_rad_s": n0,
        "raan_rad": raan,
        "argp_rad": argp,
        "mean_anomaly_rad": m_anom,
        "raan_dot_rad_s": raan_dot,
        "argp_dot_rad_s": argp_dot,
        "m_dot_rad_s": m_dot,
    }


def radial_qg(r_km: float, r_ref_km: float) -> float:
    """Lectura radial adimensional: qg_Z = (r-r_ref)/(r+r_ref), en [-1,1]."""
    r_km = _check_pos(r_km, "r_km")
    r_ref_km = _check_pos(r_ref_km, "r_ref_km")
    return (r_km - r_ref_km) / (r_km + r_ref_km)


def phase_qga(phase_rad: float) -> float:
    """Fase orbital en qga (1000 qga = 2*pi rad)."""
    return float(qga_from_radians(phase_rad % (2.0 * math.pi)))


def track_error_qg(measured: float, reference: float) -> float:
    """Error relativo simétrico en escala qg: (m-r)/(m+r)."""
    measured = _check_finite(measured, "measured")
    reference = _check_finite(reference, "reference")
    den = measured + reference
    if abs(den) <= 1e-15:
        raise ValueError("measured + reference must be non-zero.")
    return (measured - reference) / den


def shot_noise_milliqang_orbit(qg_z: float, n_shots: int) -> float:
    """Ruido de disparo (m-qg) para una lectura orbital qg_Z.

    sigma = 1000 * sqrt(1 - qg_Z^2) / sqrt(N). El signo de qg_Z no afecta
    la desviación; la fórmula es la de qang.probability para qg_Z = cos(theta).
    """
    qg_z = _qg_in_range(qg_z, "qg_z")
    n_shots = int(n_shots)
    if n_shots <= 0:
        raise ValueError("n_shots must be positive.")
    return 1000.0 * math.sqrt(max(0.0, 1.0 - qg_z * qg_z)) / math.sqrt(n_shots)


def shots_for_resolution_orbit(delta_mqg: float, qg_z: float) -> int:
    """Disparos para resolver delta_mqg en una lectura orbital."""
    qg_z = _qg_in_range(qg_z, "qg_z")
    delta_mqg = _check_pos(delta_mqg, "delta_mqg")
    denom = 1000.0 * math.sqrt(max(0.0, 1.0 - qg_z * qg_z))
    if denom <= 0.0:
        return 1
    return int(math.ceil((denom / delta_mqg) ** 2))


def compare_without_qang(
    truth: Dict[str, float], measured: Dict[str, float]
) -> Dict[str, float]:
    """Baseline sin qang: errores en unidades mixtas (km, km/s, rad)."""
    keys = ("r_km", "v_km_s", "phase_rad")
    out: Dict[str, float] = {}
    for k in keys:
        if k in truth and k in measured:
            out[f"abs_err_{k}"] = abs(float(measured[k]) - float(truth[k]))
    # No hay escala común ni presupuesto de disparo adimensional.
    out["common_scale"] = float("nan")
    out["shot_budget_mqg"] = float("nan")
    return out


def compare_with_qang(
    truth: Dict[str, float], measured: Dict[str, float], n_shots: int = 10000
) -> Dict[str, float]:
    """Con qang: errores comparables en m-qg/qga + presupuesto de disparo."""
    out: Dict[str, float] = {}
    if "r_km" in truth and "r_km" in measured:
        qg_r = track_error_qg(measured["r_km"], truth["r_km"])
        out["radial_qg"] = qg_r
        out["radial_mqg"] = 1000.0 * qg_r
    if "v_km_s" in truth and "v_km_s" in measured:
        qg_v = track_error_qg(measured["v_km_s"], truth["v_km_s"])
        out["velocity_qg"] = qg_v
        out["velocity_mqg"] = 1000.0 * qg_v
    if "phase_rad" in truth and "phase_rad" in measured:
        dphi = (float(measured["phase_rad"]) - float(truth["phase_rad"]) + math.pi) % (2.0 * math.pi) - math.pi
        out["phase_err_rad"] = abs(dphi)
        out["phase_err_qga"] = abs(qga_from_radians(abs(dphi)))
        # Lectura de fase como observable de qubit: qg_Z = cos(phi)
        qg_phi = math.cos(float(measured["phase_rad"]))
        out["phase_qg_z"] = qg_phi
        out["phase_shot_sigma_mqg"] = shot_noise_milliqang_orbit(qg_phi, n_shots)
    # Índice común: máximo error absoluto en m-qg entre observables normalizados.
    # La desviación por disparo NO es un error medido; se reporta aparte.
    mqg_err_keys = ("radial_mqg", "velocity_mqg")
    mqg_vals = [abs(out[k]) for k in mqg_err_keys if k in out]
    out["max_abs_error_mqg"] = max(mqg_vals) if mqg_vals else float("nan")
    out["n_shots"] = int(n_shots)
    return out
