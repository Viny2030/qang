"""qang.qbh -- agujeros negros Schwarzschild leídos en unidades `qg`.

Módulo de **modelado teórico exploratorio / `unverified`**. Implementa solo
geometría Schwarzschild estándar (no rotante, sin carga) leída en
`qg_Z`/`m-qg`/`qga`: radio de Schwarzschild, esfera de fotones, ISCO de
partícula de prueba, desplazamiento gravitacional al infinito y marea
geodésica. No añade física nueva, no usa datos reales, no afirma hardware,
ni resultados observacionales. `m-qg` no es km; `qga` no es rad leído.
Backend: NumPy exacto.

Separado de `qang.qchronos` / `qang.qtimeloop`: no comparte observables ni
métricas con la simulación física estándar.
"""
from __future__ import annotations

import math
from typing import Dict

from .qga import qga_from_radians

__all__ = [
    "C_LIGHT_KM_S",
    "G_SI",
    "SOLAR_MASS_KG",
    "schwarzschild_radius_km",
    "photon_sphere_km",
    "isco_km",
    "gravitational_redshift_inf",
    "tidal_acceleration_ms2",
    "horizon_qg_z",
    "radius_qg",
    "compare_without_qang",
    "compare_with_qang",
]

# Constantes CODATA aproximadas (constantes exactas definidas por SI para c y G
# con incertidumbre; aquí valores redondeados para determinismo del ejemplo).
C_LIGHT_KM_S = 299792.458
G_SI = 6.67430e-11  # m^3 kg^-1 s^-2
SOLAR_MASS_KG = 1.98847e30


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


def schwarzschild_radius_km(mass_sol: float) -> float:
    """Radio de Schwarzschild rs = 2 G M / c^2, en km."""
    mass_sol = _check_pos(mass_sol, "mass_sol")
    mass_kg = mass_sol * SOLAR_MASS_KG
    return 2.0 * G_SI * mass_kg / (C_LIGHT_KM_S * 1000.0) ** 2 / 1000.0


def photon_sphere_km(mass_sol: float) -> float:
    """Esfera de fotones r_ph = 3 G M / c^2 = 1.5 rs, en km."""
    return 1.5 * schwarzschild_radius_km(mass_sol)


def isco_km(mass_sol: float) -> float:
    """ISCO de partícula de prueba no rotante r_isco = 6 G M / c^2 = 3 rs, en km."""
    return 3.0 * schwarzschild_radius_km(mass_sol)


def gravitational_redshift_inf(r_km: float, mass_sol: float) -> float:
    """Desplazamiento al infinito z_inf = (1 - rs/r)^(-1/2) - 1 (r > rs)."""
    r_km = _check_pos(r_km, "r_km")
    mass_sol = _check_pos(mass_sol, "mass_sol")
    rs = schwarzschild_radius_km(mass_sol)
    if r_km <= rs:
        raise ValueError(f"r_km={r_km} must be outside the horizon rs={rs} km.")
    return (1.0 - rs / r_km) ** (-0.5) - 1.0


def tidal_acceleration_ms2(r_km: float, mass_sol: float, delta_r_m: float = 1.0) -> float:
    """Aceleración de marea radial aproximada |a| ≈ 2 G M delta_r / r^3, en m/s^2."""
    r_km = _check_pos(r_km, "r_km")
    mass_sol = _check_pos(mass_sol, "mass_sol")
    mass_kg = mass_sol * SOLAR_MASS_KG
    r_m = r_km * 1000.0
    if r_m <= schwarzschild_radius_km(mass_sol) * 1000.0:
        raise ValueError("r must be outside the horizon.")
    return 2.0 * G_SI * mass_kg * delta_r_m / r_m ** 3


def horizon_qg_z() -> float:
    """Lectura qg_Z en el horizonte (límite r -> rs de radius_qg: qg_Z = -1)."""
    return -1.0


def radius_qg(r_km: float, mass_sol: float) -> float:
    """Lectura adimensional qg_Z = 1 - 2 rs/r en (-1, 1) para r > rs.

    Equivale a p0 = 1 - rs/r; el límite r -> rs da horizon_qg_z() = -1.
    """
    r_km = _check_pos(r_km, "r_km")
    mass_sol = _check_pos(mass_sol, "mass_sol")
    rs = schwarzschild_radius_km(mass_sol)
    if r_km <= rs:
        raise ValueError(f"r_km={r_km} must be outside the horizon rs={rs} km.")
    return 1.0 - 2.0 * rs / r_km


def _baseline(r_km: float, mass_sol: float) -> Dict[str, float]:
    rs = schwarzschild_radius_km(mass_sol)
    return {
        "rs_km": rs,
        "r_ph_km": photon_sphere_km(mass_sol),
        "r_isco_km": isco_km(mass_sol),
        "qg_z": radius_qg(r_km, mass_sol),
        "z_inf": gravitational_redshift_inf(r_km, mass_sol),
    }


def compare_without_qang(truth: Dict[str, float], meas: Dict[str, float]) -> Dict[str, float]:
    """Baseline: errores en unidades físicas (km, adimensional z). No hay escala común."""
    return {
        "abs_err_rs_km": abs(meas.get("rs_km", 0.0) - truth.get("rs_km", 0.0)),
        "abs_err_z_inf": abs(meas.get("z_inf", 0.0) - truth.get("z_inf", 0.0)),
        "abs_err_qg_z": abs(meas.get("qg_z", 0.0) - truth.get("qg_z", 0.0)),
        "common_scale": float("nan"),
        "shot_budget_mqg": float("nan"),
    }


def compare_with_qang(truth: Dict[str, float], meas: Dict[str, float], n_shots: int = 10000) -> Dict[str, float]:
    """Con qang: mismo error de radio en m-qg, fase/desplazamiento en qga, presupuesto de disparo."""
    n_shots = int(n_shots)
    if n_shots <= 0:
        raise ValueError("n_shots must be positive.")
    dqg = meas.get("qg_z", 0.0) - truth.get("qg_z", 0.0)
    # m-qg = 1000 * qg_Z; shot sigma en m-qg = 1000 * sqrt(1 - qg_Z^2) / sqrt(N)
    qz = truth.get("qg_z", 0.0)
    shot_sigma_mqg = 1000.0 * math.sqrt(max(0.0, 1.0 - qz * qz) / n_shots)
    dz = meas.get("z_inf", 0.0) - truth.get("z_inf", 0.0)
    return {
        "rs_error_mqg": 1000.0 * dqg,
        "z_error_qga": qga_from_radians(dz),
        "max_abs_error_mqg": max(abs(1000.0 * dqg), abs(1000.0 * dz)),
        "shot_sigma_mqg": shot_sigma_mqg,
        "common_scale": 1000.0,
        "n_shots": float(n_shots),
    }
