"""qang.qseismo -- sismologia de ondas 1D simplificada leida en unidades qg.

Modulo de **simulacion fisica estandar** (NumPy exacto, sin SDK). Resuelve la
onda elastica/acustica 1D lineal en un medio homogeneo por diferencias finitas
explicitas y lee observables (desplazamiento, velocidad, energia relativa y
llegada de fase) en `qg_Z`, `m-qg`.

No modela Tierra real, no invierte sismogramas, no predice terremotos y no
afirma hardware. `m-qg` no es metro, m/s ni Joule.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

__all__ = [
    "wave_speed_m_s",
    "cfl_1d_wave",
    "ricker_source",
    "elastic_wave_step_1d",
    "displacement_reading_qg",
    "velocity_reading_qg",
    "energy_reading_qg",
    "arrival_sample",
    "error_reading_qg",
    "shot_noise_milliqang_seismo",
    "shots_for_resolution_seismo",
    "compare_without_qang",
    "compare_with_qang",
]


def _finite(value: float, name: str) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v}.")
    return v


def _qg_in_range(value: float, name: str) -> float:
    v = _finite(value, name)
    if not -1.0 <= v <= 1.0:
        raise ValueError(f"{name} must lie in [-1, 1], got {v}.")
    return v


def _positive(value: float, name: str) -> float:
    v = _finite(value, name)
    if v <= 0.0:
        raise ValueError(f"{name} must be positive, got {v}.")
    return v


def _nonnegative(value: float, name: str) -> float:
    v = _finite(value, name)
    if v < 0.0:
        raise ValueError(f"{name} must be non-negative, got {v}.")
    return v


def wave_speed_m_s(modulus_pa: float, density_kg_m3: float) -> float:
    """Celeridad de onda 1D lineal: c = sqrt(M/rho) [m/s]."""
    m = _positive(modulus_pa, "modulus_pa")
    rho = _positive(density_kg_m3, "density_kg_m3")
    return math.sqrt(m / rho)


def cfl_1d_wave(c_m_s: float, dt_s: float, dx_m: float) -> float:
    """Numero de Courant 1D: c*dt/dx."""
    c = _nonnegative(c_m_s, "c_m_s")
    dt = _nonnegative(dt_s, "dt_s")
    dx = _positive(dx_m, "dx_m")
    return c * dt / dx


def ricker_source(t_s: float, f0_hz: float, t0_s: float) -> float:
    """Fuente Ricker (Mexican hat) escalar; parametros del llamante."""
    t = _finite(t_s, "t_s")
    f0 = _positive(f0_hz, "f0_hz")
    t0 = _finite(t0_s, "t0_s")
    a = math.pi * f0 * (t - t0)
    return (1.0 - 2.0 * a * a) * math.exp(-(a * a))


def elastic_wave_step_1d(
    u: np.ndarray,
    u_prev: np.ndarray,
    c_m_s: float,
    dt_s: float,
    dx_m: float,
    source: float = 0.0,
    source_index: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Un paso explicito de onda 1D: u_tt = c^2 u_xx.

    Esquema de segundo orden en espacio/tiempo con bordes fijos (u=0). El
    llamante debe verificar CFL <= 1; no hay absorbedor implicito.
    """
    u_arr = np.asarray(u, dtype=float)
    up_arr = np.asarray(u_prev, dtype=float)
    if u_arr.ndim != 1 or up_arr.ndim != 1 or u_arr.shape != up_arr.shape:
        raise ValueError("u and u_prev must be 1-D arrays with the same shape.")
    if u_arr.size < 3:
        raise ValueError("u must have at least 3 points.")
    if not (np.isfinite(u_arr).all() and np.isfinite(up_arr).all()):
        raise ValueError("u and u_prev must be finite.")
    c = _positive(c_m_s, "c_m_s")
    dt = _nonnegative(dt_s, "dt_s")
    dx = _positive(dx_m, "dx_m")
    src = _finite(source, "source")
    idx = int(source_index)
    if idx < 0 or idx >= u_arr.size:
        raise ValueError("source_index out of range.")

    r2 = (c * dt / dx) ** 2
    u_next = np.zeros_like(u_arr)
    u_next[1:-1] = (
        2.0 * u_arr[1:-1]
        - up_arr[1:-1]
        + r2 * (u_arr[2:] - 2.0 * u_arr[1:-1] + u_arr[:-2])
    )
    u_next[idx] += (dt * dt) * src
    u_next[0] = 0.0
    u_next[-1] = 0.0
    return u_next, u_arr.copy()


def displacement_reading_qg(displacement_m: float, reference_m: float) -> float:
    """Lectura normalizada de desplazamiento: (u-ref)/(u+ref)."""
    u = _finite(displacement_m, "displacement_m")
    ref = _positive(reference_m, "reference_m")
    den = u + ref
    if abs(den) <= 1e-15:
        raise ValueError("displacement + reference must be non-zero.")
    return (u - ref) / den


def velocity_reading_qg(velocity_m_s: float, reference_m_s: float) -> float:
    """Lectura normalizada de velocidad: (v-ref)/(v+ref), v,ref >= 0."""
    v = _nonnegative(abs(velocity_m_s), "velocity_m_s")
    ref = _positive(reference_m_s, "reference_m_s")
    return (v - ref) / (v + ref)


def energy_reading_qg(energy: float, reference_energy: float) -> float:
    """Lectura normalizada de energia relativa (misma unidad): (E-ref)/(E+ref)."""
    e = _nonnegative(energy, "energy")
    ref = _positive(reference_energy, "reference_energy")
    return (e - ref) / (e + ref)


def arrival_sample(trace: np.ndarray, threshold: float) -> int:
    """Indice de primera llegada donde |traza| >= umbral; -1 si no llega."""
    arr = np.asarray(trace, dtype=float).reshape(-1)
    thr = _nonnegative(threshold, "threshold")
    hits = np.where(np.abs(arr) >= thr)[0]
    return int(hits[0]) if hits.size else -1


def error_reading_qg(measured: float, truth: float) -> float:
    """Error simetrico acotado: (measured-truth)/(measured+truth)."""
    m = _finite(measured, "measured")
    t = _finite(truth, "truth")
    den = m + t
    if abs(den) <= 1e-15:
        raise ValueError("measured + truth must be non-zero.")
    return (m - t) / den


def shot_noise_milliqang_seismo(qg_z: float, n_shots: int) -> float:
    """Desviacion de disparo de una lectura qg_Z en m-qg."""
    qg = _qg_in_range(qg_z, "qg_z")
    n = int(n_shots)
    if n <= 0:
        raise ValueError("n_shots must be positive.")
    return 1000.0 * math.sqrt(max(0.0, 1.0 - qg * qg)) / math.sqrt(n)


def shots_for_resolution_seismo(delta_mqg: float, qg_z: float) -> int:
    """Disparos necesarios para resolver delta_mqg con una lectura qg_Z."""
    delta = _positive(delta_mqg, "delta_mqg")
    qg = _qg_in_range(qg_z, "qg_z")
    denom = 1000.0 * math.sqrt(max(0.0, 1.0 - qg * qg))
    if denom <= 0.0:
        return 1
    return int(math.ceil((denom / delta) ** 2))


def compare_without_qang(
    truth: Dict[str, float], measured: Dict[str, float]
) -> Dict[str, float]:
    """Baseline sin qang: errores en unidades fisicas mixtas, sin escala comun."""
    out: Dict[str, float] = {}
    for key in ("peak_displacement_m", "peak_velocity_m_s", "arrival_s", "energy_proxy"):
        if key in truth and key in measured:
            out[f"abs_err_{key}"] = abs(float(measured[key]) - float(truth[key]))
    out["common_scale"] = float("nan")
    out["shot_budget_mqg"] = float("nan")
    return out


def compare_with_qang(
    truth: Dict[str, float],
    measured: Dict[str, float],
    displacement_ref_m: float = 1e-6,
    velocity_ref_m_s: float = 1e-5,
    energy_ref: float = 1.0,
    n_shots: int = 10000,
) -> Dict[str, float]:
    """Con qang: lecturas qg/m-qg comunes y presupuesto de disparo."""
    out: Dict[str, float] = {}

    if "peak_displacement_m" in truth and "peak_displacement_m" in measured:
        out["displacement_reading_qg"] = displacement_reading_qg(
            measured["peak_displacement_m"], displacement_ref_m
        )
        err = error_reading_qg(measured["peak_displacement_m"], truth["peak_displacement_m"])
        out["displacement_error_qg"] = err
        out["displacement_error_mqg"] = 1000.0 * err

    if "peak_velocity_m_s" in truth and "peak_velocity_m_s" in measured:
        out["velocity_reading_qg"] = velocity_reading_qg(
            measured["peak_velocity_m_s"], velocity_ref_m_s
        )
        err = error_reading_qg(measured["peak_velocity_m_s"], truth["peak_velocity_m_s"])
        out["velocity_error_qg"] = err
        out["velocity_error_mqg"] = 1000.0 * err

    if "energy_proxy" in truth and "energy_proxy" in measured:
        out["energy_reading_qg"] = energy_reading_qg(measured["energy_proxy"], energy_ref)
        err = error_reading_qg(measured["energy_proxy"], truth["energy_proxy"])
        out["energy_error_qg"] = err
        out["energy_error_mqg"] = 1000.0 * err

    if "arrival_s" in truth and "arrival_s" in measured:
        err = error_reading_qg(measured["arrival_s"], truth["arrival_s"])
        out["arrival_error_qg"] = err
        out["arrival_error_mqg"] = 1000.0 * err

    err_keys = ("displacement_error_mqg", "velocity_error_mqg", "energy_error_mqg", "arrival_error_mqg")
    vals = [abs(out[k]) for k in err_keys if k in out]
    out["max_abs_error_mqg"] = max(vals) if vals else float("nan")
    out["shot_sigma_mqg"] = shot_noise_milliqang_seismo(out.get("displacement_reading_qg", 0.0), n_shots)
    out["n_shots"] = int(n_shots)
    return out
