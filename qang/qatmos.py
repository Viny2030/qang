"""qang.qatmos -- dinámica atmosférica simplificada leída en unidades qg.

Módulo de **simulación física estándar** (NumPy exacto, sin SDK). Implementa
advección-difusión 2D de un escalar (trazador/temperatura) y lecturas
normalizadas `qg_Z`, `m-qg` y `qga` de observables atmosféricos declarados
por el llamante.

**No añade nueva física atmosférica**, no pronostica clima real, no asimila
datos y no afirma hardware. `m-qg` no es kelvin, m/s ni rad; `qga` es una
unidad angular (1000 qga = 2*pi rad).
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

from .qga import qga_from_radians

__all__ = [
    "advection_diffusion_step",
    "gaussian_blob_2d",
    "mean_reading_qg",
    "speed_reading_qg",
    "wind_direction_qga",
    "error_reading_qg",
    "shot_noise_milliqang_atmos",
    "shots_for_resolution_atmos",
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


def advection_diffusion_step(
    field: np.ndarray,
    u: float | np.ndarray,
    v: float | np.ndarray,
    dt: float,
    dx: float,
    dy: float,
    kappa: float,
) -> np.ndarray:
    """Un paso de advección-difusión 2D: dT/dt = -u dT/dx - v dT/dy + kappa lap(T).

    Diferencias finitas centradas y frontera de gradiente cero implícita en
    ``np.gradient``. No garantiza estabilidad/CFL; el llamante debe verificarla.
    """
    f = np.asarray(field, dtype=float)
    dt = _nonnegative(dt, "dt")
    dx = _positive(dx, "dx")
    dy = _positive(dy, "dy")
    kappa = _nonnegative(kappa, "kappa")
    if f.ndim != 2:
        raise ValueError("field must be a 2-D array.")
    u_arr = np.broadcast_to(np.asarray(u, dtype=float), f.shape)
    v_arr = np.broadcast_to(np.asarray(v, dtype=float), f.shape)
    if u_arr.shape != f.shape or v_arr.shape != f.shape:
        raise ValueError("u and v must be scalars or match field shape.")
    grad_x = np.gradient(f, dx, axis=1)
    grad_y = np.gradient(f, dy, axis=0)
    lap = (
        np.gradient(grad_x, dx, axis=1)
        + np.gradient(grad_y, dy, axis=0)
    )
    return f + dt * (-u_arr * grad_x - v_arr * grad_y + kappa * lap)


def gaussian_blob_2d(
    nx: int,
    ny: int,
    amplitude: float,
    center: tuple[float, float],
    sigma: tuple[float, float],
    dx: float = 1.0,
    dy: float = 1.0,
    background: float = 0.0,
) -> np.ndarray:
    """Campo Gaussiano 2D idealizado para *smoke tests*; parámetros los declara el llamante."""
    nx = int(nx)
    ny = int(ny)
    if nx < 3 or ny < 3:
        raise ValueError("nx and ny must be at least 3.")
    dx = _positive(dx, "dx")
    dy = _positive(dy, "dy")
    sigma_x = _positive(sigma[0], "sigma[0]")
    sigma_y = _positive(sigma[1], "sigma[1]")
    x = np.arange(nx, dtype=float) * dx
    y = np.arange(ny, dtype=float) * dy
    xx = x[None, :] - _finite(center[0], "center[0]")
    yy = y[:, None] - _finite(center[1], "center[1]")
    return (
        float(background)
        + float(amplitude)
        * np.exp(-0.5 * (xx / sigma_x) ** 2)
        * np.exp(-0.5 * (yy / sigma_y) ** 2)
    )


def mean_reading_qg(field: np.ndarray, reference: float) -> float:
    """Lectura normalizada de la media de un campo: (f-ref)/(f+ref)."""
    f = np.asarray(field, dtype=float)
    if f.size == 0:
        raise ValueError("field must not be empty.")
    ref = _positive(reference, "reference")
    mean = float(np.mean(f))
    den = mean + ref
    if abs(den) <= 1e-15:
        raise ValueError("mean + reference must be non-zero.")
    return (mean - ref) / den


def speed_reading_qg(speed: float, reference: float) -> float:
    """Lectura normalizada de velocidad: (s-ref)/(s+ref), con s,ref >= 0."""
    s = _nonnegative(speed, "speed")
    ref = _positive(reference, "reference")
    return (s - ref) / (s + ref)


def wind_direction_qga(u: float, v: float) -> float:
    """Dirección hacia la que apunta (u,v), en qga; este=0, norte=250 qga."""
    uu = _finite(u, "u")
    vv = _finite(v, "v")
    if uu == 0.0 and vv == 0.0:
        raise ValueError("wind direction undefined for u = v = 0.")
    angle = math.atan2(vv, uu) % (2.0 * math.pi)
    return float(qga_from_radians(angle))


def error_reading_qg(measured: float, truth: float) -> float:
    """Error simétrico acotado: (measured-truth)/(measured+truth)."""
    m = _finite(measured, "measured")
    t = _finite(truth, "truth")
    den = m + t
    if abs(den) <= 1e-15:
        raise ValueError("measured + truth must be non-zero.")
    return (m - t) / den


def shot_noise_milliqang_atmos(qg_z: float, n_shots: int) -> float:
    """Desviación de disparo de una lectura `qg_Z` en m-qg."""
    qg = _qg_in_range(qg_z, "qg_z")
    n = int(n_shots)
    if n <= 0:
        raise ValueError("n_shots must be positive.")
    return 1000.0 * math.sqrt(max(0.0, 1.0 - qg * qg)) / math.sqrt(n)


def shots_for_resolution_atmos(delta_mqg: float, qg_z: float) -> int:
    """Disparos necesarios para resolver ``delta_mqg`` con una lectura `qg_Z`."""
    delta = _positive(delta_mqg, "delta_mqg")
    qg = _qg_in_range(qg_z, "qg_z")
    denom = 1000.0 * math.sqrt(max(0.0, 1.0 - qg * qg))
    if denom <= 0.0:
        return 1
    return int(math.ceil((denom / delta) ** 2))


def compare_without_qang(
    truth: Dict[str, float], measured: Dict[str, float]
) -> Dict[str, float]:
    """Baseline sin qang: errores en unidades físicas mixtas, sin escala común."""
    out: Dict[str, float] = {}
    for key in ("field_mean", "wind_speed", "wind_dir_rad"):
        if key in truth and key in measured:
            out[f"abs_err_{key}"] = abs(float(measured[key]) - float(truth[key]))
    out["common_scale"] = float("nan")
    out["shot_budget_mqg"] = float("nan")
    return out


def compare_with_qang(
    truth: Dict[str, float],
    measured: Dict[str, float],
    field_ref: float,
    wind_ref: float,
    n_shots: int = 10000,
) -> Dict[str, float]:
    """Con qang: lecturas `qg/m-qg/qga` comunes y presupuesto de disparo."""
    out: Dict[str, float] = {}

    if "field_mean" in truth and "field_mean" in measured:
        out["field_reading_qg"] = mean_reading_qg([measured["field_mean"]], field_ref)
        err = error_reading_qg(measured["field_mean"], truth["field_mean"])
        out["field_error_qg"] = err
        out["field_error_mqg"] = 1000.0 * err

    if "wind_speed" in truth and "wind_speed" in measured:
        out["wind_reading_qg"] = speed_reading_qg(measured["wind_speed"], wind_ref)
        err = error_reading_qg(measured["wind_speed"], truth["wind_speed"])
        out["wind_error_qg"] = err
        out["wind_error_mqg"] = 1000.0 * err

    if "wind_dir_rad" in truth and "wind_dir_rad" in measured:
        truth_rad = float(truth["wind_dir_rad"]) % (2.0 * math.pi)
        meas_rad = float(measured["wind_dir_rad"]) % (2.0 * math.pi)
        delta = (meas_rad - truth_rad + math.pi) % (2.0 * math.pi) - math.pi
        out["wind_dir_error_rad"] = abs(delta)
        out["wind_dir_error_qga"] = abs(qga_from_radians(abs(delta)))
        out["wind_dir_qg_z"] = math.cos(meas_rad)
        out["wind_dir_shot_sigma_mqg"] = shot_noise_milliqang_atmos(
            out["wind_dir_qg_z"], n_shots
        )

    err_keys = ("field_error_mqg", "wind_error_mqg")
    vals = [abs(out[k]) for k in err_keys if k in out]
    out["max_abs_error_mqg"] = max(vals) if vals else float("nan")
    out["n_shots"] = int(n_shots)
    return out
