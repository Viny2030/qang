"""qang.qocean -- hidrodinámica costera simplificada leída en unidades qg.

Módulo de **simulación física estándar** (NumPy exacto, sin SDK). Implementa
las ecuaciones lineales de agua somera en un transecto costero 1D con
batimetría declarada por el llamante, y lee observables (nivel en un mareógrafo,
celeridad y fase de una componente lineal) en `qg_Z`, `m-qg` y `qga`.

**No añade nueva física oceánica**, no asimila datos, no pronostica mareas reales
y no afirma hardware. `m-qg` no es metro, m/s ni rad; `qga` es una unidad
angular (1000 qga = 2*pi rad).
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

from .qga import qga_from_radians

__all__ = [
    "G_STANDARD",
    "celerity_m_s",
    "cfl_shallow_water",
    "linear_depth",
    "gaussian_surface",
    "shallow_water_step",
    "eta_reading_qg",
    "celerity_reading_qg",
    "phase_qga",
    "error_reading_qg",
    "shot_noise_milliqang_ocean",
    "shots_for_resolution_ocean",
    "compare_without_qang",
    "compare_with_qang",
]

G_STANDARD = 9.81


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


def celerity_m_s(depth_m: float, g: float = G_STANDARD) -> float:
    """Celeridad de onda somera lineal: c = sqrt(g h) [m/s]."""
    h = _positive(depth_m, "depth_m")
    gv = _positive(g, "g")
    return math.sqrt(gv * h)


def cfl_shallow_water(
    depth: np.ndarray, dt: float, dx: float, g: float = G_STANDARD
) -> float:
    """Número de Courant c_max*dt/dx de la malla costera."""
    h = np.asarray(depth, dtype=float)
    if h.size == 0:
        raise ValueError("depth must not be empty.")
    if not np.isfinite(h).all() or (h <= 0.0).any():
        raise ValueError("depth must be finite and positive.")
    dt = _nonnegative(dt, "dt")
    dx = _positive(dx, "dx")
    gv = _positive(g, "g")
    return float(math.sqrt(gv * float(np.max(h))) * dt / dx)


def linear_depth(
    nx: int, depth_shore_m: float, depth_offshore_m: float
) -> np.ndarray:
    """Batimetría lineal en un transecto: costa en x=0, mar abierta al final."""
    nx = int(nx)
    if nx < 3:
        raise ValueError("nx must be at least 3.")
    h0 = _positive(depth_shore_m, "depth_shore_m")
    h1 = _positive(depth_offshore_m, "depth_offshore_m")
    if h1 < h0:
        raise ValueError("depth_offshore_m must be >= depth_shore_m.")
    return np.linspace(h0, h1, nx)


def gaussian_surface(
    nx: int,
    amplitude_m: float,
    center_m: float,
    sigma_m: float,
    dx: float,
    background_m: float = 0.0,
) -> np.ndarray:
    """Perturbación Gaussiana inicial del nivel del mar; parámetros del llamante."""
    nx = int(nx)
    if nx < 3:
        raise ValueError("nx must be at least 3.")
    amplitude = _finite(amplitude_m, "amplitude_m")
    center = _finite(center_m, "center_m")
    sigma = _positive(sigma_m, "sigma_m")
    dx = _positive(dx, "dx")
    x = np.arange(nx, dtype=float) * dx
    return (
        _finite(background_m, "background_m")
        + amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)
    )


def shallow_water_step(
    eta: np.ndarray,
    u: np.ndarray,
    depth: np.ndarray,
    dt: float,
    dx: float,
    g: float = G_STANDARD,
) -> Tuple[np.ndarray, np.ndarray]:
    """Un paso de agua somera lineal en rejilla escalonada 1D.

    ``eta`` y ``depth`` viven en centros de celda (``nx``); ``u`` vive en caras
    (``nx+1``) y sus extremos se fijan a cero (pared reflectante). Se usa
    continuidad lineal con profundidad de cara promediada y Momentum sin
    fricción: ``d(eta)/dt = -d(h u)/dx``, ``d(u)/dt = -g d(eta)/dx``.

    El llamante debe verificar CFL; no hay estabilizador implícito.
    """
    eta_arr = np.asarray(eta, dtype=float)
    u_arr = np.asarray(u, dtype=float)
    h = np.asarray(depth, dtype=float)
    if eta_arr.ndim != 1 or u_arr.ndim != 1 or h.ndim != 1:
        raise ValueError("eta, u and depth must be 1-D arrays.")
    if u_arr.shape != (eta_arr.size + 1,) or h.shape != eta_arr.shape:
        raise ValueError("eta and depth need nx cells; u needs nx+1 faces.")
    if not (np.isfinite(eta_arr).all() and np.isfinite(u_arr).all() and np.isfinite(h).all()):
        raise ValueError("eta, u and depth must be finite.")
    if (h <= 0.0).any():
        raise ValueError("depth must be positive everywhere.")
    dt = _nonnegative(dt, "dt")
    dx = _positive(dx, "dx")
    gv = _positive(g, "g")

    h_face = np.empty(u_arr.shape, dtype=float)
    h_face[1:-1] = 0.5 * (h[:-1] + h[1:])
    h_face[0], h_face[-1] = h[0], h[-1]

    u_new = u_arr.copy()
    u_new[1:-1] = u_arr[1:-1] - gv * dt * (eta_arr[1:] - eta_arr[:-1]) / dx
    u_new[0] = 0.0
    u_new[-1] = 0.0
    flux = h_face * u_new
    eta_new = eta_arr - dt * (flux[1:] - flux[:-1]) / dx
    return eta_new, u_new


def eta_reading_qg(eta_m: float, reference_m: float) -> float:
    """Lectura normalizada del nivel: qg_Z = (eta-ref)/(eta+ref)."""
    eta = _finite(eta_m, "eta_m")
    ref = _positive(reference_m, "reference_m")
    den = eta + ref
    if abs(den) <= 1e-15:
        raise ValueError("eta + reference must be non-zero.")
    return (eta - ref) / den


def celerity_reading_qg(speed_m_s: float, reference_m_s: float) -> float:
    """Lectura normalizada de celeridad: (c-ref)/(c+ref), con c,ref >= 0."""
    c = _nonnegative(speed_m_s, "speed_m_s")
    ref = _positive(reference_m_s, "reference_m_s")
    return (c - ref) / (c + ref)


def phase_qga(phase_rad: float) -> float:
    """Fase en qga; 1000 qga = 2*pi rad."""
    phase = _finite(phase_rad, "phase_rad")
    return float(qga_from_radians(phase % (2.0 * math.pi)))


def error_reading_qg(measured: float, truth: float) -> float:
    """Error simétrico acotado: (measured-truth)/(measured+truth)."""
    m = _finite(measured, "measured")
    t = _finite(truth, "truth")
    den = m + t
    if abs(den) <= 1e-15:
        raise ValueError("measured + truth must be non-zero.")
    return (m - t) / den


def shot_noise_milliqang_ocean(qg_z: float, n_shots: int) -> float:
    """Desviación de disparo de una lectura `qg_Z` en m-qg."""
    qg = _qg_in_range(qg_z, "qg_z")
    n = int(n_shots)
    if n <= 0:
        raise ValueError("n_shots must be positive.")
    return 1000.0 * math.sqrt(max(0.0, 1.0 - qg * qg)) / math.sqrt(n)


def shots_for_resolution_ocean(delta_mqg: float, qg_z: float) -> int:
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
    for key in ("eta_gauge_m", "celerity_m_s", "arrival_phase_rad"):
        if key in truth and key in measured:
            out[f"abs_err_{key}"] = abs(float(measured[key]) - float(truth[key]))
    out["common_scale"] = float("nan")
    out["shot_budget_mqg"] = float("nan")
    return out


def compare_with_qang(
    truth: Dict[str, float],
    measured: Dict[str, float],
    eta_ref_m: float = 1.0,
    celerity_ref_m_s: float = 10.0,
    n_shots: int = 10000,
) -> Dict[str, float]:
    """Con qang: lecturas `qg/m-qg/qga` comunes y presupuesto de disparo."""
    out: Dict[str, float] = {}

    if "eta_gauge_m" in truth and "eta_gauge_m" in measured:
        out["eta_reading_qg"] = eta_reading_qg(measured["eta_gauge_m"], eta_ref_m)
        err = error_reading_qg(measured["eta_gauge_m"], truth["eta_gauge_m"])
        out["eta_error_qg"] = err
        out["eta_error_mqg"] = 1000.0 * err

    if "celerity_m_s" in truth and "celerity_m_s" in measured:
        out["celerity_reading_qg"] = celerity_reading_qg(
            measured["celerity_m_s"], celerity_ref_m_s
        )
        err = error_reading_qg(measured["celerity_m_s"], truth["celerity_m_s"])
        out["celerity_error_qg"] = err
        out["celerity_error_mqg"] = 1000.0 * err

    if "arrival_phase_rad" in truth and "arrival_phase_rad" in measured:
        truth_rad = float(truth["arrival_phase_rad"]) % (2.0 * math.pi)
        meas_rad = float(measured["arrival_phase_rad"]) % (2.0 * math.pi)
        delta = (meas_rad - truth_rad + math.pi) % (2.0 * math.pi) - math.pi
        out["phase_error_rad"] = abs(delta)
        out["phase_error_qga"] = abs(qga_from_radians(abs(delta)))
        out["phase_qg_z"] = math.cos(meas_rad)
        out["phase_shot_sigma_mqg"] = shot_noise_milliqang_ocean(
            out["phase_qg_z"], n_shots
        )

    err_keys = ("eta_error_mqg", "celerity_error_mqg")
    vals = [abs(out[k]) for k in err_keys if k in out]
    out["max_abs_error_mqg"] = max(vals) if vals else float("nan")
    out["n_shots"] = int(n_shots)
    return out
