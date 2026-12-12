"""qang.qsensors -- sensores cuánticos leídos en unidades qg.

Implementa lecturas de magnetómetro NV (vector), gravímetro atómico (fase
inerencial → qg_Z), y corrección de lectura por eco (Appendix C del libro).
Todo es NumPy exacto; no hay afirmación de ventaja de sensor, ni de hardware
real, ni de parámetros orbitales/inerciales inventados.

Dominios "Tierra", "Aire" y "Espacio" del AGENTS.md: sensores terrestres,
aerotransportados y espaciales.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

__all__ = [
    "nv_vector_reading_qg",
    "nv_magnetometer_bias_qg",
    "inertial_phase_to_qg",
    "atomic_gradiometer_reading_qg",
    "readout_affine_invert",
    "echo_invert_readout",
    "shot_noise_sensor_milliqang",
    "kept_fraction_t1_sensor",
]


def _check_qg_z(value: float, name: str) -> float:
    v = float(value)
    if not -1.0 <= v <= 1.0:
        raise ValueError(f"{name} must lie in [-1, 1], got {v}.")
    return v


def _check_nonneg(value: float, name: str) -> float:
    v = float(value)
    if v < 0.0:
        raise ValueError(f"{name} must be non-negative, got {v}.")
    return v


# ------------------------------------------------------------------ NV magnetometer (vector)


def nv_vector_reading_qg(
    qg_x: float, qg_y: float, qg_z: float
) -> Tuple[float, float, float, float]:
    """Lectura vectorial de un sensor NV en unidades qg.

    Devuelve (qg_X, qg_Y, qg_Z, r) con r = sqrt(qg_X^2 + qg_Y^2 + qg_Z^2).
    r <= 1 para estados físicos; r = 1 para puros.
    """
    qg_x = _check_qg_z(qg_x, "qg_x")
    qg_y = _check_qg_z(qg_y, "qg_y")
    qg_z = _check_qg_z(qg_z, "qg_z")
    r = math.sqrt(qg_x * qg_x + qg_y * qg_y + qg_z * qg_z)
    if r > 1.0 + 1e-9:
        raise ValueError(f"qg vector radius r={r:.6f} > 1: unphysical.")
    return qg_x, qg_y, qg_z, r


def nv_magnetometer_bias_qg(
    qg_z_measured: float, qg_z_bias: float
) -> float:
    """Corrige un sesgo de lectura del magnetómetro NV: qg_Z_corregido =
    qg_Z_medido - qg_Z_sesgo."""
    qg_z_measured = _check_qg_z(qg_z_measured, "qg_z_measured")
    qg_z_bias = _check_qg_z(qg_z_bias, "qg_z_bias")
    corrected = qg_z_measured - qg_z_bias
    if not -1.0 <= corrected <= 1.0:
        raise ValueError("Corrected qg_Z outside [-1, 1]; bias too large.")
    return corrected


# ------------------------------------------------------------------ Inertial sensor (atomic interferometer)


def inertial_phase_to_qg(phase_rad: float) -> float:
    """Mapea una fase de interferómetro atómico a qg_Z = cos(phase).

    phase_rad: fase en radianes. Devuelve qg_Z in [-1, 1].
    """
    return float(math.cos(phase_rad))


def atomic_gradiometer_reading_qg(
    g_z_top: float, g_z_bottom: float, g_ref: float
) -> Tuple[float, float]:
    """Lectura de grávimetro atómico en unidades qg.

    g_z_top, g_z_bottom: aceleración gravitacional en cima y fondo (m/s^2).
    g_ref: referencia declarada (no inventada aquí).
    Devuelve (qg_Z_top, qg_Z_bottom) mapeados a [-1, 1] mediante
    qg_Z = (g - g_ref) / (g + g_ref).
    """
    g_z_top = _check_nonneg(g_z_top, "g_z_top")
    g_z_bottom = _check_nonneg(g_z_bottom, "g_z_bottom")
    g_ref = _check_nonneg(g_ref, "g_ref")
    if g_ref <= 0.0:
        raise ValueError("g_ref must be > 0.")
    qg_top = (g_z_top - g_ref) / (g_z_top + g_ref)
    qg_bottom = (g_z_bottom - g_ref) / (g_z_bottom + g_ref)
    return float(qg_top), float(qg_bottom)


# ------------------------------------------------------------------ Readout correction (echo / affine)


def readout_affine_invert(m_raw: float, e01: float, e10: float) -> float:
    """Invierte la lectura afín asimétrica de readout.

    m_raw = (1 - e01 - e10) * m_true + 1000 * (e10 - e01).
    Devuelve m_true = (m_raw - 1000*(e10-e01)) / (1 - e01 - e10).
    """
    e01 = _check_probability(e01, "e01")
    e10 = _check_probability(e10, "e10")
    denom = 1.0 - e01 - e10
    if abs(denom) < 1e-12:
        raise ValueError("Readout contrast 1 - e01 - e10 is zero; cannot invert.")
    m_true = (m_raw - 1000.0 * (e10 - e01)) / denom
    m_true = max(-1000.0, min(1000.0, m_true))
    return m_true


def echo_invert_readout(m_obs: float, e01: float, e10: float) -> float:
    """Alias de readout_affine_invert para coherencia con Appendix C del libro."""
    return readout_affine_invert(m_obs, e01, e10)


def _check_probability(p: float, name: str) -> float:
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {p}.")
    return p


# ------------------------------------------------------------------ Shot noise and T1 kept fraction


def shot_noise_sensor_milliqang(qg_z: float, n_shots: int) -> float:
    """Ruido de disparo de una lectura sensor: sigma_m = 1000 sin(theta)/sqrt(N)."""
    qg_z = _check_qg_z(qg_z, "qg_z")
    n_shots = int(n_shots)
    if n_shots <= 0:
        raise ValueError("n_shots must be positive.")
    return 1000.0 * math.sqrt(1.0 - qg_z * qg_z) / math.sqrt(n_shots)


def kept_fraction_t1_sensor(gamma: float, k: int, d: int) -> float:
    """Fracción de disparos mantenidos bajo relajación T1 en un sensor.

    K ≈ (1 - gamma)^(k * d) (aproximación del libro, Cap. 24).
    gamma: probabilidad de decaimiento por sub-capa.
    k: peso del sector.
    d: profundidad del circuito.
    """
    gamma = _check_probability(gamma, "gamma")
    k = int(k)
    d = int(d)
    if k < 0 or d < 0:
        raise ValueError("k and d must be non-negative.")
    return float((1.0 - gamma) ** (k * d))
