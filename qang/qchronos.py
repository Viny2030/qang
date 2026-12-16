"""qang.qchronos -- metrología temporal y evolución leídas en unidades qg.

Módulo de **simulación física estándar** (NumPy exacto, sin SDK). Implementa la
lectura Ramsey $qg_Z = C\\cos\\varphi$ con $C=e^{-T/T_2}$, la información de
Fisher en el punto de operación, el presupuesto de disparos en `qga`, la
evolución en tiempo imaginario de un qubit y la trayectoria varQTE con el
mismo integrador que `qang.qdynamics.varqte_ry_mclachlan`.

No modela relojes reales, no usa datos de relojes atómicos, no afirma ventaja
cuántica ni resultado de hardware. `m-qg` es $10^3 qg_Z$, no metros ni
segundos; `qga` es la unidad angular (1000 qga por vuelta). Las curvas
temporales cerradas de `qang.qtimeloop` son **modelado teórico exploratorio**
y no forman parte de este módulo.
"""
from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np

QGA_PER_TURN = 1000.0
RAD_PER_QGA = 2.0 * math.pi / QGA_PER_TURN

__all__ = [
    "QGA_PER_TURN",
    "RAD_PER_QGA",
    "phase_qga",
    "contrast_ramsey",
    "ramsey_qg_z",
    "phase_from_qg_z",
    "fisher_phase_per_shot",
    "fisher_omega_per_shot",
    "shot_sigma_qga",
    "shots_for_phase_qga",
    "ramsey_trajectory",
    "imaginary_time_qz",
    "varqte_ry_trajectory",
    "clock_redshift_qga",
    "error_mqg",
    "compare_without_qang",
    "compare_with_qang",
]


def _finite(value: float, name: str) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v}.")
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


def phase_qga(phi_rad: float) -> float:
    """Fase en qga: 1000 qga por vuelta (ángulo, no probabilidad)."""
    return _finite(phi_rad, "phi_rad") * QGA_PER_TURN / (2.0 * math.pi)


def contrast_ramsey(T: float, T2: float) -> float:
    """Contraste de Ramsey bajo desfase markoviano: C = exp(-T/T2)."""
    T = _nonnegative(T, "T")
    T2 = _positive(T2, "T2")
    return math.exp(-T / T2)


def ramsey_qg_z(omega: float, T: float, T2: float, phi0: float = 0.0) -> float:
    """Lectura Ramsey: qg_Z = C cos(omega T + phi0), C = exp(-T/T2)."""
    omega = _finite(omega, "omega")
    T = _nonnegative(T, "T")
    C = contrast_ramsey(T, T2)
    phi0 = _finite(phi0, "phi0")
    return C * math.cos(omega * T + phi0)


def phase_from_qg_z(qg_z: float, contrast: float) -> float:
    """Fase en qga reconstruida desde qg_Z y el contraste conocido."""
    q = _finite(qg_z, "qg_z")
    C = _positive(contrast, "contrast")
    if C > 1.0 or abs(q) > C:
        raise ValueError("contrast must be <= 1 and |qg_z| <= contrast.")
    return phase_qga(math.acos(max(-1.0, min(1.0, q / C))))


def fisher_phase_per_shot(qg_z: float, contrast: float) -> float:
    """I_F(phi) por disparo en el punto de operación, escrita en qg_Z.

    I_F = (C² - qg_Z²)/(1 - qg_Z²) = C² sin²(phi)/(1 - C² cos²(phi)).
    """
    q = _finite(qg_z, "qg_z")
    C = _positive(contrast, "contrast")
    if C > 1.0 or abs(q) > C:
        raise ValueError("contrast must be <= 1 and |qg_z| <= contrast.")
    den = 1.0 - q * q
    if den <= 0.0:
        raise ValueError("|qg_z| must be < 1 for finite Fisher information.")
    return (C * C - q * q) / den


def fisher_omega_per_shot(T: float, qg_z: float, contrast: float) -> float:
    """I_F(omega) por disparo = T² I_F(phi)."""
    return _nonnegative(T, "T") ** 2 * fisher_phase_per_shot(qg_z, contrast)


def shot_sigma_qga(qg_z: float, contrast: float, n_shots: int) -> float:
    """Desviación de la fase en qga tras N disparos: 1/(2π) / sqrt(I_F N)."""
    n = int(n_shots)
    if n <= 0:
        raise ValueError("n_shots must be positive.")
    info = fisher_phase_per_shot(qg_z, contrast)
    if info <= 0.0:
        raise ValueError("Fisher information is zero at the pole; no phase resolution.")
    return QGA_PER_TURN / (2.0 * math.pi * math.sqrt(info * n))


def shots_for_phase_qga(delta_qga: float, qg_z: float, contrast: float) -> int:
    """Disparos para resolver delta_qga en el punto de operación dado."""
    delta = _positive(delta_qga, "delta_qga")
    info = fisher_phase_per_shot(qg_z, contrast)
    if info <= 0.0:
        return int(10 ** 18)
    return int(math.ceil((QGA_PER_TURN / (2.0 * math.pi * delta)) ** 2 / info))


def ramsey_trajectory(omega: float, T2: float, times: Sequence[float]) -> np.ndarray:
    """Lectura qg_Z(t) en una lista de tiempos de evolución."""
    arr = np.asarray(times, dtype=float).reshape(-1)
    if not np.isfinite(arr).all():
        raise ValueError("times must be finite.")
    return np.array([ramsey_qg_z(omega, float(t), T2) for t in arr], dtype=float)


def imaginary_time_qz(omega: float, tau: float) -> float:
    """qg_Z(tau) = -tanh(omega tau) para H = omega Z/2 desde |+>.

    Igual que `qang.qdynamics.imaginary_time_qz_exact` (exacto, solución analítica).
    """
    return -math.tanh(_finite(omega, "omega") * _nonnegative(tau, "tau"))


def varqte_ry_trajectory(omega: float, tau_max: float, steps: int) -> np.ndarray:
    """Trayectoria varQTE (McLachlan, RY, Euler) en qg_Z.

    Reproduce `qang.qdynamics.varqte_ry_mclachlan`: theta_{k+1} = theta_k +
    dtau * omega * sin(theta_k), qg_Z_k = cos(theta_k), theta_0 = pi/2.
    """
    omega = _finite(omega, "omega")
    tau_max = _nonnegative(tau_max, "tau_max")
    n = int(steps)
    if n <= 0:
        raise ValueError("steps must be positive.")
    dtau = tau_max / n
    th = math.pi / 2.0
    out = []
    for _ in range(n):
        th = th + dtau * omega * math.sin(th)  # C/g con C = omega sin(th)/4, g = 1/4
        out.append(math.cos(th))
    return np.asarray(out, dtype=float)


def clock_redshift_qga(
    omega: float,
    T: float,
    dh: float,
    g: float = 9.80665,
    c: float = 299792458.0,
) -> float:
    """Fase diferencial de dos relojes separados dh, en qga (campo débil).

    Delta phi = omega T g dh / c² [rad], igual que
    `qang.qmetro.clock_redshift_phase`.
    """
    omega = _finite(omega, "omega")
    T = _nonnegative(T, "T")
    dh = _finite(dh, "dh")
    g = _finite(g, "g")
    c = _positive(c, "c")
    return phase_qga(omega * T * g * dh / c ** 2)


def error_mqg(measured_qg_z: float, truth_qg_z: float) -> float:
    """Diferencia de dos lecturas qg_Z expresada en m-qg (misma escala)."""
    return 1000.0 * (_finite(measured_qg_z, "measured_qg_z") - _finite(truth_qg_z, "truth_qg_z"))


def compare_without_qang(truth: Dict[str, float], measured: Dict[str, float]) -> Dict[str, float]:
    """Línea base sin qang: errores en unidades físicas separadas, sin escala común."""
    out: Dict[str, float] = {}
    for key in ("phase_rad", "imag_time_qz"):
        if key in truth and key in measured:
            out[f"abs_err_{key}"] = abs(float(measured[key]) - float(truth[key]))
    out["common_scale"] = float("nan")
    out["shot_budget_qga"] = float("nan")
    return out


def compare_with_qang(
    truth: Dict[str, float],
    measured: Dict[str, float],
    contrast: float,
    n_shots: int = 10000,
) -> Dict[str, float]:
    """Con qang: fases en qga y lecturas en m-qg, con presupuesto de disparo."""
    C = _positive(contrast, "contrast")
    n = int(n_shots)
    if n <= 0:
        raise ValueError("n_shots must be positive.")
    out: Dict[str, float] = {}
    if "phase_rad" in truth and "phase_rad" in measured:
        out["phase_error_qga"] = phase_qga(float(measured["phase_rad"]) - float(truth["phase_rad"]))
    if "qg_z" in truth and "qg_z" in measured:
        q_meas = float(measured["qg_z"])
        out["qg_z_reading_mqg"] = 1000.0 * q_meas
        out["qg_z_error_mqg"] = error_mqg(q_meas, float(truth["qg_z"]))
    if "imag_time_qz" in truth and "imag_time_qz" in measured:
        out["imag_time_error_mqg"] = error_mqg(
            float(measured["imag_time_qz"]), float(truth["imag_time_qz"])
        )
    q_for_info = float(measured.get("qg_z", 0.0))
    info = fisher_phase_per_shot(q_for_info, C)
    out["fisher_phase_per_shot"] = info
    out["shot_sigma_qga"] = shot_sigma_qga(q_for_info, C, n)
    mqg = [abs(out[k]) for k in ("qg_z_error_mqg", "imag_time_error_mqg") if k in out]
    qga = [abs(out[k]) for k in ("phase_error_qga",) if k in out]
    out["max_abs_error_mqg"] = max(mqg) if mqg else float("nan")
    out["max_abs_error_qga"] = max(qga) if qga else float("nan")
    out["n_shots"] = n
    return out
