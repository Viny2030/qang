"""qang/qtelemetry.py — Auditoría exploratoria de deriva en telemetría industrial en espacio qang."""
from __future__ import annotations

import numpy as np


def telemetry_to_angles(series: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Mapea una serie de telemetría normalizada a ángulos theta in [0, pi]."""
    s = np.asarray(series, dtype=float)
    if s.size == 0:
        return np.empty(0, dtype=float)
    denom = max(float(np.max(np.abs(s))) * scale, 1e-12)
    clipped = np.clip(s / denom, -1.0, 1.0)
    return np.arccos(-clipped)


def angular_drift_score(baseline: np.ndarray, current: np.ndarray) -> float:
    """Distancia angular media entre una ventana base y una ventana actual."""
    th_base = telemetry_to_angles(baseline)
    th_curr = telemetry_to_angles(current)
    n = min(len(th_base), len(th_curr))
    if n == 0:
        return 0.0
    return float(np.mean(np.abs(th_curr[:n] - th_base[:n])))


def symmetry_residual(window: np.ndarray, order: int = 2) -> float:
    """Residuo de simetría de orden `order` (paridad temporal) en la ventana."""
    w = np.asarray(window, dtype=float)
    if len(w) < 2:
        return 0.0
    rev = w[::-1]
    parity = 0.5 * (w + rev) if order % 2 == 0 else 0.5 * (w - rev)
    residual = w - parity
    return float(np.linalg.norm(residual) / max(float(np.linalg.norm(w)), 1e-12))
