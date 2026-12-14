"""qang.qmonitor - toy/protocol helpers for monitor measures (sin_verificar).

Funciones mínimas para evidencia numérica reproducible. No calibradas con
trazas reales de dispositivo/control. No promocionan estatus de catálogo.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = ["w1_1d", "latency_mqg", "idle_watch"]


def w1_1d(values_a: Sequence[float], values_b: Sequence[float]) -> float:
    """Distancia Wasserstein-1 1D (empírica) entre dos muestras.

    Definición operativa (toy/verificable): integral de |CDF_a(x)-CDF_b(x)| dx
    sobre la malla unificada. Muestras con pesos uniformes. No sustituye una
    métrica de dominio validada.
    """
    a = np.sort(np.asarray(values_a, dtype=float).ravel())
    b = np.sort(np.asarray(values_b, dtype=float).ravel())
    if a.size == 0 or b.size == 0:
        raise ValueError("w1_1d requires non-empty samples")
    xs = np.sort(np.unique(np.concatenate([a, b])))
    if xs.size == 1:
        return 0.0
    # CDFs constant on (xs[i], xs[i+1]) = P(X <= xs[i])
    cdf_a = np.searchsorted(a, xs[:-1], side="right") / a.size
    cdf_b = np.searchsorted(b, xs[:-1], side="right") / b.size
    dx = np.diff(xs)
    return float(np.sum(np.abs(cdf_a - cdf_b) * dx))


def latency_mqg(latency_ms: float, ref_ms: float, qg_max: float = 1.0) -> dict:
    """Mapeo toy de latencia de control a lectura qg/m-qg (declarado).

    qg = clip(qg_max * (1 - latency/ref), -1, 1). 1=sin latencia, 0=en ref,
    negativo = peor que ref. Sin trazas reales; no calibrado.
    """
    if ref_ms <= 0:
        raise ValueError("ref_ms must be > 0")
    qg = float(np.clip(qg_max * (1.0 - (float(latency_ms) / float(ref_ms))), -1.0, 1.0))
    return {"latency_ms": float(latency_ms), "ref_ms": float(ref_ms), "qg": qg, "m_qg": 1000.0 * qg}


def idle_watch(qg_series: Sequence[float], threshold_mqg: float = 50.0) -> dict:
    """Monitor toy de deriva en idle sobre serie qg.

    Reporta deriva max en m-qg respecto al primer punto y alerta booleana.
    Sin calibración de dispositivo real; umbral declarado por usuario/prereg.
    """
    s = np.asarray(qg_series, dtype=float).ravel()
    if s.size == 0:
        raise ValueError("idle_watch requires non-empty series")
    baseline = float(s[0])
    drift_mqg = (s - baseline) * 1000.0
    max_abs = float(np.max(np.abs(drift_mqg)))
    return {
        "baseline_qg": baseline,
        "drift_mqg_max_abs": max_abs,
        "threshold_mqg": float(threshold_mqg),
        "alert": bool(max_abs > float(threshold_mqg)),
        "n": int(s.size),
    }
