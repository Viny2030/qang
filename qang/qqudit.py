"""qang/qqudit.py - Qudit Cartan readings in milli-qang, with an explicit population baseline.

A d-level qudit has d-1 diagonal generalized Gell-Mann generators (the Cartan subalgebra of su(d)). Their
expectations c_k are linear in the Z-basis populations p and determine them: p = 1/d + (1/2) sum_k c_k lambda_k.
The qang reading of each generator is m_k = 1000 c_k in m-qg. This is a change of coordinates: the d populations
(d-1 degrees of freedom after normalization) and the d-1 readings carry the same information. No advantage,
no hardware and no new physics are claimed here.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from . import algebra
from .core import MILLIQANG_PER_QANG

__all__ = [
    "cartan_milliqang",
    "populations_from_milliqang",
    "cartan_roundtrip_gap",
    "cartan_orthogonality_gap",
    "qubit_limit",
    "leakage_readings",
    "qudit_readings",
    "sweep_cartan_roundtrip",
]


def _probs(probs: Sequence[float]) -> np.ndarray:
    p = np.asarray(probs, dtype=float)
    if p.ndim != 1 or p.size < 2:
        raise ValueError("probs must be a 1-D vector with d >= 2 entries.")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("populations must lie in [0, 1].")
    if not np.isclose(p.sum(), 1.0, atol=1e-12):
        raise ValueError(f"populations must sum to 1, got {p.sum()}.")
    return p


def cartan_milliqang(probs: Sequence[float]) -> np.ndarray:
    """m_k = 1000 <lambda_k>, k = 1 .. d-1, in m-qg."""
    return MILLIQANG_PER_QANG * algebra.cartan_values(_probs(probs))


def populations_from_milliqang(readings: Sequence[float]) -> np.ndarray:
    """Inverse: p = 1/d + (1/2) sum_k (m_k/1000) diag(lambda_k)."""
    m = np.asarray(readings, dtype=float)
    if m.ndim != 1 or m.size < 1:
        raise ValueError("readings must be a non-empty 1-D vector.")
    return algebra.populations_from_cartan(m / MILLIQANG_PER_QANG)


def cartan_roundtrip_gap(probs: Sequence[float]) -> float:
    """Maximal reconstruction error p -> m-qg -> p."""
    p = _probs(probs)
    return float(np.max(np.abs(populations_from_milliqang(cartan_milliqang(p)) - p)))


def cartan_orthogonality_gap(d: int) -> float:
    """Deviation of G G^T from 2 I (normalization of the diagonal Gell-Mann matrices)."""
    g = algebra.cartan_generators(d)
    return float(np.max(np.abs(g @ g.T - 2.0 * np.eye(d - 1))))


def qubit_limit(probs: Sequence[float]) -> dict[str, float]:
    """For d = 2 the single Cartan reading is exactly qg_Z and 1000 qg_Z in m-qg."""
    p = _probs(probs)
    if p.size != 2:
        raise ValueError("qubit_limit needs exactly two populations.")
    c = float(algebra.cartan_values(p)[0])
    return {"qg_z": c, "m_mqg": MILLIQANG_PER_QANG * c, "p0": float(p[0]), "gap": cartan_roundtrip_gap(p)}


def leakage_readings(p0: float, p1: float, p2: float) -> dict[str, object]:
    """Qutrit leakage example: populations (p0, p1, p2) and the two Cartan m-qg readings."""
    p = _probs([p0, p1, p2])
    m = cartan_milliqang(p)
    return {
        "p": p,
        "m1_mqg": float(m[0]),
        "m2_mqg": float(m[1]),
        "p_reconstructed": populations_from_milliqang(m),
        "roundtrip_gap": cartan_roundtrip_gap(p),
    }


def qudit_readings(probs: Sequence[float]) -> dict[str, object]:
    """Deterministic without-qang vs. with-qang contrast for one population vector."""
    p = _probs(probs)
    m = cartan_milliqang(p)
    p_back = populations_from_milliqang(m)
    return {
        "d": int(p.size),
        "sin_qang_p": p,
        "con_qang_m_mqg": m,
        "con_qang_p": p_back,
        "sin_dof": int(p.size - 1),
        "con_dof": int(m.size),
        "roundtrip_gap": float(np.max(np.abs(p_back - p))),
        "trace_gap": float(abs(float(p_back.sum()) - 1.0)),
    }


def _simplex_points(d: int) -> list[np.ndarray]:
    """Deterministic population families: one pure state, one uniform, one skewed, one near-pure."""
    pure = np.zeros(d)
    pure[0] = 1.0
    uniform = np.full(d, 1.0 / d)
    skewed = np.arange(d, 0, -1, dtype=float)
    skewed /= skewed.sum()
    near_pure = np.full(d, 0.01 / (d - 1))
    near_pure[0] = 0.99
    return [pure, uniform, skewed, near_pure]


def sweep_cartan_roundtrip(dims: Iterable[int]) -> dict[str, float]:
    """Summary of round-trip gaps over deterministic simplex families for each dimension."""
    gaps: list[float] = []
    orth: list[float] = []
    for d in dims:
        if int(d) < 2:
            raise ValueError("d >= 2")
        gaps.extend(cartan_roundtrip_gap(p) for p in _simplex_points(int(d)))
        orth.append(cartan_orthogonality_gap(int(d)))
    mean = float(np.mean(gaps))
    var = float(np.mean((np.asarray(gaps) - mean) ** 2))
    return {
        "points": float(len(gaps)),
        "gap_mean": mean,
        "gap_std": float(np.sqrt(var)),
        "gap_var": var,
        "gap_max": float(max(gaps)),
        "orth_max": float(max(orth)),
    }
