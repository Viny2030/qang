"""qang/qu3g.py - Universal single-qubit gate U3 written in qg_Z, with an independent baseline.

Two parametrizations of the same unitary are compared here:

    sin qang (baseline):  theta = arccos(q),  c = cos(theta/2),  s = sin(theta/2)
    con qang (qg):        c = sqrt((1+q)/2),  s = sqrt((1-q)/2)

The matrix is Qiskit's U(theta, phi, lam). The qg form uses no trigonometry in q and its transition matrix is
rational in q. The gate acts on the m-qg reading as m_out = q * m_in exactly; this is an algebraic identity,
not a quantum-channel advantage or a hardware result.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np

from . import algebra
from .core import MILLIQANG_PER_QANG

__all__ = [
    "u3_from_qg",
    "u3_from_theta",
    "unitary_gap",
    "u3_parametrization_gap",
    "u3_algebra_gap",
    "population_after_u3",
    "milliqang_after_u3",
    "standard_gate_parameters",
    "check_standard_gates",
    "sweep_u3_gap",
]


def _check_q(q: float) -> float:
    value = float(q)
    if not -1.0 <= value <= 1.0:
        raise ValueError(f"q = qg_Z must lie in [-1, 1], got {value}.")
    return value


def u3_from_qg(q: float, phi: float = 0.0, lam: float = 0.0) -> np.ndarray:
    """U3(q, phi, lam) with half-angle amplitudes algebraic in q = qg_Z."""
    q = _check_q(q)
    c, s = math.sqrt((1.0 + q) / 2.0), math.sqrt((1.0 - q) / 2.0)
    return np.array(
        [[c, -np.exp(1j * lam) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]],
        dtype=complex,
    )


def u3_from_theta(theta: float, phi: float = 0.0, lam: float = 0.0) -> np.ndarray:
    """Baseline U(theta, phi, lam) built from trigonometric half angles."""
    if not 0.0 <= float(theta) <= math.pi:
        raise ValueError(f"theta must lie in [0, pi], got {theta}.")
    c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
    return np.array(
        [[c, -np.exp(1j * lam) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]],
        dtype=complex,
    )


def unitary_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Maximal element-wise absolute difference of two matrices."""
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def u3_parametrization_gap(q: float, phi: float = 0.0, lam: float = 0.0) -> float:
    """Floating-point gap between the qg form and the theta-trigonometric baseline."""
    return unitary_gap(u3_from_qg(q, phi, lam), u3_from_theta(math.acos(_check_q(q)), phi, lam))


def u3_algebra_gap(q: float, phi: float = 0.0, lam: float = 0.0) -> float:
    """Cross-check against the independent qang.algebra.u3_qang implementation."""
    return unitary_gap(u3_from_qg(q, phi, lam), algebra.u3_qang(q, phi, lam))


def population_after_u3(q: float, p_in: float) -> float:
    """p_out = p_in (1+q)/2 + (1-p_in)(1-q)/2; phases do not enter populations."""
    q = _check_q(q)
    p = float(p_in)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p_in must lie in [0, 1], got {p_in}.")
    return p * (1.0 + q) / 2.0 + (1.0 - p) * (1.0 - q) / 2.0


def milliqang_after_u3(q: float, m_in: float) -> float:
    """Exact gate action on the reading: m_out = q * m_in (m_in in m-qg)."""
    q = _check_q(q)
    m = float(m_in)
    if not -MILLIQANG_PER_QANG <= m <= MILLIQANG_PER_QANG:
        raise ValueError(f"m_in must lie in [-1000, 1000] m-qg, got {m_in}.")
    p_in = m / (2.0 * MILLIQANG_PER_QANG) + 0.5
    return MILLIQANG_PER_QANG * (2.0 * population_after_u3(q, p_in) - 1.0)


def standard_gate_parameters() -> dict[str, tuple[float, float, float]]:
    """(q, phi, lam) points of the standard gates I, X, Z, H."""
    return {"I": (1.0, 0.0, 0.0), "X": (-1.0, 0.0, math.pi), "Z": (1.0, 0.0, math.pi), "H": (0.0, 0.0, math.pi)}


def check_standard_gates() -> dict[str, float]:
    """Maximal gap of each U3_qg point against an independently written standard matrix."""
    targets = {
        "I": np.eye(2, dtype=complex),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Z": np.diag([1, -1]).astype(complex),
        "H": np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2),
    }
    gaps: dict[str, float] = {}
    for name, (q, phi, lam) in standard_gate_parameters().items():
        gaps[name] = unitary_gap(u3_from_qg(q, phi, lam), targets[name])
    return gaps


def _summary(values: Iterable[float]) -> dict[str, float]:
    data = list(values)
    mean = math.fsum(data) / len(data)
    var = math.fsum((v - mean) ** 2 for v in data) / len(data)
    return {"mean": mean, "std": math.sqrt(var), "var": var, "max": max(data)}


def sweep_u3_gap(qs: Iterable[float], phis: Iterable[float], lams: Iterable[float]) -> dict[str, float]:
    """Deterministic summary of the qg-vs-trig and qg-vs-algebra gaps over a grid."""
    qs = list(qs)
    phis = list(phis)
    lams = list(lams)
    gaps = [u3_parametrization_gap(q, phi, lam) for q in qs for phi in phis for lam in lams]
    algebra_gaps = [u3_algebra_gap(q, phi, lam) for q in qs for phi in phis for lam in lams]
    out = {f"parametrization_{k}": v for k, v in _summary(gaps).items()}
    out.update({f"algebra_{k}": v for k, v in _summary(algebra_gaps).items()})
    out["grid_size"] = float(len(gaps))
    return out
