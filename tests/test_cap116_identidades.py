"""Identidades del capítulo 116: lo que se puede demostrar sobre las métricas qg."""
from __future__ import annotations

import numpy as np
import pytest

from qang.causal import csi_qang, geodesic_angle, qang_state
from qang.core import qg_s_from_qg_z

PAULIS = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))


def _vectors(n: int = 200, seed: int = 116) -> np.ndarray:
    """Vectores de Bloch al azar dentro de la bola, lejos del centro."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * rng.uniform(0.2, 1.0, size=(n, 1))


def _rho(r: np.ndarray) -> np.ndarray:
    return 0.5 * (np.eye(2) + sum(x * s for x, s in zip(r, PAULIS)))


def _rotation(seed: int) -> np.ndarray:
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_causal_qg_s_is_linear_entropy():
    for r in _vectors():
        purity = np.trace(_rho(r) @ _rho(r)).real
        assert float(qang_state(*r)["qg_S"]) == pytest.approx(1 - purity)


def test_core_qg_s_is_shannon_entropy_of_z_and_differs_from_causal():
    for r in _vectors(50):
        p = (1 + r[2]) / 2
        shannon = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
        assert qg_s_from_qg_z(r[2]) == pytest.approx(shannon)
    # mismo nombre, otra magnitud: en |+> una vale 1 y la otra 0
    assert qg_s_from_qg_z(0.0) == pytest.approx(1.0)
    assert float(qang_state(1.0, 0.0, 0.0)["qg_S"]) == pytest.approx(0.0)


def test_half_bloch_distance_is_trace_distance():
    v = _vectors()
    for a, b in zip(v[::2], v[1::2]):
        trace = 0.5 * np.abs(np.linalg.eigvalsh(_rho(a) - _rho(b))).sum()
        assert 0.5 * np.linalg.norm(a - b) == pytest.approx(trace)


def test_angle_and_csi_are_invariant_under_common_rotation():
    v = _vectors()
    for k, (a, b) in enumerate(zip(v[::2], v[1::2])):
        o = _rotation(k)
        assert geodesic_angle(o @ a, o @ b) == pytest.approx(geodesic_angle(a, b))
        assert csi_qang(o @ a, o @ b) == pytest.approx(csi_qang(a, b))


def test_csi_limits():
    v = _vectors()
    for k, r in enumerate(v):
        rotated = _rotation(k) @ r
        assert csi_qang(r, rotated) == pytest.approx(1.0, abs=1e-3)  # rotación pura
        assert csi_qang(r, 0.5 * r) == pytest.approx(0.0, abs=1e-3)  # contracción pura
        assert 0.0 <= csi_qang(r, v[k - 1]) <= 1.0
