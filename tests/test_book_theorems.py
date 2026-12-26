"""Demostración numérica de los enunciados corregidos del libro (caps. 18, 25, 27, 33, ap. F)."""
from __future__ import annotations

import numpy as np
import pytest

from qang.qecho import sector_readout_error_order
from qang.qlimits import rbs

X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1.0, -1.0]).astype(complex)


def _expm_h(H: np.ndarray, t: complex) -> np.ndarray:
    """exp(-i H t) de una matriz hermítica (t imaginario da exp(-H tau))."""
    w, v = np.linalg.eigh(H)
    return (v * np.exp(-1j * w * t)) @ v.conj().T


@pytest.mark.parametrize("omega,tau", [(1.0, 2.0), (0.7, -1.3), (2.0, 0.0)])
def test_t3_tanh_is_imaginary_time(omega: float, tau: float) -> None:
    plus = np.array([1, 1]) / np.sqrt(2)
    H = omega * Z / 2
    imag = _expm_h(H, -1j * tau) @ plus
    imag /= np.linalg.norm(imag)
    real = _expm_h(H, tau) @ plus
    assert np.vdot(imag, Z @ imag).real == pytest.approx(-np.tanh(omega * tau), abs=1e-12)
    assert np.vdot(real, Z @ real).real == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("t_fs,exact,rbs_only", [(10, 0.0269, 0.0270), (100, 0.5624, 0.9934)])
def test_t4_transfer_needs_the_detuning(t_fs: float, exact: float, rbs_only: float) -> None:
    k = 1.8836516e-4  # rad/fs por cm^-1
    e1, e2, J = 410 * k, 530 * k, -87.7 * k
    delta, big = e2 - e1, np.hypot(e2 - e1, 2 * J)
    p = abs(_expm_h(np.array([[e1, J], [J, e2]]), t_fs)[1, 0]) ** 2
    assert p == pytest.approx(4 * J**2 / big**2 * np.sin(big * t_fs / 2) ** 2, abs=1e-12)
    assert p == pytest.approx(exact, abs=5e-5)
    assert np.sin(J * t_fs) ** 2 == pytest.approx(rbs_only, abs=5e-5)
    assert 4 * J**2 / big**2 == pytest.approx(0.681, abs=5e-4)
    assert delta != 0


def test_xy_link_is_rbs_up_to_a_fixed_gauge() -> None:
    theta = 0.83
    gauge = np.diag([1, 1j])
    xy = gauge.conj().T @ _expm_h(X, theta) @ gauge
    block = rbs(theta)[1:3, 1:3]
    assert np.allclose(xy, block) or np.allclose(xy, block.T)


@pytest.mark.parametrize("n,worst", [(4, 0.0039), (7, 0.0078), (64, 0.0758)])
def test_sector_filter_worst_case_grows_with_n(n: int, worst: float) -> None:
    e01, e10 = 0.02, 0.06
    r = e01 * e10 / ((1 - e01) * (1 - e10))
    bound = (n - 1) * r / (1 + (n - 1) * r)
    delta = np.zeros(n)
    delta[0] = 1.0
    assert sector_readout_error_order(delta, e01, e10)[1] == pytest.approx(bound, abs=1e-12)
    assert bound == pytest.approx(worst, abs=5e-5)


def test_sector_filter_quoted_figure_is_for_that_distribution() -> None:
    bias = sector_readout_error_order(np.array([0.5, 0.3, 0.15, 0.05]), 0.02, 0.06)[1]
    assert bias == pytest.approx(0.0013, abs=5e-5)


def test_t2_wick_identity_with_zero_based_sites() -> None:
    n = 8
    h = -(np.eye(n, k=1) + np.eye(n, k=-1))
    _, v = np.linalg.eigh(h)
    corr = v[:, : n // 2] @ v[:, : n // 2].T
    assert -4 * corr[1, 2] ** 2 * 1000 == pytest.approx(-244.84, abs=5e-3)
    assert -4 * corr[0, 1] ** 2 * 1000 == pytest.approx(-743.19, abs=5e-3)


def test_haar_mean_success_probability_cap18() -> None:
    d, da, dd = 16, 2, 4
    exact = d**2 / (d**2 - 1) * (da**-2 + dd**-2 - da**-2 * dd**-2 - d**-2)
    assert exact == pytest.approx(5 / 17, abs=1e-12)
    rng = np.random.default_rng(3)
    values = []
    for _ in range(3000):
        q, r = np.linalg.qr(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
        u = (q * (np.diag(r) / np.abs(np.diag(r)))).reshape(4, 4, 2, 8)
        psi = np.einsum("cdrb,edsb->rces", u, u.conj()) / np.sqrt(2 * 8 * 2 * 4)
        values.append(np.vdot(psi, psi).real)
    assert np.mean(values) == pytest.approx(5 / 17, abs=2e-3)


def test_qg_s_is_concave_but_not_strictly_in_rho() -> None:
    def qg_s(rho: np.ndarray) -> float:
        p = float(rho[0, 0].real)
        return 0.0 if p in (0.0, 1.0) else float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))

    a = np.array([[0.5, 0.5], [0.5, 0.5]])
    b = np.array([[0.5, -0.5], [-0.5, 0.5]])
    assert not np.allclose(a, b)
    assert qg_s((a + b) / 2) == pytest.approx((qg_s(a) + qg_s(b)) / 2)
