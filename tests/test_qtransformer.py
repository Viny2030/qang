"""Tests identidad de qang.qtransformer (bloques 1-4) contra qang.qml y qang.qsp.

Exploratorio / unverified: solo identidades algebraicas sobre juguete;
no se afirma ventaja ni ganancia medida.
"""
import numpy as np
import pytest

from qang import qsp
from qang.qga import QGA_PER_TURN, qga_from_p0, radians_from_qga
from qang.qml import WeightQNN, kept_fraction as qml_kept
from qang.qtransformer import (
    QLinearRBS,
    TokenEmbeddingQGA,
    kernel_attention_qg,
    qsp_attention_qg,
)


def _toy(rng, L=4, D=4, N=5, layers=2):
    X = rng.uniform(-1, 1, (L, D))
    lin = QLinearRBS(N, layers)
    th = rng.uniform(0, QGA_PER_TURN, lin.n_theta)
    return X, th, lin


def test_embedding_unary_matches_qml_and_keeps_sector():
    rng = np.random.default_rng(175006)
    X, _, _ = _toy(rng)
    emb = TokenEmbeddingQGA(5)
    psi = emb.encode(X)
    assert np.allclose(psi, WeightQNN(5, 1).encode(X), atol=1e-14)
    assert np.allclose(np.linalg.norm(psi, axis=1), 1.0)
    idx = np.array([1 << (4 - q) for q in range(5)])
    assert np.allclose((np.abs(psi[:, idx]) ** 2).sum(axis=1), 1.0)
    rd = emb.readout(psi)
    assert np.allclose(rd["m_qg"], 1000.0 * rd["qg_z"])
    assert np.allclose(rd["qga"], np.vectorize(qga_from_p0)((1 - rd["qg_z"]) / 2))
    with pytest.raises(ValueError):
        emb.encode(X[:, :2])


def test_embedding_phase_in_qga_preserves_norm_and_changes_kernel():
    rng = np.random.default_rng(7)
    X = rng.uniform(-1, 1, (3, 4))
    emb = TokenEmbeddingQGA(5, step_qga=125.0)
    psi = emb.encode(X, pos_qga=[0.0, 1.0, 2.0])
    assert np.allclose(np.linalg.norm(psi, axis=1), 1.0)
    K = np.abs(psi.conj() @ psi.T) ** 2
    assert np.allclose(np.diag(K), 1.0)
    assert np.allclose(K, K.T)
    assert abs(K.max() - 1.0) < 1e-12
    # fase de 250 qga (= pi) en un qubit invierte la amplitud del token base
    psi_pi = TokenEmbeddingQGA(5).encode(X, phase_qga=np.full((3, 5), 250.0))
    assert np.allclose(np.abs(psi_pi), np.abs(WeightQNN(5, 1).encode(X)))


@pytest.mark.parametrize("noise", [(0.08, 0.0), (0.05, 0.03)])
@pytest.mark.parametrize("qang", [True, False])
def test_qlinear_matches_qml_exact_block_simulator(noise, qang):
    rng = np.random.default_rng(11)
    X, th_qga, lin = _toy(rng)
    psi = TokenEmbeddingQGA(5).encode(X)
    qml = WeightQNN(5, 1, lin.layers)
    th_rad = np.array([radians_from_qga(t) for t in th_qga])
    out = lin.forward(th_qga, psi, gamma=noise[0], dephasing=noise[1], qang=qang)
    ref = qml.probs(th_rad, psi.real if np.iscomplexobj(psi) and np.allclose(psi.imag, 0) else psi, *noise)
    assert np.allclose(out["probs"], ref, atol=1e-12)
    assert np.allclose(out["qg_z"], qml.qg_z(ref, qang=qang), atol=1e-12)
    assert abs(out["kept_fraction"] - qml_kept(noise[0], 1, lin.depth)) < 1e-14


def test_qlinear_f4_exact_under_equal_t1_and_clean_depth():
    rng = np.random.default_rng(13)
    X, th_qga, lin = _toy(rng)
    psi = TokenEmbeddingQGA(5, step_qga=50.0).encode(X, pos_qga=[0, 1, 2, 3])
    clean = lin.forward(th_qga, psi)
    noisy = lin.forward(th_qga, psi, gamma=0.1, qang=True)
    assert clean["gap"] == 0.0
    assert np.allclose(noisy["qg_z"], clean["qg_z"], atol=1e-12)
    assert np.isclose(noisy["kept_fraction"], (1 - 0.1) ** lin.depth)
    raw = lin.forward(th_qga, psi, gamma=0.1, qang=False)
    assert raw["gap"] > 1e-3
    with pytest.raises(ValueError):
        lin.forward(th_qga[:-1], psi)


def test_kernel_attention_fidelity_and_z_only():
    rng = np.random.default_rng(17)
    X, th_qga, lin = _toy(rng)
    psi = TokenEmbeddingQGA(5).encode(X)
    F = lin.forward(th_qga, psi)["qg_z"]
    af = kernel_attention_qg(F, psi=psi)
    az = kernel_attention_qg(F)
    assert af["kernel_kind"] == "fidelity"
    assert az["kernel_kind"] == "z_only"
    assert np.allclose(af["kernel"], np.abs(psi.conj() @ psi.T) ** 2)
    assert np.allclose(az["kernel"], np.prod((1 + F[:, None, :] * F[None, :, :]) / 2, axis=-1))
    for a in (af, az):
        assert np.allclose(a["weights"].sum(axis=1), 1.0)
        assert np.all(a["weights"] >= -1e-15)
    assert af["shots_for_kernel"] >= 0.0
    with pytest.raises(ValueError):
        kernel_attention_qg(F, temperature=0.0)


def test_qsp_attention_chebyshev_and_shots():
    rng = np.random.default_rng(19)
    X, th_qga, lin = _toy(rng)
    F = lin.forward(th_qga, TokenEmbeddingQGA(5).encode(X))["qg_z"]
    phis = np.zeros(4)  # degree 3: T_3(signal)
    res = qsp_attention_qg(F, phis, shots=2000, seed=175006)
    x = qsp.signal_from_qg(F)
    cheb = np.polynomial.chebyshev.chebval(x, [0] * 3 + [1])
    assert np.allclose(res["qg_out"], cheb, atol=1e-12)
    assert np.allclose(res["polynomial"], cheb, atol=1e-12)
    assert np.allclose(res["weights"].sum(axis=1), 1.0)
    assert 0.0 <= res["shot_error"] < 0.2
    assert np.allclose(2 * qsp.hadamard_test_p0(x, phis) - 1, cheb)
    with pytest.raises(ValueError):
        qsp_attention_qg(np.array([[1.2]]), phis)
