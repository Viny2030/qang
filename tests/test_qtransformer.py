"""Tests identidad de qang.qtransformer (bloques 1-12) contra qang primitivas.

Exploratorio / unverified: solo identidades algebraicas sobre juguete;
no se afirma ventaja ni ganancia medida.
"""
import numpy as np
import pytest

from qang import qsp, sectors
from qang.qga import QGA_PER_TURN, azimuth_qga, cone_phase_qga, qga_from_p0, radians_from_qga
from qang.qml import WeightQNN, kept_fraction as qml_kept
from qang.qtransformer import (
    QLinearRBS,
    QTransformerEncoder,
    TokenEmbeddingQGA,
    default_sublayers,
    kernel_attention_qg,
    multihead_sector_attention_qg,
    positional_phase_qga,
    preregistered_gain_protocol,
    qsp_attention_qg,
    robust_inference_pipeline,
    sector_attention_qg,
    temporal_q_transformer,
    trainability_diagnostics,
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
    assert np.allclose(rd["qga"], np.vectorize(qga_from_p0)((1 + rd["qg_z"]) / 2))
    assert np.allclose(np.cos(2 * np.pi * rd["qga"] / QGA_PER_TURN), rd["qg_z"])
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


def test_sector_attention_keeps_weight_and_t1_kept_exact():
    rng = np.random.default_rng(175006)
    X = rng.uniform(-1, 1, (4, 4))
    sub = default_sublayers(5)
    th = np.zeros(sum(len(s) for s in sub))
    clean = sector_attention_qg(X, 5, 1, th, sub)
    noisy = sector_attention_qg(X, 5, 1, th, sub, gamma=0.08)
    assert np.allclose(clean["weights"].sum(axis=1), 1.0)
    assert np.allclose(clean["probs"].sum(axis=1), 1.0)
    assert clean["leakage"] == 0.0
    assert abs(noisy["kept_fraction"] - 0.92) < 1e-12
    assert abs(noisy["leakage"] - 0.08) < 1e-12
    assert np.allclose(noisy["probs"].sum(axis=1), 1.0)
    # filter_distribution aplicada fila a fila reproduce la fraccion conservada
    filt = [sectors.filter_distribution(row, 5, 1) for row in noisy["probs_raw"]]
    assert abs(np.mean([f for _, f in filt]) - 0.92) < 1e-12
    assert np.allclose(np.array([p for p, _ in filt]), noisy["probs"])
    with pytest.raises(ValueError):
        sector_attention_qg(X, 5, 1, th[:-1], sub)


def test_multihead_sector_factorizes_zz_and_concatenates():
    rng = np.random.default_rng(23)
    X = rng.uniform(-1, 1, (3, 4))
    n3 = sum(len(s) for s in default_sublayers(3))
    res = multihead_sector_attention_qg(X, np.zeros(2 * n3), n_heads=2)
    assert res["out"].shape == (3, 2 * 8)
    assert np.array_equal(res["out"], np.concatenate([h["out"] for h in res["heads"]], axis=1))
    # <Z_a Z_b> entre cabezas calculado desde la distribucion conjunta de cada token
    zq = np.array([[1.0 - 2.0 * ((st >> (2 - q)) & 1) for q in range(3)] for st in range(8)])
    P0, P1 = (h["probs"] for h in res["heads"])
    joint = P0[:, :, None] * P1[:, None, :]
    zz = np.einsum("tij,ia,jb->ab", joint, zq, zq) / len(X)
    assert np.allclose(res["qg_zz_matrix"], zz)
    assert res["qg_zz"] == res["qg_zz_matrix"][0, 0]
    assert abs(zz.mean() - 1.0 / 9.0) < 1e-12  # fijado por el sector de peso 1
    assert res["shot_budget"] > 0.0
    with pytest.raises(ValueError):
        multihead_sector_attention_qg(X, np.zeros(2 * n3), n_heads=3)


def test_positional_phase_qga_azimuth_and_berry():
    pos = np.array([0.0, 125.0, 250.0, 375.0, 500.0])
    res = positional_phase_qga(pos, 0.7)
    assert np.allclose(res["azimuth_recovered"], pos, atol=1e-10)
    assert np.allclose(res["azimuth_recovered"], np.vectorize(azimuth_qga)(res["qg_x"], res["qg_y"]))
    assert np.allclose(res["berry_phase_qga"], 700.0, atol=1e-10)
    assert np.allclose(res["berry_phase_qga"], np.vectorize(cone_phase_qga)(res["qg_z"]))


def test_encoder_f4_recovers_ideal_and_kept_fraction():
    rng = np.random.default_rng(29)
    X = rng.uniform(-1, 1, (4, 4))
    enc = QTransformerEncoder(5, 2, 1)
    th = rng.uniform(0, QGA_PER_TURN, enc.n_theta)
    ideal = enc.forward(X, th)
    f4 = enc.forward(X, th, gamma=0.08, qang=True)
    raw = enc.forward(X, th, gamma=0.08, qang=False)
    assert np.allclose(f4["qg_z"], ideal["qg_z"], atol=1e-12)
    assert np.allclose(f4["m_qg"], 1000.0 * f4["qg_z"])
    assert abs(f4["kept_fraction"] - qml_kept(0.08, 1, enc.layers * enc.ffn.depth)) < 1e-12
    assert np.max(np.abs(raw["qg_z"] - ideal["qg_z"])) > 1e-3
    with pytest.raises(ValueError):
        enc.forward(X, th[:-1])


def test_mean_offdiag_excludes_diagonal():
    rng = np.random.default_rng(41)
    X = rng.uniform(-1, 1, (4, 4))
    psi = TokenEmbeddingQGA(5).encode(X)
    res = kernel_attention_qg(TokenEmbeddingQGA(5).readout(psi)["qg_z"], psi=psi)
    off = res["kernel"][~np.eye(4, dtype=bool)]
    assert abs(res["mean_offdiag_kernel"] - off.mean()) < 1e-12


@pytest.mark.parametrize("mode", ["kernel", "qsp"])
def test_encoder_layers_stack(mode):
    rng = np.random.default_rng(43)
    X = rng.uniform(-1, 1, (4, 4))
    enc = QTransformerEncoder(5, 3, 1, mode=mode)
    th = rng.uniform(0, QGA_PER_TURN, enc.n_theta)
    other = th.copy()
    first = enc.n_phi + enc.ffn.n_theta
    other[enc.n_phi:first] = rng.uniform(0, QGA_PER_TURN, enc.ffn.n_theta)
    base = enc.forward(X, th)["qg_z"]
    assert np.max(np.abs(base - enc.forward(X, other)["qg_z"])) > 1e-3
    f4 = enc.forward(X, th, gamma=0.08)
    raw = enc.forward(X, th, gamma=0.08, qang=False)
    assert np.allclose(f4["qg_z"], base, atol=1e-12)
    kept = f4["kept_fraction"]
    assert np.allclose(raw["qg_z"], 1 - kept + kept * base, atol=1e-12)
    with pytest.raises(ValueError):
        enc.forward(X, th, dephasing=0.02)


def test_temporal_q_transformer_f4_and_raw():
    series = np.sin(np.linspace(0, 3 * np.pi, 10))
    f4 = temporal_q_transformer(series, 4, gamma=0.08)
    raw = temporal_q_transformer(series, 4, gamma=0.08, qang=False)
    assert f4["gap_vs_ideal"] < 1e-12
    assert raw["gap_vs_ideal"] > 1e-3
    assert f4["phase_drift_qga"] >= 0.0
    assert f4["backend"] == "python-numpy" and f4["seed"] == 175006


def test_trainability_fd_consistency_and_positive_fisher():
    rng = np.random.default_rng(31)
    X = rng.uniform(-1, 1, (4, 4))
    th = rng.uniform(0, QGA_PER_TURN, 10)
    res = trainability_diagnostics(X, th, 5, 2)
    assert res["fd_consistency_gap"] < 1e-8
    assert res["grad_var_qga"] >= 0.0 and res["grad_sq_sum"] > 0.0
    assert 0.0 <= res["effective_rank_fraction"] <= 1.0
    with pytest.raises(ValueError):
        trainability_diagnostics(X, th[:-1], 5, 2)


def test_robust_pipeline_and_falsifiable_protocol():
    rng = np.random.default_rng(37)
    X = rng.uniform(-1, 1, (4, 4))
    th = rng.uniform(0, QGA_PER_TURN, 10)
    res = robust_inference_pipeline(X, th)
    assert res["alloc_sum"] == 4000
    assert res["readout_roundtrip_gap"] < 1e-12
    assert res["gap_raw"] > res["gap_qang"] >= 0.0
    proto = preregistered_gain_protocol(res["gap_raw"], res["gap_qang"])
    assert len(proto["prediction_hash"]) == 64
    assert proto["measured_gain"] == 0.0
    assert proto["status"] == "exploratory_unverified"
    assert proto["decision"] == "sin_datos"
    win = preregistered_gain_protocol(0.5, 0.1, n=100, k=90)
    assert win["decision"] == "confirmada" and np.isclose(win["measured_gain"], 0.4)
    assert preregistered_gain_protocol(0.5, 0.1, n=100, k=10)["measured_gain"] == 0.0
    assert win["prediction_hash"] == proto["prediction_hash"]
