import numpy as np
from qang.causal import (
    simulate_bloch_shots,
    qang_causal_estimate,
    correlator_matrix_t,
    chsh_max,
    csi_qang,
)

SHOTS = 4096


def test_coherent_regime_and_csi():
    c0 = simulate_bloch_shots(0.60, 0.00, 0.80, shots=SHOTS, seed=1)
    c1 = simulate_bloch_shots(0.00, 0.60, 0.80, shots=SHOTS, seed=2)
    res = qang_causal_estimate(c0, c1, n_boot=1000, seed=10)
    assert res["code"] == "coherent"
    # Rotación pura exacta -> CSI_qang = 1.0
    assert abs(csi_qang(np.array([0.6, 0.0, 0.8]), np.array([0.0, 0.6, 0.8])) - 1.0) < 1e-4


def test_confounder_regime_and_csi():
    c0 = simulate_bloch_shots(0.60, 0.00, 0.80, shots=SHOTS, seed=1)
    c1 = simulate_bloch_shots(0.30, 0.00, 0.40, shots=SHOTS, seed=3)
    res = qang_causal_estimate(c0, c1, n_boot=1000, seed=11)
    assert res["code"] == "confounder"
    # Contracción radial pura exacta -> CSI_qang = 0.0
    assert csi_qang(np.array([0.6, 0.0, 0.8]), np.array([0.3, 0.0, 0.4])) < 1e-4


def test_mixed_and_null_regimes():
    c0 = simulate_bloch_shots(0.60, 0.00, 0.80, shots=SHOTS, seed=1)
    c_mix = simulate_bloch_shots(0.00, 0.35, 0.45, shots=SHOTS, seed=4)
    c_null = simulate_bloch_shots(0.60, 0.00, 0.80, shots=SHOTS, seed=5)
    assert qang_causal_estimate(c0, c_mix, n_boot=1000, seed=12)["code"] == "mixed"
    assert qang_causal_estimate(c0, c_null, n_boot=1000, seed=13)["code"] == "null"


def test_bell_guardrail_and_chsh():
    c_bell = simulate_bloch_shots(0.0, 0.0, 0.0, shots=SHOTS, seed=9)
    res = qang_causal_estimate(c_bell, c_bell, n_boot=500, seed=14, r_min=0.1)
    assert res["r_low_guardrail"] is True
    assert res["code"] == "null"

    psi_bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2.0)
    t_mat = correlator_matrix_t(np.outer(psi_bell, psi_bell.conj()))
    assert np.allclose(np.diag(t_mat), [1.0, -1.0, 1.0], atol=1e-6)
    assert abs(chsh_max(t_mat) - 2.0 * np.sqrt(2.0)) < 1e-6
