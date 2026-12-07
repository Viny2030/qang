from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("pennylane")
pytest.importorskip("sklearn")

from examples.qang_embedding_comparison import (  # noqa: E402
    baseline_angle,
    diagnostics_1d,
    h2,
    one_qubit_embedding,
    qg_angle,
    quantum_features_1d,
)


def test_baseline_angle_is_standard_angle_in_zero_pi() -> None:
    x = np.array([-10.0, -1.0, 0.0, 1.0, 10.0])
    theta = baseline_angle(x)
    assert np.all(theta > 0.0)
    assert np.all(theta < np.pi)
    assert baseline_angle(0.0) == pytest.approx(np.pi / 2)


def test_qg_angle_is_arccos_tanh_and_preserves_shape() -> None:
    x = np.array([[-1.0, 0.0], [1.0, 2.0]])
    theta = qg_angle(x)
    assert theta.shape == x.shape
    assert np.cos(theta) == pytest.approx(np.tanh(x))
    assert qg_angle(0.0) == pytest.approx(np.pi / 2)


def test_one_qubit_embedding_ry_z() -> None:
    assert one_qubit_embedding(0.0, shots=None) == pytest.approx(1.0)
    assert one_qubit_embedding(np.pi, shots=None) == pytest.approx(-1.0, abs=1e-12)
    assert one_qubit_embedding(np.pi / 2, shots=None) == pytest.approx(0.0, abs=1e-12)


def test_quantum_features_quantum_and_hybrid() -> None:
    x = np.array([-1.0, 0.0, 1.0])
    quantum = quantum_features_1d(x, kind="qg_tanh", shots=None)
    hybrid = quantum_features_1d(x, kind="hybrid_qg_tanh", shots=None)

    assert quantum.shape == (3, 1)
    assert hybrid.shape == (3, 3)
    assert hybrid[:, 0] == pytest.approx(x)
    assert hybrid[:, 1] == pytest.approx(quantum[:, 0])
    p0 = (1.0 + quantum[:, 0]) / 2.0
    expected_qg_s = np.array([h2(float(value)) for value in p0])
    assert hybrid[:, 2] == pytest.approx(expected_qg_s)


def test_diagnostics_definitions() -> None:
    x = np.array([-1.0, 0.0, 1.0])
    diag = diagnostics_1d(x, kind="qg_tanh", shots=400, seed=1)

    z = quantum_features_1d(x, kind="qg_tanh", shots=400, seed=1)[:, 0]
    p0 = (1.0 + z) / 2.0
    qg_s = np.array([h2(float(value)) for value in p0])
    assert diag["mean_qg_s"] == pytest.approx(float(np.mean(qg_s)))
    assert diag["var_qg_z"] == pytest.approx(float(np.var(z)))
    assert diag["m_qg_mean"] == pytest.approx(float(np.mean(1000.0 * z)))
    assert diag["saturation"] == pytest.approx(float(np.mean(np.abs(z) > 0.99)))
    assert diag["mean_sigma_m"] >= 0.0


def test_diagnostics_exact_shot_noise_sigma_m() -> None:
    x = np.array([-1.0, 0.0, 1.0])
    shots = 400
    diag = diagnostics_1d(x, kind="qg_tanh", shots=shots, seed=1)
    z = quantum_features_1d(x, kind="qg_tanh", shots=shots, seed=1)[:, 0]
    # `diagnostics_1d` uses `seed + 20_000` for outputs but theta is independent
    # of shot randomness. Recompute sigma_m from theta and check the formula on
    # the noiseless geometry rather than the random finite-shot realization.
    theta = qg_angle(x)
    expected = float(np.mean(1000.0 * np.abs(np.sin(theta)) / math.sqrt(shots)))
    # The actual `diagnostics_1d` uses outputs for z but theta for sigma_m.
    assert diag["mean_sigma_m"] == pytest.approx(expected)
    assert diag["mean_sigma_m"] > 0.0
    assert z.shape == (3,)
