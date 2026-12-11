from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pennylane")

from examples.qautoencoder_qang import (  # noqa: E402
    QuantumAutoencoderAudit,
    evaluate_detector,
    persistent_alarm,
    qang_discard_diagnostic,
    qg_s_from_p0,
    run_fair_benchmark,
)


def test_qang_discard_diagnostic_and_shot_noise() -> None:
    D = np.array([0.0, 0.25, 0.5, 1.0])
    report = qang_discard_diagnostic(D, n_shots=100)
    P0000 = 1 - D
    qg_z = 1 - 2 * D
    assert np.allclose(report["P0000"], P0000)
    assert np.allclose(report["qg_Z"], qg_z)
    assert np.allclose(report["m_qg"], 1000 * qg_z)
    assert np.allclose(report["qg_S"], qg_s_from_p0(P0000))
    assert np.allclose(report["D_discard"], (1000 - report["m_qg"]) / 2000)
    assert np.allclose(report["sigma_D"], np.sqrt(D * (1 - D) / 100))
    assert np.allclose(report["sigma_m_qg"], 2 * 1000 * report["sigma_D"])
    assert not np.allclose(report["D_mqg_scale"], report["m_qg"])
    with pytest.raises(ValueError):
        qang_discard_diagnostic(np.array([1.1]))


def test_qg_s_poles_equator() -> None:
    assert np.allclose(qg_s_from_p0(np.array([0.0, 0.5, 1.0])), [0.0, 1.0, 0.0])


def test_persistence_k3() -> None:
    score = np.array([0.0, 0.9, 0.9, 0.9, 0.1, 0.9, 0.9, 0.9, 0.9])
    expected = np.array([False, False, False, True, False, False, False, True, True])
    assert np.array_equal(persistent_alarm(score, 0.8, k=3), expected)


def test_quantum_autoencoder_shapes_and_range() -> None:
    qae = QuantumAutoencoderAudit(n_shots=None)
    rng = np.random.default_rng(175002)
    weights = rng.normal(0, 0.01, size=qae.weights_shape)
    x = rng.normal(size=(16, 8))
    D = qae.discard_scores(x, weights)
    assert qae.n == 8
    assert qae.n_latent == 4
    assert qae.n_trash == 4
    assert qae.n_layers == 2
    assert qae.n_weights == int(np.prod(qae.weights_shape))
    assert D.shape == (16,)
    assert np.all(np.isfinite(D))
    assert np.all((0 <= D) & (D <= 1))
    assert np.allclose(qae.angles(x), np.arctan(x))
    with pytest.raises(ValueError):
        qae.discard_scores(x, np.zeros((1, 1)))


def test_fair_benchmark_and_calibration() -> None:
    score = np.array([0.0, 0.0, 0.2, 0.9, 0.9, 0.9, 0.1, 0.9, 0.9, 0.9, 0.1])
    labels = np.array([False, False, False, True, True, True, False, True, True, True, False])
    calibration_mask = np.array([True, True, False, False, False, False, False, False, False, False, False])
    test_mask = ~calibration_mask
    report = evaluate_detector(score, labels, calibration_mask, test_mask, k=3)
    assert report["k"] == 3
    assert report["n_total"] == 9
    assert report["n_invalid"] == 0
    assert report["n_kept"] == 9
    assert report["n"] == 9
    assert report["detection_latency"] is None
    assert report["event_false_alarm_rate"] is None
    assert report["n_runs"] is None
    assert report["n_shots"] is None
    with pytest.raises(ValueError):
        evaluate_detector(score, labels, calibration_mask | labels, test_mask)
    fair = run_fair_benchmark(score, score, labels, calibration_mask, test_mask, k=3)
    assert fair["classical_dense"]["tp"] == report["tp"]
    assert fair["quantum_discard"]["tp"] == report["tp"]
    assert fair["match_false_alarm_rate"] is None
    assert fair["equal_capacity"] is None
