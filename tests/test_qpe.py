"""Tests de qang.qpe: distribución QFT, cuadraturas, corrección de lectura y reconstrucción."""
import numpy as np
import pytest

from qang import qpe as P


def _brute(phase_qga, t):
    k = np.arange(2**t)
    y = np.arange(2**t)[:, None]
    amp = np.exp(2j * np.pi * k * (phase_qga / 1000 - y / 2**t)).sum(axis=1) / 2**t
    return np.abs(amp) ** 2


@pytest.mark.parametrize("phase", [0.0, 317.0, 999.0])
def test_ideal_distribution_matches_direct_sum(phase):
    assert np.allclose(P.qft_distribution(phase, 5), _brute(phase, 5))


def test_distribution_is_normalised_under_noise():
    p = P.qft_distribution(317.0, 5, v=0.8, e01=0.02, e10=0.05)
    assert p.sum() == pytest.approx(1.0)
    assert np.allclose(P.qft_distribution(317.0, 5, v=0.0), 1 / 32)


def test_exact_quadratures_recover_the_phase():
    for v in (1.0, 0.6):
        x, y = P.quadratures(317.0, 6, v=v)
        assert P.circular_error_qga(P.estimate_iterative(x, y), 317.0) < 1e-9


def test_asymmetric_readout_biases_and_inversion_fixes_it():
    x, y = P.quadratures(317.0, 6, e01=0.01, e10=0.08)
    assert P.circular_error_qga(P.estimate_iterative(x, y), 317.0) > 1e-3
    fixed = P.estimate_iterative(P.correct_readout(x, 0.01, 0.08), P.correct_readout(y, 0.01, 0.08))
    assert P.circular_error_qga(fixed, 317.0) < 1e-9


def test_sampled_estimate_and_qft_mode():
    rng = np.random.default_rng(175006)
    x, y = P.quadratures(317.0, 6)
    sx, sy = P.sample_quadratures(x, y, 400, rng)
    assert P.circular_error_qga(P.estimate_iterative(sx, sy), 317.0) < 5.0
    assert P.estimate_qft(P.qft_distribution(317.0, 6)) == pytest.approx(20 * 1000 / 64)


def test_zero_quadratures_keep_previous_estimate():
    assert P.estimate_iterative([0.0, 0.0], [1.0, 0.0]) == pytest.approx(250.0)


def test_budget_and_validation():
    assert P.applications(6, 100) == 2 * 100 * 63
    assert P.circular_error_qga(5.0, 995.0) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        P.quadratures(1.0, 0)
    with pytest.raises(ValueError):
        P.quadratures(1.0, 3, v=1.5)
