"""Tests for qang.qtelemetry (exploratory angular drift audit)."""

import numpy as np
import pytest

from qang.qtelemetry import angular_drift_score, symmetry_residual, telemetry_to_angles


def test_telemetry_to_angles_range():
    s = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    theta = telemetry_to_angles(s)
    assert np.all(theta >= 0.0) and np.all(theta <= np.pi)
    np.testing.assert_allclose(theta, np.arccos(-np.clip(s / 2.0, -1.0, 1.0)))


def test_drift_score_zero_and_positive():
    base = np.array([0.0, 0.5, -0.5, 1.0])
    assert angular_drift_score(base, base) == pytest.approx(0.0)
    assert angular_drift_score(base, base + 0.2) > 0.0
    assert angular_drift_score(base, np.array([])) == pytest.approx(0.0)


def test_symmetry_residual_even_odd():
    w_even = np.array([1.0, 2.0, 2.0, 1.0])
    w_odd = np.array([1.0, 2.0, -2.0, -1.0])
    assert symmetry_residual(w_even, order=2) == pytest.approx(0.0)
    assert symmetry_residual(w_even, order=3) > 0.0
    assert symmetry_residual(w_odd, order=3) == pytest.approx(0.0)
    assert symmetry_residual(np.array([1.0]), order=2) == pytest.approx(0.0)
