"""Tests for qang.qacoustics (exploratory spectral qg representation)."""

import numpy as np
import pytest

from qang.qacoustics import (
    angles_to_spectrum,
    qg_z_from_spectrum,
    snr_db,
    spectrum_to_angles,
    symmetry_filter,
)


def test_spectrum_angle_roundtrip():
    p = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    theta = spectrum_to_angles(p)
    assert np.all(theta >= 0.0) and np.all(theta <= np.pi)
    np.testing.assert_allclose(angles_to_spectrum(theta), p, atol=1e-12)


def test_qg_z_from_spectrum_is_exact_rescaling():
    p = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
    np.testing.assert_allclose(qg_z_from_spectrum(p), 1000.0 * p, atol=1e-12)


def test_symmetry_filter_threshold():
    p = np.array([0.01, 0.049, 0.05, 0.5, 1.0])
    filtered, kept = symmetry_filter(p, threshold=0.05)
    np.testing.assert_array_equal(filtered, np.array([0.0, 0.0, 0.05, 0.5, 1.0]))
    assert kept == pytest.approx(0.6)


def test_snr_db_limits():
    clean = np.array([1.0, -1.0, 1.0, -1.0])
    assert snr_db(clean, clean) == float("inf")
    assert snr_db(clean, np.zeros_like(clean)) == pytest.approx(0.0)
