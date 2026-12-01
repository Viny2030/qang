from __future__ import annotations

import numpy as np

from qang import qspectral


def test_walsh_matrix_is_sylvester():
    matrix = qspectral.walsh_matrix(3)
    assert matrix.shape == (8, 8)
    assert np.allclose(matrix.T @ matrix, 8 * np.eye(8))


def test_full_truncation_is_identity():
    probabilities = qspectral.bandlimited_distribution(4, 7)
    assert np.allclose(qspectral.truncate_k_local(probabilities, 4, 4), probabilities)


def test_mask_keeps_requested_coefficients():
    probabilities = qspectral.bandlimited_distribution(3, 11)
    amplitudes = np.sqrt(probabilities)
    matrix = qspectral.qft_matrix(3)
    keep = qspectral.retained_count(3, 1)
    masked = qspectral.mask_spectrum(amplitudes, 3, keep)
    coefficients = matrix @ masked
    assert np.allclose(coefficients[keep:], 0.0, atol=1e-12)


def test_tv_distance_is_zero_for_equal_distributions():
    distribution = qspectral.bandlimited_distribution(4, 3)
    assert qspectral.tv_distance(distribution, distribution) == 0.0


def test_readout_matrix_is_stochastic():
    matrix = qspectral.readout_matrix(0.03, 0.01)
    assert np.allclose(matrix.sum(axis=0), 1.0)
