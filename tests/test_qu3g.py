"""Tests for qang.qu3g (U3 in qg_Z, independent baseline and m-qg action)."""

import numpy as np
import pytest

from qang import algebra
from qang.qu3g import (
    check_standard_gates,
    milliqang_after_u3,
    population_after_u3,
    sweep_u3_gap,
    u3_algebra_gap,
    u3_from_qg,
    u3_from_theta,
    u3_parametrization_gap,
)

GRID = [(q, phi, lam) for q in (-1.0, -0.6, 0.0, 0.3, 1.0) for phi in (0.0, 0.7) for lam in (0.0, 1.3)]


def test_qg_parametrization_matches_theta_baseline():
    for q, phi, lam in GRID:
        assert u3_parametrization_gap(q, phi, lam) < 5e-15


def test_qg_form_is_identical_to_algebra_implementation():
    for q, phi, lam in GRID:
        assert u3_algebra_gap(q, phi, lam) == pytest.approx(0.0, abs=1e-15)
        np.testing.assert_allclose(u3_from_qg(q, phi, lam), algebra.u3_qang(q, phi, lam), atol=0.0)


def test_u3_is_unitary_and_phase_free_in_populations():
    for q, phi, lam in GRID:
        u = u3_from_qg(q, phi, lam)
        np.testing.assert_allclose(u.conj().T @ u, np.eye(2), atol=1e-15)
        p_in = 0.35
        assert population_after_u3(q, p_in) == pytest.approx(
            float(np.abs(u[0, 0]) ** 2 * p_in + np.abs(u[0, 1]) ** 2 * (1 - p_in))
        )


def test_milliqang_action_is_multiplication_by_q():
    for q in (-1.0, -0.6, 0.0, 0.3, 1.0):
        for m in (-1000.0, -250.0, 0.0, 400.0, 1000.0):
            assert milliqang_after_u3(q, m) == pytest.approx(q * m, abs=1e-12)


def test_standard_gates_and_sweep_summary():
    assert max(check_standard_gates().values()) < 1e-15
    row = sweep_u3_gap([-1.0, -0.5, 0.0, 0.5, 1.0], [0.0, 0.7], [0.0, 1.3])
    assert row["grid_size"] == 20
    assert row["parametrization_max"] < 5e-15
    assert row["algebra_max"] == pytest.approx(0.0, abs=1e-15)
    assert row["parametrization_std"] >= 0.0
    assert row["parametrization_var"] >= 0.0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        u3_from_qg(1.1)
    with pytest.raises(ValueError):
        u3_from_theta(-0.1)
    with pytest.raises(ValueError):
        milliqang_after_u3(0.5, 1200.0)
    with pytest.raises(ValueError):
        population_after_u3(0.5, 1.1)
