"""Tests for qang.qqudit (Cartan readings in m-qg; population baseline)."""

import numpy as np
import pytest

from qang import algebra
from qang.qqudit import (
    cartan_milliqang,
    cartan_orthogonality_gap,
    cartan_roundtrip_gap,
    leakage_readings,
    populations_from_milliqang,
    qubit_limit,
    qudit_readings,
    sweep_cartan_roundtrip,
)


def test_roundtrip_over_simplex_families():
    for d in (2, 3, 4, 6):
        pure = np.zeros(d)
        pure[0] = 1.0
        for p in (pure, np.full(d, 1.0 / d), np.arange(d, 0, -1, dtype=float) / d / (d + 1) * 2):
            p = p / p.sum() if not np.isclose(p.sum(), 1.0) else p
            assert cartan_roundtrip_gap(p) < 1e-14
            assert cartan_orthogonality_gap(d) < 1e-12


def test_qubit_limit_is_qg_z():
    row = qubit_limit([0.75, 0.25])
    assert row["qg_z"] == pytest.approx(0.5)
    assert row["m_mqg"] == pytest.approx(500.0)
    assert row["gap"] < 1e-14


def test_qutrit_leakage_readings():
    row = leakage_readings(0.7, 0.2, 0.1)
    assert row["m1_mqg"] == pytest.approx(500.0)
    assert row["m2_mqg"] == pytest.approx(404.145188432738)
    np.testing.assert_allclose(row["p_reconstructed"], [0.7, 0.2, 0.1], atol=1e-14)
    assert row["roundtrip_gap"] < 1e-14


def test_contrast_preserves_degrees_of_freedom():
    row = qudit_readings([0.7, 0.2, 0.1])
    assert row["sin_dof"] == row["con_dof"] == 2
    assert row["roundtrip_gap"] < 1e-14
    assert row["trace_gap"] < 1e-14
    np.testing.assert_allclose(row["con_qang_m_mqg"], cartan_milliqang([0.7, 0.2, 0.1]))


def test_sweep_summary_is_deterministic():
    row = sweep_cartan_roundtrip([2, 3, 4, 6])
    assert row["points"] == 16
    assert row["gap_max"] < 1e-14
    assert row["gap_std"] >= 0.0
    assert row["gap_var"] >= 0.0
    assert row["orth_max"] < 1e-12
    assert row == sweep_cartan_roundtrip([2, 3, 4, 6])


def test_d3_generators_match_pennylane_gell_mann():
    qml = pytest.importorskip("pennylane")
    ref = np.array([np.real(np.diag(qml.matrix(qml.GellMann(wires=0, index=i)))) for i in (3, 8)])
    np.testing.assert_allclose(algebra.cartan_generators(3), ref, atol=1e-15)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        cartan_milliqang([0.5, 0.6])
    with pytest.raises(ValueError):
        cartan_milliqang([-0.1, 1.1])
    with pytest.raises(ValueError):
        populations_from_milliqang([])
    with pytest.raises(ValueError):
        qubit_limit([0.7, 0.2, 0.1])
