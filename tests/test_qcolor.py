"""Tests de qang.qcolor: sectores por nodo, filtro, T1, desfase y errores de lectura."""
import numpy as np
import pytest

from qang import qcolor as Q

ANGLES = [(130.0, 170.0), (210.0, 90.0)]


def test_valid_states_are_one_color_per_node():
    mask = Q.valid_mask(3, 3)
    assert mask.sum() == 27
    assert mask[0b001_010_100]
    assert not mask[0b000_011_100]  # weight 3, but one node has two colours


def test_conflicts_on_valid_states():
    c = Q.conflicts(3, 3, Q.TRIANGLE)
    assert c[Q.basis_index((0, 1, 2), 3)] == 0
    assert c[Q.basis_index((1, 1, 2), 3)] == 1
    assert c[Q.basis_index((2, 2, 2), 3)] == 3


def test_ideal_circuit_stays_valid_and_starts_uniform():
    start = Q.run_qaoa(3, 3, Q.TRIANGLE, [])
    assert np.allclose(start[Q.valid_mask(3, 3)], 1 / 27)
    p = Q.run_qaoa(3, 3, Q.TRIANGLE, ANGLES)
    assert p[Q.valid_mask(3, 3)].sum() == pytest.approx(1.0)


@pytest.mark.parametrize("n,c,edges", [(3, 3, Q.TRIANGLE), (4, 2, Q.CYCLE4)])
def test_equal_t1_filter_recovers_ideal(n, c, edges):
    ideal = Q.run_qaoa(n, c, edges, ANGLES)
    noisy = Q.run_qaoa(n, c, edges, ANGLES, t1=0.07)
    filtered, kept = Q.filter_coloring(noisy, n, c)
    assert np.allclose(filtered, ideal, atol=1e-12)
    assert kept == pytest.approx(Q.kept_fraction(0.07, n, len(ANGLES)), abs=1e-12)


def test_filter_does_not_add_proper_colorings_per_shot():
    noisy = Q.run_qaoa(3, 3, Q.TRIANGLE, ANGLES, t1=0.07)
    filtered, kept = Q.filter_coloring(noisy, 3, 3)
    proper = Q.valid_mask(3, 3) & (Q.conflicts(3, 3, Q.TRIANGLE) == 0)
    assert noisy[proper].sum() == pytest.approx(kept * filtered[proper].sum())


def test_witness_under_t1():
    noisy = Q.run_qaoa(3, 3, Q.TRIANGLE, ANGLES, t1=0.07)
    expected = 2000 * (1 - (1 - 0.07) ** 2) / 3
    assert Q.witness_mqg(noisy, 3, 3) == pytest.approx(expected)


def test_dephasing_is_not_removed_by_filter():
    ideal = Q.run_qaoa(3, 3, Q.TRIANGLE, ANGLES)
    noisy = Q.run_qaoa(3, 3, Q.TRIANGLE, ANGLES, dephasing=0.05)
    filtered, kept = Q.filter_coloring(noisy, 3, 3)
    assert kept == pytest.approx(1.0)
    assert np.abs(filtered - ideal).sum() > 0.01


def test_readout_errors_that_pass_the_filter():
    probs = np.zeros(2**3)
    probs[Q.basis_index((0,), 3)] = 1.0
    read = Q.apply_readout(probs, e01=0.02, e10=0.03)
    assert read[Q.basis_index((0,), 3)] == pytest.approx(0.97 * 0.98**2)
    assert read[Q.basis_index((1,), 3)] == pytest.approx(0.03 * 0.02 * 0.98)
    assert read.sum() == pytest.approx(1.0)


def test_shots_and_validation():
    assert Q.shots_needed(1000, 0.5) == 2000
    with pytest.raises(ValueError):
        Q.shots_needed(1000, 0.0)
    with pytest.raises(ValueError):
        Q.run_qaoa(3, 3, Q.TRIANGLE, ANGLES, t1=1.5)
    with pytest.raises(ValueError):
        Q.run_qaoa(5, 3, Q.TRIANGLE, ANGLES)  # 15 qubits: too large for a density matrix
