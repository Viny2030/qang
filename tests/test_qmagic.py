"""Tests de qang.qmagic: cuadrado, límite clásico, umbrales y regla de decisión."""
import numpy as np
import pytest

from qang import qmagic as M


def test_square_rows_and_columns():
    for i in range(3):
        row = [M.observable(i, j) for j in range(3)]
        col = [M.observable(j, i) for j in range(3)]
        assert np.allclose(row[0] @ row[1] @ row[2], np.eye(4))
        assert np.allclose(col[0] @ col[1] @ col[2], -np.eye(4))
        for trio in (row, col):
            for a in trio:
                for b in trio:
                    assert np.allclose(a @ b, b @ a)


def test_classical_and_quantum_values():
    assert M.classical_value() == pytest.approx(8 / 9)
    assert M.win_probability() == pytest.approx(1.0)
    assert M.mqg(M.CLASSICAL_WIN) == pytest.approx(7000 / 9)


@pytest.mark.parametrize("v,e", [(1.0, 0.0), (0.9, 0.0), (1.0, 0.03), (0.92, 0.02), (0.0, 0.0)])
def test_formula_matches_density_matrix(v, e):
    assert M.win_probability(v, e) == pytest.approx(M.win_probability_formula(v, e), abs=1e-12)


def test_thresholds_sit_on_the_classical_value():
    assert M.win_probability(M.visibility_threshold()) == pytest.approx(8 / 9)
    assert M.win_probability(1.0, M.readout_threshold()) == pytest.approx(8 / 9)
    assert M.win_probability(1.0, 0.0, M.t1_threshold()) == pytest.approx(8 / 9)


def test_rounds_and_decision():
    assert M.rounds_needed(1.0) == 26
    assert M.rounds_needed(M.win_probability(0.95)) == 127
    assert M.evaluate_rounds(26, 26) == "confirmada"
    assert M.evaluate_rounds(25, 26) == "no concluyente"
    assert M.evaluate_rounds(700, 1000) == "refutada"
    with pytest.raises(ValueError):
        M.rounds_needed(0.8)


def test_simulation_is_seeded_and_perfect_without_noise():
    assert M.simulate_rounds(200) == 200
    assert M.simulate_rounds(500, v=0.9) == M.simulate_rounds(500, v=0.9)
    with pytest.raises(ValueError):
        M.simulate_rounds(0)
    with pytest.raises(ValueError):
        M.shared_state(1.2)
    with pytest.raises(ValueError):
        M.win_probability(1.0, 0.7)
