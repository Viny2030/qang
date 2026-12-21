"""Tests for qang.qdecibel (exact decibel/qang algebra)."""

import math

import pytest

from qang.qdecibel import (
    cascade_db,
    cascade_probability,
    db_to_transmission,
    decibel_vs_qang,
    milliqang_from_probability,
    milliqang_gap,
    qg_z_from_probability,
    staged_milliqang_gaps,
    theta_from_probability,
    transmission_to_db,
)

TAUS = (0.5, 0.8, 0.9)


def test_db_roundtrip_and_additivity():
    assert transmission_to_db(0.5) == pytest.approx(-3.010299956639812)
    assert db_to_transmission(transmission_to_db(0.5)) == pytest.approx(0.5)
    assert cascade_db(TAUS) == pytest.approx(10.0 * math.log10(0.36))
    assert cascade_db([]) == pytest.approx(0.0)
    assert cascade_db(TAUS) == pytest.approx(sum(transmission_to_db(t) for t in TAUS))


def test_cascade_probability_and_exact_readings():
    p_out = cascade_probability(0.5, TAUS)
    assert p_out == pytest.approx(0.18)
    assert qg_z_from_probability(0.5) == pytest.approx(0.0)
    assert qg_z_from_probability(p_out) == pytest.approx(-0.64)
    assert theta_from_probability(0.5) == pytest.approx(math.pi / 2.0)
    assert milliqang_from_probability(p_out) == pytest.approx(-640.0)


def test_mqg_gap_depends_on_input_but_db_does_not():
    db_gain = cascade_db(TAUS)
    gap_25 = milliqang_gap(0.25, TAUS)
    gap_50 = milliqang_gap(0.50, TAUS)
    gap_75 = milliqang_gap(0.75, TAUS)
    assert db_gain == pytest.approx(-4.436974992327127)
    assert gap_50 == pytest.approx(2.0 * gap_25)
    assert gap_75 == pytest.approx(-960.0)
    assert gap_25 == pytest.approx(-320.0)


def test_staged_gaps_telescope():
    for p0 in (0.25, 0.5, 0.75):
        assert math.fsum(staged_milliqang_gaps(p0, TAUS)) == pytest.approx(
            milliqang_gap(p0, TAUS)
        )
        assert decibel_vs_qang(p0, TAUS)["staged_gap_residual_mqg"] == pytest.approx(0.0)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        transmission_to_db(0.0)
    with pytest.raises(ValueError):
        cascade_probability(1.1, TAUS)
    with pytest.raises(ValueError):
        db_to_transmission(1.0)
