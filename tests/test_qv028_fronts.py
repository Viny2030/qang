"""Tests for qang.qv028_fronts."""
import pytest

from qang import qv028_fronts


def test_value_is_in_mqg():
    result = qv028_fronts.t01_drag_free_point_error()
    assert result["value"] == pytest.approx(20.0)
    assert result["m_star"] == pytest.approx(-200.0)


def test_no_readout_error_asymmetry_at_fixed_point():
    result = qv028_fronts.t01_drag_free_point_error(m_probe=-200.0)
    assert result["value"] == pytest.approx(0.0, abs=1e-12)


def test_matches_registered_function_up_to_the_units():
    pytest.importorskip("jax")
    from qang.qv021_fronts import t04_drag_free_point_error

    assert t04_drag_free_point_error() == pytest.approx(1000 * qv028_fronts.t01_drag_free_point_error()["value"])
