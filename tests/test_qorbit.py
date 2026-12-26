"""Tests for qang.qorbit (órbita simplificada leída en qg)."""

import math

import pytest

from qang import qorbit as O


def test_period_and_circular_state():
    a = 7000.0
    s = O.propagate_circular(a, 0.0)
    T = O.circular_orbit_period_s(a)
    assert s["r_km"] == pytest.approx(a)
    assert s["v_km_s"] == pytest.approx(math.sqrt(O.MU_EARTH_KM3_S2 / a))
    assert s["phase_rad"] == pytest.approx(0.0)
    # Una vuelta devuelve la misma fase (mod 2*pi)
    s1 = O.propagate_circular(a, T)
    assert s1["phase_rad"] == pytest.approx(0.0, abs=1e-9)


def test_phase_qga_conversion():
    assert O.phase_qga(0.0) == pytest.approx(0.0)
    assert O.phase_qga(math.pi) == pytest.approx(500.0)
    assert O.phase_qga(1.5 * math.pi) == pytest.approx(750.0)


def test_j2_secular_signs_and_rates():
    out = O.propagate_j2_secular(7000.0, 0.01, 0.9, 0.0, 0.0, 0.0, 0.0)
    assert out["raan_dot_rad_s"] < 0.0  # inclinación < 90 grados => regresión
    assert out["argp_dot_rad_s"] > 0.0
    assert out["m_dot_rad_s"] > out["n0_rad_s"]


def test_readings_and_shot_noise():
    assert O.radial_qg(7001.0, 7000.0) == pytest.approx(1.0 / 14001.0)
    assert O.shot_noise_milliqang_orbit(0.0, 10000) == pytest.approx(10.0)
    assert O.shots_for_resolution_orbit(10.0, 0.0) == 10000


def test_compare_without_vs_with_qang():
    truth = O.propagate_circular(7000.0, 0.0)
    measured = O.propagate_circular(7000.0, 60.0)
    base = O.compare_without_qang(truth, measured)
    q = O.compare_with_qang(truth, measured, 10000)
    assert math.isnan(base["common_scale"])
    assert base["abs_err_phase_rad"] == pytest.approx(q["phase_err_rad"])
    assert q["phase_err_qga"] > 0.0
    assert q["phase_shot_sigma_mqg"] > 0.0
    assert set(q) >= {"radial_mqg", "velocity_mqg", "phase_err_qga", "max_abs_error_mqg"}


def test_invalid_inputs():
    with pytest.raises(ValueError):
        O.propagate_circular(-1.0, 0.0)
    with pytest.raises(ValueError):
        O.propagate_j2_secular(7000.0, 1.5, 0.9, 0, 0, 0, 0)


@pytest.mark.parametrize("qg_z", [1.5, -1.0001])
def test_shot_functions_reject_qg_out_of_range(qg_z):
    with pytest.raises(ValueError, match="qg_z must lie in"):
        O.shot_noise_milliqang_orbit(qg_z, 10000)
    with pytest.raises(ValueError, match="qg_z must lie in"):
        O.shots_for_resolution_orbit(10.0, qg_z)
