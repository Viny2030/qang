"""Tests for qang.qocean (hidrodinámica costera leída en qg)."""

import math

import numpy as np
import pytest

from qang import qocean as O


def test_celerity_depth_and_cfl():
    assert O.celerity_m_s(10.0) == pytest.approx(math.sqrt(98.1))
    h = O.linear_depth(64, 2.0, 30.0)
    assert h.shape == (64,)
    assert h[0] == pytest.approx(2.0) and h[-1] == pytest.approx(30.0)
    assert O.cfl_shallow_water(h, 10.0, 250.0) == pytest.approx(0.6862069658637983)


def test_shallow_water_step_shape_walls_and_finiteness():
    h = O.linear_depth(32, 2.0, 30.0)
    eta = O.gaussian_surface(32, 0.5, 4000.0, 1200.0, 250.0)
    u = np.zeros(33, dtype=float)
    peak0 = float(eta.max())
    for _ in range(10):
        eta, u = O.shallow_water_step(eta, u, h, 10.0, 250.0)
    assert eta.shape == (32,) and u.shape == (33,)
    assert u[0] == 0.0 and u[-1] == 0.0
    assert np.isfinite(eta).all() and np.isfinite(u).all()
    assert float(eta.max()) < peak0


def test_still_water_is_unchanged():
    h = O.linear_depth(8, 2.0, 30.0)
    eta, u = O.shallow_water_step(np.zeros(8), np.zeros(9), h, 10.0, 250.0)
    assert eta == pytest.approx(np.zeros(8))
    assert u == pytest.approx(np.zeros(9))


def test_normalized_readings():
    assert O.eta_reading_qg(1.5, 1.0) == pytest.approx(0.2)
    assert O.celerity_reading_qg(15.0, 10.0) == pytest.approx(0.2)
    assert O.error_reading_qg(1.1, 1.0) == pytest.approx(0.1 / 2.1)
    assert O.phase_qga(0.0) == pytest.approx(0.0)
    assert O.phase_qga(math.pi / 2.0) == pytest.approx(250.0)


def test_shot_noise_and_resolution():
    assert O.shot_noise_milliqang_ocean(0.0, 10000) == pytest.approx(10.0)
    assert O.shot_noise_milliqang_ocean(1.0, 10000) == pytest.approx(0.0)
    assert O.shots_for_resolution_ocean(10.0, 0.0) == 10000
    assert O.shots_for_resolution_ocean(10.0, 1.0) == 1


def test_compare_without_vs_with_qang():
    truth = {"eta_gauge_m": 0.25, "celerity_m_s": 15.0, "arrival_phase_rad": 0.4}
    measured = {"eta_gauge_m": 0.26, "celerity_m_s": 15.1, "arrival_phase_rad": 0.41}
    base = O.compare_without_qang(truth, measured)
    q = O.compare_with_qang(truth, measured, 1.0, 10.0, 10000)
    assert math.isnan(base["common_scale"])
    assert math.isnan(base["shot_budget_mqg"])
    assert base["abs_err_eta_gauge_m"] == pytest.approx(0.01)
    assert q["eta_error_mqg"] == pytest.approx(1000.0 * 0.01 / 0.51)
    assert q["phase_error_qga"] == pytest.approx(1000.0 * 0.01 / (2.0 * math.pi))
    assert q["phase_shot_sigma_mqg"] > 0.0
    assert q["max_abs_error_mqg"] == pytest.approx(
        max(abs(q["eta_error_mqg"]), abs(q["celerity_error_mqg"]))
    )
    assert q["n_shots"] == 10000


def test_invalid_inputs():
    with pytest.raises(ValueError):
        O.linear_depth(3, 2.0, 1.0)
    with pytest.raises(ValueError):
        O.shallow_water_step(np.zeros(5), np.zeros(5), np.ones(5), 1.0, 1.0)
    with pytest.raises(ValueError):
        O.eta_reading_qg(-1.0, 1.0)
    with pytest.raises(ValueError):
        O.celerity_m_s(0.0)
    with pytest.raises(ValueError):
        O.shot_noise_milliqang_ocean(0.0, 0)


def test_cap99_verifier():
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "verify_cap99", root / "tools" / "verify_cap99.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert module.check() == []


@pytest.mark.parametrize("qg_z", [1.5, -1.0001])
def test_shot_functions_reject_qg_out_of_range(qg_z):
    with pytest.raises(ValueError, match="qg_z must lie in"):
        O.shot_noise_milliqang_ocean(qg_z, 10000)
    with pytest.raises(ValueError, match="qg_z must lie in"):
        O.shots_for_resolution_ocean(10.0, qg_z)
