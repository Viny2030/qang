"""Tests for qang.qseismo (sismologia de ondas 1D leida en qg)."""

import math

import numpy as np
import pytest

from qang import qseismo as S


def test_wave_speed_and_cfl():
    c = S.wave_speed_m_s(3.6e10, 2500.0)
    assert c == pytest.approx(3794.733192202055)
    assert S.cfl_1d_wave(c, 0.001, 4.0) == pytest.approx(0.9486832980505138)


def test_ricker_source_shape():
    # at t0 the Ricker pulse is 1.0
    assert S.ricker_source(0.1, 10.0, 0.1) == pytest.approx(1.0)
    # symmetric around t0
    assert S.ricker_source(0.05, 10.0, 0.1) == pytest.approx(S.ricker_source(0.15, 10.0, 0.1))


def test_elastic_wave_step_shape_finiteness_and_boundaries():
    n = 101
    u = np.zeros(n)
    up = np.zeros(n)
    c, dt, dx = 1500.0, 0.001, 2.0
    for i in range(60):
        src = S.ricker_source(i * dt, 10.0, 0.05)
        u, up = S.elastic_wave_step_1d(u, up, c, dt, dx, source=src, source_index=10)
    assert u.shape == (n,)
    assert u[0] == 0.0 and u[-1] == 0.0
    assert np.isfinite(u).all()
    assert np.max(np.abs(u)) > 0.0


def test_still_medium_unchanged():
    u = np.zeros(20)
    up = np.zeros(20)
    u2, up2 = S.elastic_wave_step_1d(u, up, 1000.0, 0.001, 2.0, source=0.0, source_index=5)
    assert u2 == pytest.approx(np.zeros(20))
    assert up2 == pytest.approx(np.zeros(20))


def test_normalized_readings_and_arrival():
    assert S.displacement_reading_qg(1.5e-6, 1e-6) == pytest.approx(0.2)
    assert S.velocity_reading_qg(1.5e-5, 1e-5) == pytest.approx(0.2)
    assert S.energy_reading_qg(2.0, 1.0) == pytest.approx(1.0 / 3.0)
    assert S.error_reading_qg(1.1, 1.0) == pytest.approx(0.1 / 2.1)
    trace = np.array([0.0, 0.01, 0.2, 0.05])
    assert S.arrival_sample(trace, 0.1) == 2
    assert S.arrival_sample(trace, 1.0) == -1


def test_shot_noise_and_resolution():
    assert S.shot_noise_milliqang_seismo(0.0, 10000) == pytest.approx(10.0)
    assert S.shot_noise_milliqang_seismo(1.0, 10000) == pytest.approx(0.0)
    assert S.shots_for_resolution_seismo(10.0, 0.0) == 10000
    assert S.shots_for_resolution_seismo(10.0, 1.0) == 1


def test_compare_without_vs_with_qang():
    truth = {"peak_displacement_m": 1e-6, "peak_velocity_m_s": 2e-5, "arrival_s": 0.2, "energy_proxy": 1.0}
    measured = {"peak_displacement_m": 1.1e-6, "peak_velocity_m_s": 2.1e-5, "arrival_s": 0.202, "energy_proxy": 1.05}
    base = S.compare_without_qang(truth, measured)
    q = S.compare_with_qang(truth, measured, 1e-6, 2e-5, 1.0, 10000)
    assert math.isnan(base["common_scale"])
    assert math.isnan(base["shot_budget_mqg"])
    assert base["abs_err_peak_displacement_m"] == pytest.approx(1e-7)
    assert q["displacement_error_mqg"] == pytest.approx(1000.0 * 0.1e-6 / 2.1e-6)
    assert q["n_shots"] == 10000
    assert q["max_abs_error_mqg"] >= abs(q["displacement_error_mqg"])


def test_invalid_inputs():
    with pytest.raises(ValueError):
        S.wave_speed_m_s(0.0, 1.0)
    with pytest.raises(ValueError):
        S.elastic_wave_step_1d(np.zeros(2), np.zeros(2), 1000.0, 0.001, 1.0)
    with pytest.raises(ValueError):
        S.elastic_wave_step_1d(np.zeros(5), np.zeros(4), 1000.0, 0.001, 1.0)
    with pytest.raises(ValueError):
        S.displacement_reading_qg(-1.0, 1.0)
    with pytest.raises(ValueError):
        S.shots_for_resolution_seismo(0.0, 0.0)


def test_cap100_verifier():
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "verify_cap100", root / "tools" / "verify_cap100.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert module.check() == []


@pytest.mark.parametrize("qg_z", [1.5, -1.0001])
def test_shot_functions_reject_qg_out_of_range(qg_z):
    with pytest.raises(ValueError, match="qg_z must lie in"):
        S.shot_noise_milliqang_seismo(qg_z, 10000)
    with pytest.raises(ValueError, match="qg_z must lie in"):
        S.shots_for_resolution_seismo(10.0, qg_z)
