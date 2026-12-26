"""Tests for qang.qatmos (advección-difusión atmosférica leída en qg)."""

import math

import numpy as np
import pytest

from qang import qatmos as A


def test_gaussian_blob_and_step_shape():
    f = A.gaussian_blob_2d(
        16, 16, 2.0, (8.0, 8.0), (2.0, 2.0), dx=1.0, dy=1.0
    )
    out = A.advection_diffusion_step(f, 2.0, 1.0, 0.1, 1.0, 1.0, 0.0)
    assert out.shape == f.shape
    assert np.isfinite(out).all()
    assert not np.array_equal(out, f)


def test_uniform_field_is_unchanged():
    f = np.full((5, 5), 3.0)
    out = A.advection_diffusion_step(f, 1.0, 2.0, 10.0, 1.0, 1.0, 1.0)
    assert out == pytest.approx(f)


def test_normalized_readings():
    assert A.mean_reading_qg(np.array([3.0]), 1.0) == pytest.approx(0.5)
    assert A.speed_reading_qg(5.0, 10.0) == pytest.approx(-1.0 / 3.0)
    assert A.error_reading_qg(1.1, 1.0) == pytest.approx(0.1 / 2.1)
    assert A.wind_direction_qga(1.0, 0.0) == pytest.approx(0.0)
    assert A.wind_direction_qga(0.0, 1.0) == pytest.approx(250.0)


def test_shot_noise_and_resolution():
    assert A.shot_noise_milliqang_atmos(0.0, 10000) == pytest.approx(10.0)
    assert A.shot_noise_milliqang_atmos(1.0, 10000) == pytest.approx(0.0)
    assert A.shots_for_resolution_atmos(10.0, 0.0) == 10000
    assert A.shots_for_resolution_atmos(10.0, 1.0) == 1


def test_compare_without_vs_with_qang():
    truth = {
        "field_mean": 1.0,
        "wind_speed": 8.0,
        "wind_dir_rad": math.atan2(3.0, 8.0),
    }
    measured = {"field_mean": 1.1, "wind_speed": 8.5, "wind_dir_rad": 0.37}
    base = A.compare_without_qang(truth, measured)
    q = A.compare_with_qang(truth, measured, 1.0, 10.0, 10000)
    assert math.isnan(base["common_scale"])
    assert math.isnan(base["shot_budget_mqg"])
    assert base["abs_err_wind_speed"] == pytest.approx(0.5)
    assert q["field_error_mqg"] == pytest.approx(1000.0 * 0.1 / 2.1)
    assert q["wind_dir_error_qga"] > 0.0
    assert q["wind_dir_shot_sigma_mqg"] > 0.0
    assert q["max_abs_error_mqg"] == pytest.approx(
        max(abs(q["field_error_mqg"]), abs(q["wind_error_mqg"]))
    )
    assert q["n_shots"] == 10000


def test_invalid_inputs():
    with pytest.raises(ValueError):
        A.gaussian_blob_2d(2, 8, 1.0, (0.0, 0.0), (1.0, 1.0))
    with pytest.raises(ValueError):
        A.advection_diffusion_step(np.ones(5), 1.0, 0.0, 1.0, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        A.wind_direction_qga(0.0, 0.0)
    with pytest.raises(ValueError):
        A.speed_reading_qg(-1.0, 1.0)
    with pytest.raises(ValueError):
        A.shot_noise_milliqang_atmos(0.0, 0)


def test_cap98_verifier():
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "verify_cap98", root / "tools" / "verify_cap98.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert module.check() == []


@pytest.mark.parametrize("qg_z", [1.5, -1.0001])
def test_shot_functions_reject_qg_out_of_range(qg_z):
    with pytest.raises(ValueError, match="qg_z must lie in"):
        A.shot_noise_milliqang_atmos(qg_z, 10000)
    with pytest.raises(ValueError, match="qg_z must lie in"):
        A.shots_for_resolution_atmos(10.0, qg_z)
