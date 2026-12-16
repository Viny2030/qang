"""Tests for qang.qchronos (metrología temporal y evolución leída en qg)."""

import math

import numpy as np
import pytest

from qang import qchronos as Q


def test_phase_and_redshift_units():
    assert Q.phase_qga(2.0 * math.pi) == pytest.approx(1000.0)
    assert Q.phase_qga(math.pi) == pytest.approx(500.0)
    expected = Q.phase_qga(1.0 * (math.pi / 2.0) * 9.80665 / 299792458.0 ** 2)
    assert Q.clock_redshift_qga(1.0, math.pi / 2.0, 1.0) == pytest.approx(expected)


def test_contrast_and_ramsey_reading():
    C = Q.contrast_ramsey(1.0, 10.0)
    assert C == pytest.approx(math.exp(-0.1))
    assert Q.ramsey_qg_z(0.0, 1.0, 10.0) == pytest.approx(C)
    assert abs(Q.ramsey_qg_z(1.0, math.pi / 2.0, 10.0)) < 1e-14
    assert Q.ramsey_qg_z(1.0, math.pi, 10.0) == pytest.approx(-Q.contrast_ramsey(math.pi, 10.0))


def test_phase_from_reading_roundtrip():
    phi, C = 0.4, 0.9
    q = Q.ramsey_qg_z(phi, 1.0, 1.0 / math.log(1.0 / C))
    assert q == pytest.approx(C * math.cos(phi))
    assert Q.phase_from_qg_z(q, C) == pytest.approx(Q.phase_qga(phi))


def test_fisher_at_operating_point():
    C = Q.contrast_ramsey(1.0, 10.0)
    q = C * math.cos(math.pi / 2.0)
    assert Q.fisher_phase_per_shot(0.0, 1.0) == pytest.approx(1.0)
    assert Q.fisher_phase_per_shot(q, C) == pytest.approx(C * C, abs=1e-10)
    assert Q.fisher_omega_per_shot(2.0, q, C) == pytest.approx(4.0 * C * C, abs=1e-10)


def test_shot_budget_qga():
    sigma = Q.shot_sigma_qga(0.0, 1.0, 10000)
    assert sigma == pytest.approx(1000.0 / (2.0 * math.pi * 100.0))
    assert Q.shots_for_phase_qga(sigma, 0.0, 1.0) == 10000
    assert Q.shots_for_phase_qga(sigma / 2.0, 0.0, 1.0) == 40000


def test_trajectories_and_varqte_agreement():
    times = np.linspace(0.0, 2.0, 9)
    traj = Q.ramsey_trajectory(1.0, 10.0, times)
    assert traj.shape == (9,)
    assert traj[0] == pytest.approx(1.0)
    assert abs(traj[-1] - Q.ramsey_qg_z(1.0, 2.0, 10.0)) < 1e-12
    assert Q.imaginary_time_qz(1.0, 0.0) == pytest.approx(0.0)
    exact = Q.imaginary_time_qz(1.0, 1.0)
    assert exact == pytest.approx(-math.tanh(1.0))
    var = Q.varqte_ry_trajectory(1.0, 1.0, 5000)
    assert var.shape == (5000,)
    assert var[-1] == pytest.approx(exact, abs=1e-3)


def test_compare_without_vs_with_qang():
    truth = {"phase_rad": 1.0, "qg_z": 0.0, "imag_time_qz": -0.5}
    measured = {"phase_rad": 1.01, "qg_z": -0.01, "imag_time_qz": -0.52}
    base = Q.compare_without_qang(truth, measured)
    q = Q.compare_with_qang(truth, measured, 1.0, 10000)
    assert math.isnan(base["common_scale"])
    assert math.isnan(base["shot_budget_qga"])
    assert base["abs_err_phase_rad"] == pytest.approx(0.01)
    assert q["phase_error_qga"] == pytest.approx(Q.phase_qga(0.01))
    assert q["qg_z_error_mqg"] == pytest.approx(-10.0)
    assert q["imag_time_error_mqg"] == pytest.approx(-20.0)
    assert q["max_abs_error_mqg"] == pytest.approx(20.0)
    assert q["max_abs_error_qga"] == pytest.approx(q["phase_error_qga"])
    assert q["n_shots"] == 10000


def test_invalid_inputs():
    with pytest.raises(ValueError):
        Q.contrast_ramsey(1.0, 0.0)
    with pytest.raises(ValueError):
        Q.fisher_phase_per_shot(0.5, 0.4)
    with pytest.raises(ValueError):
        Q.shot_sigma_qga(0.0, 1.0, 0)
    with pytest.raises(ValueError):
        Q.varqte_ry_trajectory(1.0, 1.0, 0)
    with pytest.raises(ValueError):
        Q.ramsey_trajectory(1.0, 10.0, [0.0, float("nan")])
    with pytest.raises(ValueError):
        Q.clock_redshift_qga(1.0, 1.0, 1.0, c=0.0)


def test_cap101_verifier():
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "verify_cap101", root / "tools" / "verify_cap101.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert module.check() == []
