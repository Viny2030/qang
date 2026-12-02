"""Tests for qang.qthermo and qang.qthermo_geom."""

import math

import pytest

import qang
from qang import qthermo as T
from qang import qthermo_geom as G


def test_work_variance_is_the_two_outcome_identity():
    assert T.work_variance_qg(2.0, 0.0) == pytest.approx(1.0)
    assert T.work_variance_qg(2.0, 1.0) == pytest.approx(0.0)
    assert T.work_variance_qg(2.0, -1.0) == pytest.approx(0.0)
    assert T.work_variance_qg(2.0, 0.6, r2=1.0) == pytest.approx(0.64)
    with pytest.raises(ValueError):
        T.work_variance_qg(1.0, 0.5, r2=0.1)


def test_heat_moments_and_entropy_production_at_infinite_temperature():
    out = T.heat_entropy_qg(0.0, 1.0, 0.0, 1.0)
    assert out["thermal_qg_z"] == pytest.approx(0.0, abs=1e-15)
    assert out["mean_heat"] == pytest.approx(0.0, abs=1e-15)
    assert out["var_heat"] == pytest.approx(0.5)
    assert out["qg_s"] == pytest.approx(1.0)
    assert out["s_rho"] == pytest.approx(0.0)
    assert out["relative_entropy"] == pytest.approx(1.0)


def test_heat_entropy_production_is_non_negative():
    rng = 0.3
    for beta in (0.0, 0.5, 2.0):
        for qg_z in (-0.8, -0.2, 0.0, 0.4, 0.9):
            if abs(qg_z) > rng:
                continue
            out = T.heat_entropy_qg(beta, 1.3, qg_z, rng)
            assert out["relative_entropy"] >= -1e-12
            assert out["qg_s"] >= out["s_rho"] - 1e-12
    with pytest.raises(ValueError):
        T.heat_entropy_qg(-0.1, 1.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        T.heat_entropy_qg(0.1, 1.0, 0.8, 0.5)


def test_ergotropy_fraction_matches_the_pure_state_sine_squared():
    qg_z, r = 0.6, 1.0
    theta = math.acos(qg_z / r)
    assert T.ergotropy_fraction_qga(qg_z, r) == pytest.approx(math.sin(theta / 2) ** 2)
    assert T.ergotropy_fraction_qga(qg_z, r) == pytest.approx(0.2)
    assert T.ergotropy_fraction_qga(-1.0, 1.0) == pytest.approx(1.0)
    assert T.ergotropy_fraction_qga(1.0, 1.0) == pytest.approx(0.0)
    assert T.ergotropy_fraction_qga(0.0, 0.5) == pytest.approx(0.5)
    assert T.ergotropy_fraction_qga(0.0, 0.0) == pytest.approx(0.0)
    assert T.ergotropy_fraction_qga(0.2, 1.0, omega=3.0) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        T.ergotropy_fraction_qga(0.8, 0.5)
    with pytest.raises(ValueError):
        T.ergotropy_fraction_qga(0.0, 1.0, omega=0.0)


def test_thermodynamic_length_polar_and_latitude_paths():
    polar = G.thermodynamic_length_qga([(0.0, 0.0), (250.0, 0.0)], 0.5)
    assert polar["angular_length_qga"] == pytest.approx(250.0)
    assert polar["length_qga"] == pytest.approx(125.0)
    assert polar["length_rad"] == pytest.approx(math.pi / 8.0)

    latitude = G.thermodynamic_length_qga([(250.0, 0.0), (250.0, 1000.0)], 0.5)
    assert latitude["angular_length_qga"] == pytest.approx(1000.0)
    assert latitude["length_qga"] == pytest.approx(500.0)
    assert latitude["length_rad"] == pytest.approx(math.pi / 2.0)

    same = G.thermodynamic_length_qga([0.0, 250.0], 0.5)
    assert same["angular_length_qga"] == pytest.approx(250.0)
    with pytest.raises(ValueError):
        G.thermodynamic_length_qga([0.0], 0.5)
    with pytest.raises(ValueError):
        G.thermodynamic_length_qga([(0.0, 0.0), (1.0, 1.0)], 1.5)


def test_stability_radius_and_optional_generalization_term():
    r = 0.5
    g_theta = (math.pi * r / 1000.0) ** 2
    out = G.stability_radius_qga([[g_theta, 0.0], [0.0, 0.0]], 0.01, r * r)
    assert out["lambda_max"] == pytest.approx(g_theta)
    assert out["radius_qga"] == pytest.approx(1000.0 / (math.pi * r) * 0.1)
    assert out["length_bound"] is None

    out = G.stability_radius_qga(
        [[g_theta, 0.0], [0.0, 0.0]], 0.01, r * r, qg_s=0.5,
        n=4, n_shots=1000, observable_norm=1.0,
    )
    c_qg = math.sqrt(math.log(2.0) / 1000.0)
    assert out["generalization_term"] == pytest.approx(c_qg)
    assert out["length_bound"] == pytest.approx(0.2)
    assert out["gap_bound"] == pytest.approx(2.0 * (0.1 + c_qg))

    flat = G.stability_radius_qga([[0.0, 0.0], [0.0, 0.0]], 0.01, 0.0)
    assert flat["radius_qga"] == math.inf


def test_stability_radius_validation():
    with pytest.raises(ValueError):
        G.stability_radius_qga([[1.0, 0.0], [0.0, -1.0]], 0.01, 0.5)
    with pytest.raises(ValueError):
        G.stability_radius_qga([[1.0]], -0.1, 0.5)
    with pytest.raises(ValueError):
        G.stability_radius_qga([[1.0]], 0.1, 1.5)
    with pytest.raises(ValueError):
        G.stability_radius_qga([[1.0]], 0.1, 0.5, n_shots=10)


def test_thermo_modules_are_public():
    assert qang.qthermo is T
    assert qang.qthermo_geom is G
