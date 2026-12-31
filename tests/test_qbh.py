"""Tests para qang.qbh (modelado teórico exploratorio / unverified).

Identidades Schwarzschild estándar y lectura qg/m-qg/qga, sin datos reales ni
hardware. Cobertura: constantes, radios, redshift, marea, lectura qg, baseline
sin qang, contraste con qang, validaciones y smoke test determinista.
"""
from __future__ import annotations

import math

import pytest

from qang import qbh as B


def test_schwarzschild_radii_and_identities():
    rs = B.schwarzschild_radius_km(1.0)
    assert rs == pytest.approx(2.9533393820668783, rel=1e-12)
    assert B.photon_sphere_km(1.0) == pytest.approx(1.5 * rs)
    assert B.isco_km(1.0) == pytest.approx(3.0 * rs)
    assert B.schwarzschild_radius_km(2.0) == pytest.approx(2.0 * rs)


def test_redshift_outside_horizon():
    rs = B.schwarzschild_radius_km(1.0)
    z = B.gravitational_redshift_inf(10.0 * rs, 1.0)
    assert z == pytest.approx((1.0 - 1.0 / 10.0) ** -0.5 - 1.0, rel=1e-12)
    assert z > 0.0
    assert B.gravitational_redshift_inf(1.0e6 * rs, 1.0) == pytest.approx(0.0, abs=1e-6)


def test_tidal_acceleration():
    rs = B.schwarzschild_radius_km(1.0)
    a = B.tidal_acceleration_ms2(10.0 * rs, 1.0, delta_r_m=1.0)
    expected = (
        2.0 * B.G_SI * B.SOLAR_MASS_KG * 1.0 / (10.0 * rs * 1000.0) ** 3
    )
    assert a == pytest.approx(expected, rel=1e-12)
    assert a > 0.0


def test_radius_qg_reading():
    rs = B.schwarzschild_radius_km(1.0)
    qg = B.radius_qg(10.0 * rs, 1.0)
    assert qg == pytest.approx(0.8)
    assert -1.0 < qg < 1.0
    assert B.horizon_qg_z() == -1.0
    near = B.radius_qg(rs * (1.0 + 1.0e-9), 1.0)
    assert near == pytest.approx(B.horizon_qg_z(), abs=1e-8)
    assert B.radius_qg(1.0e6 * rs, 1.0) == pytest.approx(1.0, abs=1e-5)


def test_compare_without_qang_is_nan_on_common_scale():
    rs = B.schwarzschild_radius_km(1.0)
    truth = {"rs_km": rs, "qg_z": B.radius_qg(10.0 * rs, 1.0), "z_inf": 0.05}
    meas = {"rs_km": rs + 0.1, "qg_z": truth["qg_z"] + 0.01, "z_inf": 0.0501}
    base = B.compare_without_qang(truth, meas)
    assert math.isnan(base["common_scale"])
    assert math.isnan(base["shot_budget_mqg"])
    assert base["abs_err_qg_z"] == pytest.approx(0.01, abs=1e-12)
    assert base["abs_err_rs_km"] == pytest.approx(0.1, abs=1e-12)


def test_compare_with_qang_units_and_budget():
    rs = B.schwarzschild_radius_km(1.0)
    truth = {"rs_km": rs, "qg_z": B.radius_qg(10.0 * rs, 1.0),
             "z_inf": B.gravitational_redshift_inf(10.0 * rs, 1.0)}
    meas = dict(truth)
    meas["qg_z"] += 0.001
    meas["z_inf"] += 0.0001
    q = B.compare_with_qang(truth, meas, n_shots=10000)
    assert q["common_scale"] == 1000.0
    assert q["rs_error_mqg"] == pytest.approx(1.0, abs=1e-9)
    assert q["z_error_qga"] == pytest.approx(1000.0 / (2.0 * math.pi) * 0.0001, rel=1e-9)
    assert q["max_abs_error_mqg"] == pytest.approx(q["rs_error_mqg"])
    assert q["shot_sigma_mqg"] > 0.0
    assert q["shot_sigma_mqg"] == pytest.approx(
        1000.0 * math.sqrt(max(0.0, 1.0 - truth["qg_z"] ** 2) / 10000.0), rel=1e-12
    )


@pytest.mark.parametrize(
    "call,args",
    [
        (B.schwarzschild_radius_km, (0.0,)),
        (B.schwarzschild_radius_km, (-1.0,)),
        (B.photon_sphere_km, (float("nan"),)),
        (B.isco_km, (0.0,)),
    ],
)
def test_invalid_inputs_raise(call, args):
    with pytest.raises(ValueError):
        call(*args)


def test_horizon_exclusion():
    rs = B.schwarzschild_radius_km(1.0)
    with pytest.raises(ValueError):
        B.gravitational_redshift_inf(rs, 1.0)
    with pytest.raises(ValueError):
        B.radius_qg(rs, 1.0)
    with pytest.raises(ValueError):
        B.tidal_acceleration_ms2(rs, 1.0)
    with pytest.raises(ValueError):
        B.compare_with_qang({}, {}, n_shots=0)


def test_smoke_deterministic():
    rs = B.schwarzschild_radius_km(1.0)
    r = 10.0 * rs
    truth = {"rs_km": rs, "qg_z": B.radius_qg(r, 1.0),
             "z_inf": B.gravitational_redshift_inf(r, 1.0)}
    meas = {"rs_km": B.schwarzschild_radius_km(1.001),
            "qg_z": B.radius_qg(r, 1.001),
            "z_inf": B.gravitational_redshift_inf(r, 1.001)}
    base = B.compare_without_qang(truth, meas)
    q = B.compare_with_qang(truth, meas, n_shots=10000)
    assert math.isnan(base["common_scale"])
    assert q["common_scale"] == 1000.0
    assert truth["qg_z"] == pytest.approx(0.8, rel=1e-12)
    assert truth["z_inf"] == pytest.approx(0.05409255338945984, rel=1e-12)
