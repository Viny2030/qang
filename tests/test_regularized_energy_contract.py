"""Contract checks for external regularized-energy verification; no new qang API."""

from __future__ import annotations

import math

import pytest

jnp = pytest.importorskip("jax").numpy

from examples.regularized_energy import (  # noqa: E402
    HA_TO_MHA,
    RAD_PER_QGA,
    e_h,
    e_total,
    l_phi,
    l_theta,
    regularized_energy,
    run_convergence,
)


def test_regularized_energy_formula_and_baseline() -> None:
    assert regularized_energy(2.0, 3.0, 4.0, 5.0, 6.0) == pytest.approx(41.0)
    params = jnp.array([0.3, 0.7])
    assert e_total(params, 0.0, 0.0) == pytest.approx(float(e_h(params)))
    assert e_total(params, 2.0, 0.0) == pytest.approx(float(e_h(params) + 2.0 * l_theta(params[0])))
    assert e_total(params, 0.0, 2.0) == pytest.approx(
        float(e_h(params) + 2.0 * l_phi(params[0], params[1]))
    )
    assert e_total(params, 2.0, 3.0) == pytest.approx(
        float(e_h(params) + 2.0 * l_theta(params[0]) + 3.0 * l_phi(params[0], params[1]))
    )


def test_lambda_and_energy_scaling() -> None:
    assert HA_TO_MHA == 1000.0
    e_ha = 1.25
    e_mha = e_ha * HA_TO_MHA
    assert e_mha == pytest.approx(1250.0)
    assert e_mha / HA_TO_MHA == pytest.approx(e_ha)
    assert 1.6e-3 == pytest.approx(1.6 / 1000.0)  # 1.6 mHa = 0.0016 Ha, separate from m-qg

    m_qg = 1000.0 * 0.25
    assert m_qg == pytest.approx(250.0)
    assert m_qg != e_mha


def test_angle_scaling_and_qga_conversion() -> None:
    theta = 0.37
    phi = 1.2
    assert RAD_PER_QGA == pytest.approx(2.0 * math.pi / 1000.0)
    theta_qga = 1000.0 * theta / (2.0 * math.pi)
    phi_qga = 1000.0 * phi / (2.0 * math.pi)
    assert theta == pytest.approx(2.0 * math.pi * theta_qga / 1000.0)
    assert phi == pytest.approx(2.0 * math.pi * phi_qga / 1000.0)
    assert RAD_PER_QGA**2 == pytest.approx((2.0 * math.pi / 1000.0) ** 2)


def test_l_theta_l_phi_nonnegative_and_phi_periodicity() -> None:
    theta = jnp.array(math.pi / 2.0)
    phi = jnp.array(0.3)
    assert float(l_theta(theta)) >= 0.0
    assert float(l_phi(theta, phi)) >= 0.0
    assert float(l_phi(theta, phi)) == pytest.approx(float(l_phi(theta, phi + 2.0 * math.pi)))
    assert float(l_phi(theta, phi)) == pytest.approx(float(l_phi(theta, phi - 2.0 * math.pi)))


def test_poles_and_phi_undefined_at_poles() -> None:
    north = 0.0
    south = math.pi
    equator = math.pi / 2.0

    assert float(l_phi(north, 0.1)) == pytest.approx(0.0)
    assert float(l_phi(north, 0.1)) == pytest.approx(float(l_phi(north, 2.3)))
    assert float(l_phi(south, 0.1)) == pytest.approx(0.0)
    assert float(l_phi(south, 0.1)) == pytest.approx(float(l_phi(south, 2.3)))

    north_phi0 = float(e_total(jnp.array([north, 0.0]), 1.0, 1.0))
    north_phi1 = float(e_total(jnp.array([north, 1.7]), 1.0, 1.0))
    south_phi0 = float(e_total(jnp.array([south, 0.0]), 1.0, 1.0))
    south_phi1 = float(e_total(jnp.array([south, 1.7]), 1.0, 1.0))
    assert north_phi0 == pytest.approx(north_phi1)
    assert south_phi0 == pytest.approx(south_phi1)

    assert e_h(jnp.array([north, 0.0])) == pytest.approx(0.5)  # synthetic H_Z term only
    assert e_h(jnp.array([south, 0.0])) == pytest.approx(-0.5)
    assert e_h(jnp.array([equator, 0.0])) == pytest.approx(1.0)

    qg_z_north = math.cos(north)
    qg_z_south = math.cos(south)
    qg_z_equator = math.cos(equator)
    assert qg_z_north == pytest.approx(1.0)
    assert qg_z_south == pytest.approx(-1.0)
    assert qg_z_equator == pytest.approx(0.0)
    assert 1000.0 * qg_z_north == pytest.approx(1000.0)
    assert 1000.0 * qg_z_south == pytest.approx(-1000.0)
    assert 1000.0 * qg_z_equator == pytest.approx(0.0)


def test_baseline_convergence_recovers_e_h_and_regularized_convergence_is_separate() -> None:
    baseline = run_convergence(0.0, 0.0, [0.03, math.pi - 0.04], steps=500)
    regularized = run_convergence(0.05, 0.05, [0.03, math.pi - 0.04], steps=500)

    assert baseline["diverged"] is False
    assert baseline["iterations_to_grad_tol"] is not None
    assert baseline["E_total_final_ha"] == pytest.approx(baseline["E_H_final_ha"])
    assert baseline["E_total_final_mha"] == pytest.approx(baseline["E_H_final_mha"])
    assert baseline["E_total_final_mha"] == pytest.approx(baseline["E_total_final_ha"] * HA_TO_MHA)

    assert regularized["diverged"] is False
    assert regularized["iterations_to_grad_tol"] is not None
    assert regularized["E_total_final_ha"] != pytest.approx(regularized["E_H_final_ha"])
    assert regularized["E_total_final_mha"] == pytest.approx(regularized["E_total_final_ha"] * HA_TO_MHA)
    assert regularized["E_H_final_mha"] == pytest.approx(regularized["E_H_final_ha"] * HA_TO_MHA)
    assert regularized["m_qg_is_mHa"] is False

    # No invented external reference, chemical accuracy, V_0, h_pqrs, or advantage claim.
    assert baseline["E_ref_ha"] is None
    assert regularized["E_ref_ha"] is None
    assert regularized["E_ref_mha"] is None
