"""Contract checks for external `radiation`; no new qang emission model."""

from __future__ import annotations

import math

import pytest

from examples.radiation import (
    conditional_malus_reduction,
    normalization_check,
    nonnegativity_conditions,
    p1_excited,
    radiation,
)


def test_radiation_formula_and_p1() -> None:
    theta = 0.4
    phi = 0.7
    N = 2.5
    alpha = -0.2
    p1 = p1_excited(theta)
    assert p1 == pytest.approx(math.sin(theta / 2.0) ** 2)
    assert radiation(theta, phi, N, alpha) == pytest.approx(N * (p1 + alpha * math.cos(phi)))
    assert radiation(theta, phi, N, alpha, p1=p1) == pytest.approx(N * (p1 + alpha * math.cos(phi)))
    assert 0.0 <= p1 <= 1.0
    p0 = 1.0 - p1
    qg_z = math.cos(theta)
    assert p0 == pytest.approx((1.0 + qg_z) / 2.0)
    assert p1 == pytest.approx((1.0 - qg_z) / 2.0)
    assert p0 + p1 == pytest.approx(1.0)
    assert qg_z == pytest.approx(1.0 - 2.0 * p1)
    m_qg = 1000.0 * qg_z
    assert m_qg == pytest.approx(1000.0 * (1.0 - 2.0 * p1))  # m-qg reading, not mHa
    assert m_qg != pytest.approx(p1)


def test_N_alpha_phi_theta_scaling_and_periodicity() -> None:
    theta = 0.8
    phi = 0.3
    N = 1.4
    alpha = 0.2
    p1 = p1_excited(theta)
    base = radiation(theta, phi, N, alpha, p1=p1)
    assert radiation(theta, phi, 2.0 * N, alpha, p1=p1) == pytest.approx(2.0 * base)
    assert radiation(theta, phi, N, 0.0, p1=p1) == pytest.approx(N * p1)
    assert radiation(theta, phi, N, 0.0, p1=p1) == pytest.approx(radiation(theta, phi + 1.0, N, 0.0, p1=p1))
    assert radiation(theta, phi, N, alpha, p1=p1) == pytest.approx(
        radiation(theta, phi + 2.0 * math.pi, N, alpha, p1=p1)
    )
    assert radiation(theta, phi, N, alpha, p1=p1) == pytest.approx(
        radiation(theta, phi - 2.0 * math.pi, N, alpha, p1=p1)
    )
    assert p1_excited(theta + 2.0 * math.pi) == pytest.approx(p1)


def test_poles_and_equator() -> None:
    north = 0.0
    south = math.pi
    equator = math.pi / 2.0
    assert p1_excited(north) == pytest.approx(0.0)
    assert p1_excited(south) == pytest.approx(1.0)
    assert p1_excited(equator) == pytest.approx(0.5)
    assert p1_excited(north) + p1_excited(south) == pytest.approx(1.0)

    assert math.cos(north) == pytest.approx(1.0)
    assert math.cos(south) == pytest.approx(-1.0)
    assert math.cos(equator) == pytest.approx(0.0)
    assert 1000.0 * math.cos(north) == pytest.approx(1000.0)
    assert 1000.0 * math.cos(south) == pytest.approx(-1000.0)
    assert 1000.0 * math.cos(equator) == pytest.approx(0.0)

    # Radiation azimuth phi in R need not be undefined just because Bloch phi_B is undefined.
    assert radiation(north, 0.0, 1.0, 0.5) != pytest.approx(radiation(north, math.pi, 1.0, 0.5))
    assert radiation(south, 0.0, 1.0, 0.5) != pytest.approx(radiation(south, math.pi, 1.0, 0.5))


def test_nonnegativity_is_conditional_not_assumed() -> None:
    assert radiation(0.0, math.pi, 1.0, 0.5) < 0.0
    assert radiation(0.0, 0.0, 1.0, -0.5) < 0.0
    assert radiation(math.pi, math.pi, 1.0, 1.5) < 0.0
    conditions = nonnegativity_conditions()
    assert any(value < 0.0 for value in conditions["counterexamples_with_N1"].values())
    assert "|alpha|<=1 alone does not guarantee R>=0" in conditions["note"]
    assert "global_full_sphere_alpha0_condition" in conditions

    pointwise = radiation(math.pi / 2.0, 0.0, 1.0, 0.25)
    assert pointwise >= 0.0


def test_chosen_normalization_identity_and_pointwise_separation() -> None:
    check = normalization_check(samples_theta=400, samples_phi=800)
    assert check["R_total_analytic_without_alpha_dependence"] == pytest.approx(1.0)
    assert check["R_total_residual_analytic"] == pytest.approx(0.0)
    assert check["R_total_numeric"] == pytest.approx(1.0, abs=1e-4)
    assert check["N_for_R_total_1_if_shape_total_2pi"] == pytest.approx(1.0 / (2.0 * math.pi))
    assert check["pointwise_nonnegative_sampled"] is False
    assert check["pointwise_min_sampled"] < 0.0


def test_conditional_verified_malus_reduction_not_general_radiation() -> None:
    check = conditional_malus_reduction(samples=128)
    assert check["conditional_match"] is True
    assert check["max_abs_diff"] < 1e-12
    assert check["general_match"] is False
    assert check["verified_model"] == "qang.polarization.malus_intensity"
    assert check["conditions"].startswith("p1=1/2; N=I0; alpha=1/2")


def test_disallowed_inferences_m_qg_mha_B_rho_V0_and_emission() -> None:
    from examples.radiation import run_checks

    results = run_checks()
    disallowed = results["disallowed_inferences"]
    for claim in ["m-qg=B", "m-qg=ρ", "m-qg=mHa", "m-qg=V_0", "m-qg no es mHa"]:
        assert claim in disallowed
    for claim in ["no paleomagnetismo", "no astronomía", "no NV", "no emission proof"]:
        if claim == "no emission proof":
            assert any(claim in item for item in disallowed)
        else:
            assert claim in disallowed
    assert results["emission_model"].startswith("not provided")
    assert results["polarization"].startswith("not determined by p1 alone")
