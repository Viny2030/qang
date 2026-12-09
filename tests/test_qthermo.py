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


def test_quantum_otto_qg_mqg_work_heat_and_entropy():
    kB = 1.0
    Tc, Th = 1.0, 2.0
    omega_c, omega_h = 1.0, 1.5
    m_c = 1000.0 * math.tanh(omega_c / (2.0 * kB * Tc))
    m_h = 1000.0 * math.tanh(omega_h / (2.0 * kB * Th))
    p1_c = (1.0 - m_c / 1000.0) / 2.0
    p1_h = (1.0 - m_h / 1000.0) / 2.0
    delta_p1 = p1_h - p1_c
    Q_h = omega_h * delta_p1
    Q_c_out = omega_c * delta_p1
    W_out = Q_h - Q_c_out
    Q_c = -Q_c_out
    W_on = -W_out
    Sigma = Q_c_out / Tc - Q_h / Th
    delta_m_qg = m_c - m_h

    out = T.quantum_otto(omega_c, omega_h, Tc, Th, k_B=kB)
    assert out["m_c"] == pytest.approx(m_c)
    assert out["m_h"] == pytest.approx(m_h)
    assert out["m_c_minus_m_h_mqg"] == pytest.approx(delta_m_qg)
    assert out["Q_h"] == pytest.approx(Q_h)
    assert out["Q_c_out"] == pytest.approx(Q_c_out)
    assert out["Q_c"] == pytest.approx(Q_c)
    assert out["W_on"] == pytest.approx(W_on)
    assert out["W_out"] == pytest.approx(W_out)
    assert out["Q_h"] == pytest.approx(omega_h * delta_m_qg / 2000.0)
    assert out["Q_c_out"] == pytest.approx(omega_c * delta_m_qg / 2000.0)
    assert out["W_out"] == pytest.approx((omega_h - omega_c) * delta_m_qg / 2000.0)
    assert out["Q_h"] + out["Q_c"] + out["W_on"] == pytest.approx(0.0)
    assert out["W_out"] + out["Q_c_out"] == pytest.approx(out["Q_h"])
    assert out["eta"] == pytest.approx(1.0 - omega_c / omega_h)
    assert out["eta"] <= out["eta_carnot"]
    assert out["eta_carnot"] == pytest.approx(1.0 - Tc / Th)
    assert out["Sigma"] == pytest.approx(Sigma)
    assert out["Sigma"] >= -1e-12
    assert out["conditions"]["m_c_gt_m_h"]
    assert out["conditions"]["omega_c_over_T_c_gt_omega_h_over_T_h"]
    assert out["engine"]


def test_quantum_carnot_reversible_cycle():
    Tc, Th, Q_h = 1.0, 2.0, 3.0
    Q_c_out = Q_h * Tc / Th
    W_out = Q_h - Q_c_out
    out = T.quantum_carnot(Tc, Th, Q_h=Q_h)
    assert out["Q_c_out"] == pytest.approx(Q_c_out)
    assert out["W_out"] == pytest.approx(W_out)
    assert out["W_out"] == pytest.approx(Q_h * (1.0 - Tc / Th))
    assert out["Q_c_out"] / Tc == pytest.approx(Q_h / Th)
    assert out["Q_h"] - out["Q_c_out"] - out["W_out"] == pytest.approx(0.0)
    assert out["Q_h"] + out["Q_c"] + out["W_on"] == pytest.approx(0.0)
    assert out["eta"] == pytest.approx(1.0 - Tc / Th)
    assert out["Sigma"] == pytest.approx(0.0)
    assert out["Sigma_bits"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        T.quantum_carnot(Th, Tc)


def test_ergotropy_qubit_qg_mqg_qga_and_limit():
    omega = 1.7
    out = T.ergotropy_qubit(omega, qg_z=0.6, r=1.0)
    assert out["W_erg"] == pytest.approx(0.2 * omega)
    assert out["E"] == pytest.approx(0.2 * omega)
    assert out["E_pass"] == pytest.approx(0.0)
    assert out["E_pass"] + out["W_erg"] == pytest.approx(out["E"])
    assert out["W_erg"] == pytest.approx(0.5 * omega * (1.0 - 0.6))
    assert out["W_erg"] == pytest.approx(omega * (out["m_r"] - out["m_qg"]) / 2000.0)
    assert out["m_qg"] == pytest.approx(600.0)
    assert out["m-qg"] == pytest.approx(600.0)
    assert out["m_z"] == pytest.approx(600.0)
    assert out["m_r"] == pytest.approx(1000.0)
    assert out["qg_Z"] == pytest.approx(0.6)
    assert out["eta_erg_r"] == pytest.approx(T.ergotropy_fraction_qga(0.6, 1.0))
    assert out["eta_erg_stored"] == pytest.approx(1.0)

    pure_theta = math.acos(0.6)
    theta_qga = 1000.0 * pure_theta / (2.0 * math.pi)
    assert out["W_erg"] == pytest.approx(omega * math.sin(math.pi * theta_qga / 1000.0) ** 2)

    diagonal = T.ergotropy_qubit(omega, qg_z=0.6, r=0.6)
    assert diagonal["W_erg"] == pytest.approx(0.0)
    assert diagonal["E_pass"] + diagonal["W_erg"] == pytest.approx(diagonal["E"])
    assert diagonal["m-qg"] == out["m-qg"]
    assert diagonal["W_erg"] != out["W_erg"]

    inverted = T.ergotropy_qubit(omega, qg_z=-1.0, r=1.0)
    assert inverted["W_erg"] == pytest.approx(omega)
    assert T.ergotropy_qubit(omega, qg_z=1.0, r=1.0)["W_erg"] == pytest.approx(0.0)
    assert T.ergotropy_qubit(omega, qg_z=0.0, r=0.0)["W_erg"] == pytest.approx(0.0)
    assert T.ergotropy_qubit(omega, qg_z=0.0, r=1.0)["W_erg"] == pytest.approx(omega / 2.0)


def test_qg_Z_mqg_alone_does_not_determine_ergotropy_and_no_gain():
    qg_z = 0.6
    m_qg = 1000.0 * qg_z
    a = T.ergotropy_qubit(1.0, qg_z, r=1.0)
    b = T.ergotropy_qubit(1.0, qg_z, r=qg_z)
    assert a["m-qg"] == b["m-qg"] == m_qg
    assert a["E"] == b["E"]
    assert a["W_erg"] != b["W_erg"]
    assert a["m_r"] != b["m_r"]

    # No `measured gain`, `mixed`, `against`, `not adopted`, `unverified`, or
    # `no gain` promotion: qg/m-qg/qga/qg_S unit renaming does not create work.


def test_thermo_modules_are_public():
    assert qang.qthermo is T
    assert qang.qthermo_geom is G
