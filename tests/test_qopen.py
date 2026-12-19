"""Regression tests for qang.qopen (Lindblad in qg observables)."""

import math

import numpy as np
import pytest

from qang.qga import qga_from_radians
from qang.qopen import (
    amplitude_damping_jump,
    bloch,
    dephasing_jump,
    evolve,
    hamiltonian_z,
    lindblad_rhs,
    qg_readings,
    qg_reading_state,
    trajectory_ensemble,
    trajectory_step,
)


def _pure(ket):
    ket = np.asarray(ket, dtype=complex).reshape(2, 1)
    return ket @ ket.conj().T


def _plus():
    return _pure(np.asarray([1, 1]) / np.sqrt(2))


def test_amplitude_damping_from_excited_exact():
    gamma = 0.4
    t_max = 4.0
    history = evolve(_pure([0, 1]), np.zeros((2, 2)), amplitude_damping_jump(gamma), t_max, 400)
    qz = float(np.real(np.trace(history[-1] @ np.array([[1, 0], [0, -1]]))))
    assert abs(qz - (1.0 - 2.0 * math.exp(-gamma * t_max))) < 1e-9


def test_amplitude_damping_from_plus_exact():
    gamma = 0.25
    history = evolve(_plus(), np.zeros((2, 2)), amplitude_damping_jump(gamma), 3.0, 300)
    assert abs(qg_readings(history[-1])["qg_z"] - (1.0 - math.exp(-3.0 * gamma))) < 1e-9


def test_dephasing_preserves_qg_z_and_qg_s():
    gamma = 0.7
    history = evolve(_plus(), np.zeros((2, 2)), dephasing_jump(gamma), 3.0, 300)
    first, last = qg_readings(history[0]), qg_readings(history[-1])
    assert abs(first["qg_z"]) < 1e-10 and abs(last["qg_z"]) < 1e-10
    assert abs(last["qg_s"] - 1.0) < 1e-10
    assert abs(last["transverse"] - math.exp(-3.0 * gamma)) < 1e-9
    assert last["azimuth_qga"] == pytest.approx(0.0, abs=1e-8)


def test_hamiltonian_azimuth_precession():
    omega, t_max = 2.1, 0.37
    history = evolve(_plus(), hamiltonian_z(omega), [], t_max, 200)
    phase = qg_readings(history[-1])["azimuth_qga"]
    expected = qga_from_radians((omega * t_max) % (2 * math.pi))
    assert abs(phase - expected) < 1e-6


def test_trace_positivity_and_mixed_entropy():
    jumps = amplitude_damping_jump(0.3) + dephasing_jump(0.2)
    history = evolve(_plus(), hamiltonian_z(0.5), jumps, 2.0, 200)
    for rho in history:
        assert abs(np.trace(rho) - 1.0) < 1e-9
        assert np.linalg.eigvalsh((rho + rho.conj().T) / 2).min() > -1e-10
    final = qg_readings(history[-1])
    assert final["purity"] < 1.0
    assert final["von_neumann_entropy"] > 0.0


def test_trajectory_ensemble_matches_master_mean():
    gamma, t_max = 0.4, 2.0
    ensemble = trajectory_ensemble(
        [0, 1], np.zeros((2, 2)), amplitude_damping_jump(gamma), t_max, 800, 600, seed=7
    )
    expected = 1.0 - 2.0 * math.exp(-gamma * t_max)
    assert abs(ensemble["qg_z"] - expected) < 0.05
    assert ensemble["n_trajectories"] == 600 and ensemble["seed"] == 7


def test_trajectory_step_is_normalized_and_seeded():
    rng_a = np.random.default_rng(3)
    rng_b = np.random.default_rng(3)
    ket_a, jump_a = trajectory_step([1, 0], np.zeros((2, 2)), dephasing_jump(0.5), 0.01, rng_a)
    ket_b, jump_b = trajectory_step([1, 0], np.zeros((2, 2)), dephasing_jump(0.5), 0.01, rng_b)
    assert np.allclose(ket_a, ket_b) and jump_a == jump_b
    assert abs(np.linalg.norm(ket_a) - 1.0) < 1e-12


def test_bloch_and_validation():
    qx, qy, qz = bloch(_plus())
    assert (qx, qy, qz) == pytest.approx((1.0, 0.0, 0.0), abs=1e-12)
    assert qg_reading_state([0, 1])["azimuth_qga"] is None
    with pytest.raises(ValueError):
        lindblad_rhs(np.zeros((3, 3)), np.zeros((2, 2)), [])
    with pytest.raises(ValueError):
        amplitude_damping_jump(-0.1)
    with pytest.raises(ValueError):
        evolve(_pure([1, 0]), np.zeros((2, 2)), [], 1.0, 0)
