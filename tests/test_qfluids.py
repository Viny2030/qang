"""Tests for qang.qfluids (hidrodinámica cuántica en unidades qg)."""

import numpy as np
import pytest

import qang
from qang import qfluids as F


def test_navier_stokes_step_shapes_and_types():
    n = 8
    omega = np.zeros((n, n))
    psi = np.zeros((n, n))
    omega[3, 3] = 1.0
    omega_new, psi_new = F.navier_stokes_2d_step(omega, psi, nu=0.1, dt=0.01, dx=0.1, dy=0.1)
    assert omega_new.shape == (n, n)
    assert psi_new.shape == (n, n)
    assert np.all(np.isfinite(omega_new))
    assert np.all(np.isfinite(psi_new))


def test_navier_stokes_invalid_inputs_raise():
    omega = np.zeros((4, 4))
    psi = np.zeros((4, 4))
    with pytest.raises(ValueError):
        F.navier_stokes_2d_step(omega, psi, nu=-0.1, dt=0.01, dx=0.1, dy=0.1)
    with pytest.raises(ValueError):
        F.navier_stokes_2d_step(omega, np.zeros((3, 3)), nu=0.1, dt=0.01, dx=0.1, dy=0.1)


def test_incompressible_projection_shapes_and_finite():
    n = 6
    x = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, x)
    u = np.sin(X)
    v = np.cos(Y)
    u_new, v_new = F.incompressible_projection(u, v, 0.1, 0.1)
    assert u_new.shape == (n, n)
    assert v_new.shape == (n, n)
    assert np.all(np.isfinite(u_new))
    assert np.all(np.isfinite(v_new))


def test_incompressible_projection_reduces_interior_divergence():
    """El proyector Helmholtz-Hodge debe bajar la divergencia interior."""
    n = 16
    axis = np.arange(n) * 0.1
    u = np.sin(axis)[:, None] * np.cos(axis)[None, :]
    v = np.cos(axis)[:, None] * np.sin(axis)[None, :]
    before = np.abs(np.gradient(u, 0.1, axis=1) + np.gradient(v, 0.1, axis=0))[2:-2, 2:-2].max()
    u_new, v_new = F.incompressible_projection(u, v, 0.1, 0.1)
    after = np.abs(np.gradient(u_new, 0.1, axis=1) + np.gradient(v_new, 0.1, axis=0))[2:-2, 2:-2].max()
    assert after < before / 5.0, (before, after)


def test_poisson_solver_residual_is_small():
    """_solve_poisson_2d resuelve ∇²ψ = s con error de red pequeño."""
    n = 16
    axis = np.arange(n) * 0.1
    source = np.sin(axis)[:, None] * np.sin(axis)[None, :]
    psi = F._solve_poisson_2d(source, 0.1, 0.1)
    lap = (
        np.gradient(np.gradient(psi, 0.1, axis=1), 0.1, axis=1)
        + np.gradient(np.gradient(psi, 0.1, axis=0), 0.1, axis=0)
    )
    assert np.abs(lap - source)[2:-2, 2:-2].max() < 0.1 * np.abs(source).max()



def test_incompressible_projection_invalid_inputs():
    u = np.ones((4, 4))
    v = np.zeros((4, 4))
    with pytest.raises(ValueError):
        F.incompressible_projection(u, np.zeros((3, 3)), 0.1, 0.1)


def test_vorticity_and_energy():
    n = 5
    u = np.ones((n, n))
    v = np.zeros((n, n))
    omega = F.vorticity(u, v, 0.1, 0.1)
    assert np.allclose(omega, 0.0)
    K = F.kinetic_energy_qg(u, v, rho=1.0)
    assert K == pytest.approx(0.5)


def test_temperature_and_pressure_reading():
    T = np.full((4, 4), 300.0)
    qg_T = F.temperature_reading_qg(T, T_ref=300.0)
    assert qg_T == pytest.approx(0.0)
    T_hot = np.full((4, 4), 600.0)
    qg_T_hot = F.temperature_reading_qg(T_hot, T_ref=300.0)
    assert qg_T_hot == pytest.approx(300.0 / 900.0)  # (600-300)/(600+300) = 1/3
    p = np.full((4, 4), 1.0e5)
    qg_p = F.pressure_reading_qg(p, p_ref=1.0e5)
    assert qg_p == pytest.approx(0.0)


def test_heat_equation_step():
    T = np.zeros((5, 5))
    T[2, 2] = 1.0
    T_new = F.heat_equation_step(T, alpha=0.1, dt=0.01, dx=0.1, dy=0.1)
    assert T_new.shape == (5, 5)
    assert np.all(np.isfinite(T_new))


def test_acoustic_wave_step():
    n = 4
    p = np.zeros((n, n))
    vx = np.zeros((n, n))
    vy = np.zeros((n, n))
    p_new, vx_new, vy_new = F.acoustic_wave_step(p, vx, vy, c=1.0, dt=0.01, dx=0.1, dy=0.1)
    assert p_new.shape == (n, n)
    assert vx_new.shape == (n, n)
    assert vy_new.shape == (n, n)


def test_shot_noise_and_shots_for_resolution():
    sigma = F.shot_noise_milliqang_fluid(0.0, 10000)
    assert sigma == pytest.approx(1000.0 / 100.0)
    sigma_pole = F.shot_noise_milliqang_fluid(1.0, 10000)
    assert sigma_pole == pytest.approx(0.0)
    n = F.shots_for_resolution_fluid(10.0, 0.0)
    assert n == pytest.approx(10000.0)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        F.shot_noise_milliqang_fluid(1.5, 1000)
    with pytest.raises(ValueError):
        F.shots_for_resolution_fluid(0.0, 0.5)
    with pytest.raises(ValueError):
        F.temperature_reading_qg(np.array([1.0]), T_ref=0.0)
