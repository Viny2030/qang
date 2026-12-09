from __future__ import annotations

import numpy as np
import pytest

from qang.qfmo import (
    CM_INV_TO_RAD_PER_FS,
    N_SITES,
    conditional_weight1,
    hamiltonian_1ex_rad_fs,
    pure_dephasing_rhs,
    rho0_site,
    weight1_filter,
)


def test_hamiltonian_1ex_accepts_explicit_symmetric_7x7_inputs() -> None:
    epsilon = np.arange(1.0, N_SITES + 1.0)
    V = np.zeros((N_SITES, N_SITES))
    V[0, 1] = V[1, 0] = -87.7  # synthetic check value, not verified FMO input
    V[2, 5] = V[5, 2] = 12.3

    H = hamiltonian_1ex_rad_fs(epsilon, V)

    assert H.shape == (7, 7)
    assert H.dtype == np.dtype(float)
    assert np.allclose(H, H.T)
    assert H[0, 0] == pytest.approx(epsilon[0] * CM_INV_TO_RAD_PER_FS)
    assert H[6, 6] == pytest.approx(epsilon[6] * CM_INV_TO_RAD_PER_FS)
    assert H[0, 1] == pytest.approx(-87.7 * CM_INV_TO_RAD_PER_FS)
    assert H[1, 0] == pytest.approx(H[0, 1])
    assert H[2, 5] == pytest.approx(12.3 * CM_INV_TO_RAD_PER_FS)
    assert H[5, 2] == pytest.approx(H[2, 5])
    assert H[0, 2] == 0.0


def test_hamiltonian_1ex_rejects_diagonal_double_counting_and_nonsymmetric_V() -> None:
    n = 7
    V = np.zeros((n, n))
    V[0, 0] = 1.0
    with pytest.raises(ValueError, match="diagonal must be zero"):
        hamiltonian_1ex_rad_fs(np.zeros(n), V)

    V = np.zeros((n, n))
    V[0, 1] = 1.0
    with pytest.raises(ValueError, match="symmetric"):
        hamiltonian_1ex_rad_fs(np.zeros(n), V)


def test_pure_dephasing_preserves_populations_trace_and_hermiticity() -> None:
    n = 7
    rho = np.diag([0.9, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0]).astype(complex)
    rho[0, 1] = rho[1, 0] = 0.05
    H = np.eye(n) * 0.01

    dot = pure_dephasing_rhs(rho, H + H.T, gamma_phi_fs_inv=0.2)
    dot_dephasing = pure_dephasing_rhs(rho, np.zeros_like(H), gamma_phi_fs_inv=0.2)

    assert np.isclose(np.trace(rho).real, 1.0)
    assert np.allclose(dot, dot.conj().T, atol=1e-12)
    assert np.trace(dot).real == pytest.approx(0.0, abs=1e-12)
    assert np.diag(dot_dephasing).real == pytest.approx(np.zeros(n), abs=1e-12)
    assert np.diag(dot_dephasing).imag == pytest.approx(np.zeros(n), abs=1e-12)


def test_pure_dephasing_coherence_rate_matches_local_DZ_factor() -> None:
    n = 7
    gamma_phi = 0.3
    rho = np.zeros((n, n), dtype=complex)
    rho[0, 1] = rho[1, 0] = 0.5
    rho[2, 2] = 1.0  # makes diagonal trace one; offdiagonal test is still linear

    dot = pure_dephasing_rhs(rho, np.zeros((n, n)), gamma_phi)

    # With L_i=sqrt(Gamma_phi/2) Z_i and seven-site P1 Z_i=I-2E_ii,
    # coherence rho_01 receives contributions from Z_1 and Z_2:
    # rho_dot_01 = -2 Gamma_phi rho_01 for this physical Hermitian component.
    assert dot[0, 1] == pytest.approx(-2.0 * gamma_phi * rho[0, 1])
    assert dot[1, 0] == pytest.approx(-2.0 * gamma_phi * rho[1, 0])

    # Coherences not sharing either dephased site are unaffected by those sites,
    # but all local sites together act; test an isolated linear component.
    rho_only = np.zeros((n, n), dtype=complex)
    rho_only[0, 1] = 1.0
    dot_only = pure_dephasing_rhs(rho_only, np.zeros((n, n)), gamma_phi)
    assert dot_only[0, 1] == pytest.approx(-2.0 * gamma_phi)


def test_pure_dephasing_rejects_negative_or_nonfinite_gamma() -> None:
    n = 7
    with pytest.raises(ValueError, match="non-negative"):
        pure_dephasing_rhs(rho0_site(0, n), np.zeros((n, n)), -1.0)
    with pytest.raises(ValueError, match="non-negative"):
        pure_dephasing_rhs(rho0_site(0, n), np.zeros((n, n)), float("nan"))


def test_weight1_filter_total_conditional_and_sector_probabilities() -> None:
    rho_full = np.zeros((4, 4), dtype=complex)
    rho_full[0, 0] = 0.1
    rho_full[1, 1] = 0.2
    rho_full[2, 2] = 0.2
    rho_full[3, 3] = 0.5
    rho_full[1, 2] = rho_full[2, 1] = 0.1

    result = conditional_weight1(rho_full, n_qubits=2)

    P_keep = 0.4
    assert result["P_keep"] == pytest.approx(P_keep)
    assert result["P_N1"] == pytest.approx(P_keep)
    assert result["P_N1_given_keep"] == pytest.approx(1.0)
    assert result["P_N0"] == pytest.approx(0.1)
    assert result["P_Ngt1"] == pytest.approx(0.5)
    assert result["P_total"] == pytest.approx(1.0)
    assert result["P_loss"] == pytest.approx(0.6)
    assert result["n_weight1"] == 2

    rho_S = result["rho_S"]
    assert isinstance(rho_S, np.ndarray)
    assert np.trace(rho_S).real == pytest.approx(1.0)
    assert rho_S[0, 0].real == pytest.approx(0.5)
    assert rho_S[1, 1].real == pytest.approx(0.5)
    assert rho_S[0, 1].real == pytest.approx(0.25)

    summary = weight1_filter(rho_full, n_qubits=2)
    assert "rho_S" not in summary
    assert summary["P_keep"] == pytest.approx(P_keep)
    # Conditional target fraction times acceptance equals total target fraction.
    conditional_target = rho_S[0, 0].real
    total_target = rho_full[1, 1].real
    assert P_keep * conditional_target == pytest.approx(total_target)


def test_weight1_filter_rejects_zero_acceptance_and_bad_shape() -> None:
    with pytest.raises(ValueError, match="P_keep == 0"):
        conditional_weight1(np.diag([1.0, 0.0, 0.0, 0.0]), n_qubits=2)
    with pytest.raises(ValueError, match="shape"):
        conditional_weight1(np.eye(3), n_qubits=2)
