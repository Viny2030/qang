from __future__ import annotations

import math

import numpy as np
import pytest

from qang.channels import amplitude_damping, apply_kraus, qg_after


def _assert_cptp(kraus: list[np.ndarray]) -> None:
    completeness = sum(K.conj().T @ K for K in kraus)
    assert np.allclose(completeness, np.eye(2), atol=1e-12)


def test_amplitude_damping_is_cptp_and_reduces_p1() -> None:
    gamma = 0.25
    kraus = amplitude_damping(gamma)
    _assert_cptp(kraus)

    rho1 = np.array([[0, 0], [0, 1]], dtype=complex)
    out = apply_kraus(kraus, rho1)
    assert math.isclose(float(np.trace(out).real), 1.0, abs_tol=1e-12)
    assert np.allclose(out, out.conj().T, atol=1e-12)
    assert np.linalg.eigvalsh(out).min() >= -1e-12

    p1 = float(out[1, 1].real)
    assert math.isclose(p1, 1.0 - gamma, abs_tol=1e-12)


def test_amplitude_damping_qg_affine() -> None:
    gamma = 0.25
    kraus = amplitude_damping(gamma)
    r = np.array([0.4, 0.3, -0.2])
    out = qg_after(kraus, r)
    assert np.allclose(out[:2], math.sqrt(1.0 - gamma) * r[:2], atol=1e-12)
    assert math.isclose(out[2], (1.0 - gamma) * r[2] + gamma, abs_tol=1e-12)

    p1 = 0.3
    qg_z = 1.0 - 2.0 * p1
    qg_z_out = (1.0 - gamma) * qg_z + gamma
    p1_out = 0.5 * (1.0 - qg_z_out)
    assert math.isclose(p1_out, (1.0 - gamma) * p1, abs_tol=1e-12)


def test_t1_plus_PK_kept_and_no_native_in_sector_filter() -> None:
    pytest.importorskip("jax")
    from qang.qchem import apply_t1_all, sector_projector

    n = 2
    gamma = 0.25
    N = np.diag([0, 1, 1, 2])
    P_K = sector_projector(N, [1])
    assert np.allclose(P_K @ P_K, P_K, atol=1e-12)
    assert np.allclose(P_K.conj().T, P_K, atol=1e-12)

    rho = np.zeros((4, 4), dtype=complex)
    rho[1, 1] = 1.0  # |01>, w=1=K
    rho_t1 = apply_t1_all(rho, gamma, n=n)
    assert math.isclose(float(np.trace(rho_t1).real), 1.0, abs_tol=1e-12)

    filtered = P_K @ rho_t1 @ P_K
    kept = float(np.trace(filtered).real)
    assert math.isclose(kept, 1.0 - gamma, abs_tol=1e-12)
    assert 0.0 < kept <= 1.0

    N_shots = 100
    N_eff = N_shots * kept
    assert math.isclose(N_eff, N_shots * (1.0 - gamma), abs_tol=1e-12)

    # Filtering does not correct in-sector errors; it only projects onto w=K.
    rho_in_sector = np.zeros((4, 4), dtype=complex)
    rho_in_sector[2, 2] = 1.0  # |10>, w=1=K but not the same basis state
    kept_in_sector = float(np.trace(P_K @ rho_in_sector @ P_K).real)
    assert math.isclose(kept_in_sector, 1.0, abs_tol=1e-12)
