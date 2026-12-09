"""FMO single-excitation scaffolding in NumPy; no verified FMO numerical claims.

Units
-----
Hamiltonian inputs are in ``cm^-1``.  ``hamiltonian_1ex_rad_fs`` returns a
Hamiltonian in ``rad/fs``.  Site energies ``epsilon`` and off-diagonal coupling
matrix ``V`` are explicit inputs; no Adolphs--Renger/FMO matrix is invented.

The implemented noise model is only local pure dephasing in the seven-site
single-excitation sector::

    L_i = sqrt(Gamma_phi / 2) * Z_i^P1
    Z_i^P1 = I - 2 |1_i><1_i|
    D[Z_i]rho = Z_i rho Z_i - rho

``Z_i^P1`` is the restriction of full-site ``Z_i`` to the single-excitation
sector.  It is not a claim that ENAQT, thermal bath, sink, recombination,
non-Markovian or HEOM dynamics are implemented.  No ``measured gain`` result is
produced.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

N_SITES = 7
CM_INV_TO_RAD_PER_FS = 1.8836516e-4
CM_INV_TO_QGA_PER_FS = 0.0299792458
QGA_PER_TURN = 1000.0

__all__ = [
    "CM_INV_TO_QGA_PER_FS",
    "CM_INV_TO_RAD_PER_FS",
    "N_SITES",
    "QGA_PER_TURN",
    "conditional_weight1",
    "hamiltonian_1ex_rad_fs",
    "pure_dephasing_rhs",
    "rho0_site",
    "weight1_filter",
]


def _real_vector(value: Sequence[float] | np.ndarray, name: str, n: int) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _real_matrix(value: Sequence[Sequence[float]] | np.ndarray, name: str, n: int) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (n, n):
        raise ValueError(f"{name} must have shape ({n}, {n}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def hamiltonian_1ex_rad_fs(
    epsilon_cm_inv: Sequence[float] | np.ndarray,
    V_cm_inv: Sequence[Sequence[float]] | np.ndarray,
    *,
    n_sites: int = N_SITES,
) -> np.ndarray:
    """Return real symmetric single-excitation Hamiltonian in ``rad/fs``.

    ``epsilon_cm_inv`` contains diagonal site energies ``epsilon_i``.
    ``V_cm_inv`` contains off-diagonal couplings ``V_ij``; its diagonal must be
    zero because diagonal energies are supplied separately.  Both diagonal and
    off-diagonal output energies are converted from ``cm^-1`` with the repo
    conversion constant ``CM_INV_TO_RAD_PER_FS``.

    ``n_sites=7`` is the FMO-7 scaffold, but any positive symmetric matrix is
    accepted for synthetic tests; callers must not treat synthetic inputs as
    verified FMO parameters.
    """
    if n_sites < 1:
        raise ValueError("n_sites must be positive")
    epsilon = _real_vector(epsilon_cm_inv, "epsilon_cm_inv", n_sites)
    V = _real_matrix(V_cm_inv, "V_cm_inv", n_sites)
    if not np.allclose(V, V.T, rtol=1e-12, atol=1e-12):
        raise ValueError("V_cm_inv must be symmetric")
    if not np.allclose(np.diag(V), 0.0, rtol=0.0, atol=1e-12):
        raise ValueError("V_cm_inv diagonal must be zero; supply epsilon_cm_inv separately")

    H_cm_inv = np.diag(epsilon)
    off_diagonal = ~np.eye(n_sites, dtype=bool)
    H_cm_inv[off_diagonal] = V[off_diagonal]
    return H_cm_inv * CM_INV_TO_RAD_PER_FS


def rho0_site(site: int = 0, n_sites: int = N_SITES) -> np.ndarray:
    """Return ``rho0 = |1_site><1_site|`` in the single-excitation sector.

    ``site`` is zero-based.  The physical recommendation ``|1_1>`` corresponds
    to ``site=0``; it is not a claim that repo-verified FMO uses that initial
    state.
    """
    if not 0 <= site < n_sites:
        raise ValueError("site out of range")
    rho = np.zeros((n_sites, n_sites), dtype=complex)
    rho[site, site] = 1.0
    return rho


def pure_dephasing_rhs(
    rho: np.ndarray,
    H_rad_fs: np.ndarray,
    gamma_phi_fs_inv: float,
) -> np.ndarray:
    """Return ``drho/dt`` for local pure dephasing in single-excitation FMO.

    ``gamma_phi_fs_inv`` is ``Gamma_phi`` in ``fs^-1``.  No ``Gamma_1``,
    ``Gamma_sink``, ``Gamma_recomb``, ``Gamma_in``, ``Gamma_out``, thermal bath,
    reaction-center injection, recombination, or sink terms are added.  Since
    ``Z_i† Z_i = I``, each local Lindblad term reduces to
    ``(Gamma_phi / 2) * (Z_i rho Z_i - rho)`` after inserting
    ``L_i = sqrt(Gamma_phi / 2) * Z_i``.
    """
    rho_arr = np.asarray(rho, dtype=complex)
    H = np.asarray(H_rad_fs, dtype=complex)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError("H_rad_fs must be a square matrix")
    n = H.shape[0]
    if rho_arr.shape != (n, n):
        raise ValueError(f"rho must have shape ({n}, {n}), got {rho_arr.shape}")
    if not np.all(np.isfinite(rho_arr.real)) or not np.all(np.isfinite(rho_arr.imag)):
        raise ValueError("rho must contain only finite values")
    if not np.all(np.isfinite(H.real)) or not np.all(np.isfinite(H.imag)):
        raise ValueError("H_rad_fs must contain only finite values")
    if not np.isfinite(gamma_phi_fs_inv) or gamma_phi_fs_inv < 0.0:
        raise ValueError("gamma_phi_fs_inv must be finite and non-negative")

    identity = np.eye(n, dtype=complex)
    result = -1j * (H @ rho_arr - rho_arr @ H)
    for i in range(n):
        projector = np.zeros((n, n), dtype=complex)
        projector[i, i] = 1.0
        Z_i = identity - 2.0 * projector
        result = result + (gamma_phi_fs_inv / 2.0) * (Z_i @ rho_arr @ Z_i - rho_arr)
    return result


def weight1_filter(rho_full: np.ndarray, *, n_qubits: int = N_SITES) -> dict[str, float]:
    """Project/filter a full ``2**n_qubits`` density matrix onto Hamming weight 1.

    Returns total ``P_keep`` acceptance for the weight-1 sector, ``P_loss``,
    ``P_N0``, ``P_N1``, ``P_Ngt1`` and conditional ``P_N1_given_keep``.  Use
    ``conditional_weight1`` when the renormalized matrix ``rho_S`` is needed.
    No shot counts (``n_total``, ``n_control``, ``n_runs``, ``n_invalid``,
    ``n_shots``, ``n_i``, ``n_pw0``, ``n_kept``), transport efficiency ``eta``,
    ``t*`` or measured gain are inferred.
    """
    summary = conditional_weight1(rho_full, n_qubits=n_qubits)
    return {k: v for k, v in summary.items() if k != "rho_S"}


def conditional_weight1(rho_full: np.ndarray, *, n_qubits: int = N_SITES) -> dict[str, object]:
    """Return renormalized weight-1 conditional state plus total probabilities.

    ``P_keep`` = probability in weight-1; conditional target efficiencies must
    not be confused with total efficiencies.  Conditional renormalization
    requires ``P_keep > 0``.  No result is emitted when ``P_keep == 0``.
    """
    if n_qubits < 1:
        raise ValueError("n_qubits must be positive")
    dim = 1 << n_qubits
    rho = np.asarray(rho_full, dtype=complex)
    if rho.shape != (dim, dim):
        raise ValueError(f"rho_full must have shape ({dim}, {dim}), got {rho.shape}")
    if not np.all(np.isfinite(rho.real)) or not np.all(np.isfinite(rho.imag)):
        raise ValueError("rho_full must contain only finite values")

    diagonal = np.real(np.diag(rho))
    idx = np.array([k for k in range(dim) if bin(k).count("1") == 1], dtype=int)
    P_N0 = float(diagonal[0])
    P_N1 = float(np.sum(diagonal[idx]))
    P_Ngt1 = float(sum(diagonal[k] for k in range(dim) if bin(k).count("1") > 1))
    P_total = P_N0 + P_N1 + P_Ngt1
    P_keep = P_N1
    P_loss = 1.0 - P_keep if np.isclose(P_total, 1.0, atol=1e-10) else P_N0 + P_Ngt1

    if P_keep <= 0.0:
        raise ValueError("P_keep == 0; conditional renormalization undefined")
    sub = rho[np.ix_(idx, idx)]
    rho_S = sub / P_keep
    return {
        "P_keep": P_keep,
        "P_loss": float(P_loss),
        "P_N0": P_N0,
        "P_N1": P_N1,
        "P_N1_given_keep": 1.0,
        "P_Ngt1": P_Ngt1,
        "P_total": float(P_total),
        "n_weight1": int(len(idx)),
        "rho_S": rho_S,
    }
