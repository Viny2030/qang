"""Synthetic checks for `qang.qfmo`; no FMO experiment or measured gain.

Only explicit synthetic matrices are used.  FMO-7 remains `unverified` until
verified source parameters (V, epsilon, Gamma_phi, Gamma_1, Gamma_sink, t*,
delta, eta, P_keep, shot/run counts, seed, dataset, baseline, thresholds) are
supplied.  No `measured gain`, `mixed`, `no gain`, `against`, `not adopted`,
hardware, ENAQT, thermal, HEOM, or non-Markovian claim is made.

Run: python tools/verify_fmo_qg_symfilter.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qang.qfmo import (  # noqa: E402
    CM_INV_TO_RAD_PER_FS,
    N_SITES,
    conditional_weight1,
    hamiltonian_1ex_rad_fs,
    pure_dephasing_rhs,
    rho0_site,
    weight1_filter,
)

BACKEND = "numpy"
SEED: int | None = None
STATUS = "unverified"


def _check(name: str, condition: bool, failures: list[str]) -> None:
    if not condition:
        failures.append(name)


def main() -> int:
    failures: list[str] = []
    checks = 0

    def check(name: str, condition: bool) -> None:
        nonlocal checks
        checks += 1
        _check(name, bool(condition), failures)

    # Synthetic Hamiltonian checks; V_01=-87.7 here is not verified FMO input.
    epsilon = np.arange(1.0, N_SITES + 1.0)
    V = np.zeros((N_SITES, N_SITES))
    V[0, 1] = V[1, 0] = -87.7
    V[2, 4] = V[4, 2] = 11.0
    H = hamiltonian_1ex_rad_fs(epsilon, V)
    check("hamiltonian_shape_7x7", H.shape == (7, 7))
    check("hamiltonian_symmetric", np.allclose(H, H.T))
    check("hamiltonian_real", np.isrealobj(H))
    check("cm_inv_to_rad_per_fs", np.isclose(CM_INV_TO_RAD_PER_FS, 1.8836516e-4))
    check("diagonal_epsilon", np.allclose(np.diag(H), epsilon * CM_INV_TO_RAD_PER_FS))
    check("offdiagonal_V01", np.isclose(H[0, 1], -87.7 * CM_INV_TO_RAD_PER_FS))
    check("offdiagonal_V24", np.isclose(H[2, 4], 11.0 * CM_INV_TO_RAD_PER_FS))
    check("no_invented_extra_coupling", np.isclose(H[0, 2], 0.0))

    # Pure local dephasing checks on an explicitly synthetic state.
    n = N_SITES
    gamma_phi = 0.3
    rho = rho0_site(0, n)
    check("rho0_site1", np.isclose(rho[0, 0].real, 1.0) and np.isclose(np.trace(rho).real, 1.0))
    check("rho0_shape", rho.shape == (7, 7))

    H0 = np.zeros((n, n))
    dot = pure_dephasing_rhs(rho, H0, gamma_phi)
    check("dephasing_trace_preserved", np.isclose(np.trace(dot).real, 0.0, atol=1e-12))
    check("dephasing_populations_preserved", np.allclose(np.diag(dot), 0.0, atol=1e-12))
    check("dephasing_hermiticity", np.allclose(dot, dot.conj().T, atol=1e-12))

    # Physical rate check on a valid Hermitian trace-one state.
    rho_off = np.zeros((n, n), dtype=complex)
    rho_off[0, 1] = rho_off[1, 0] = 0.5
    rho_off[2, 2] = 1.0
    dot_rate = pure_dephasing_rhs(rho_off, H0, gamma_phi)
    check("dephasing_offdiag", np.allclose(dot_rate, dot_rate.conj().T, atol=1e-12))
    check("dephasing_rate", np.isclose(dot_rate[0, 1].real, -2.0 * gamma_phi * rho_off[0, 1].real, atol=1e-12))
    check("dephasing_rate_conjugate", np.isclose(dot_rate[1, 0].real, -2.0 * gamma_phi * rho_off[1, 0].real, atol=1e-12))

    # Weight-1 filtered vs conditional vs total checks on synthetic full state.
    rho_full = np.zeros((4, 4), dtype=complex)
    rho_full[0, 0] = 0.1
    rho_full[1, 1] = 0.2
    rho_full[2, 2] = 0.2
    rho_full[3, 3] = 0.5
    rho_full[1, 2] = rho_full[2, 1] = 0.1
    # Use n_qubits=2 for compact synthetic test; FMO n_qubits=7 checked above.
    filtered = conditional_weight1(rho_full, n_qubits=2)
    P_keep = float(filtered["P_keep"])  # type: ignore[arg-type]
    check("P_keep_total", np.isclose(P_keep, 0.4))
    check("P_N0", np.isclose(filtered["P_N0"], 0.1))  # type: ignore[arg-type]
    check("P_N1", np.isclose(filtered["P_N1"], P_keep))  # type: ignore[arg-type]
    check("P_Ngt1", np.isclose(filtered["P_Ngt1"], 0.5))  # type: ignore[arg-type]
    check("P_loss", np.isclose(filtered["P_loss"], 0.6))  # type: ignore[arg-type]
    check("P_N1_given_keep", np.isclose(filtered["P_N1_given_keep"], 1.0))  # type: ignore[arg-type]
    rho_S = filtered["rho_S"]
    check("conditional_renormalized", isinstance(rho_S, np.ndarray) and np.isclose(np.trace(rho_S).real, 1.0))  # type: ignore[union-attr]
    check(
        "conditional_total_split",
        isinstance(rho_S, np.ndarray) and np.isclose(P_keep * rho_S[0, 0].real, rho_full[1, 1].real),  # type: ignore[union-attr]
    )
    check("summary_omits_rho_S", "rho_S" not in weight1_filter(rho_full, n_qubits=2))

    # FMO P1-only trivial acceptance check, no FMO dynamics claim.
    rho_p1_full_dim = np.zeros((1 << N_SITES, 1 << N_SITES), dtype=complex)
    idx = [k for k in range(1 << N_SITES) if bin(k).count("1") == 1]
    for k in idx:
        rho_p1_full_dim[k, k] = 1.0 / N_SITES
    fmo_p1_filtered = conditional_weight1(rho_p1_full_dim, n_qubits=N_SITES)
    check("FMO7_P1_P_keep_one", np.isclose(fmo_p1_filtered["P_keep"], 1.0))  # type: ignore[arg-type]
    check("FMO7_P1_P_N0_zero", np.isclose(fmo_p1_filtered["P_N0"], 0.0))  # type: ignore[arg-type]
    check("FMO7_P1_P_Ngt1_zero", np.isclose(fmo_p1_filtered["P_Ngt1"], 0.0))  # type: ignore[arg-type]

    n_total = checks
    n_failed = len(failures)
    n_invalid = n_failed
    n_runs = 1
    n_control = 1
    n_shots = None
    n_kept = checks - n_failed
    n_i = None
    n_pw0 = None
    n_open = n_failed
    print(
        "verify_fmo_qg_symfilter: OK" if not failures else "verify_fmo_qg_symfilter: FAIL",
        f"n_total={n_total}",
        f"n_control={n_control}",
        f"n_runs={n_runs}",
        f"n_invalid={n_invalid}",
        f"n={n_total}",
        f"n_shots={n_shots}",
        f"n_i={n_i}",
        f"n_pw0={n_pw0}",
        f"n_kept={n_kept}",
        f"n_open={n_open}",
        f"backend={BACKEND}",
        f"seed={SEED}",
        f"status={STATUS}",
    )
    if failures:
        print("failed checks:", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
