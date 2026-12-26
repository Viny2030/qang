# tools/verify_cap86.py
"""Cap. 86 — verifica: qg identidades; Quantum Switch CPTP + orden; cota valor débil m-qg; Page-Wootters ‖Ĥ|Ψ‖=0.
No afirma física experimental. `exact` modelo; `simulado`; `unverified`. No JAX requerido. Sólo NumPy + qang.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang.interop import qg_z_profile  # noqa: E402
from qang.probability import milliqang_from_p0, p0_from_milliqang, shots_for_resolution  # noqa: E402

SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.diag([1, -1]).astype(complex)
I2 = np.eye(2)


def _close(a, b, tol=1e-9):
    assert math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol), (a, b)


def _apply_kraus(rho, Ks):
    return sum(K @ rho @ K.conj().T for K in Ks)


def _Rx(th):
    return np.cos(th / 2) * I2 - 1j * np.sin(th / 2) * SX


def _depolarizing_kraus(lam):
    return [np.sqrt(1 - 3 * lam / 4) * I2, np.sqrt(lam / 4) * SX, np.sqrt(lam / 4) * SY, np.sqrt(lam / 4) * SZ]


def _quantum_switch(rho_c, rho_S, Aks, Bks):
    n = rho_S.shape[0]
    blocks = {}
    for a in Aks:
        for b in Bks:
            ba, ab = b @ a, a @ b
            blocks[(0, 0)] = blocks.get((0, 0), 0) + ba @ rho_S @ ba.conj().T
            blocks[(1, 1)] = blocks.get((1, 1), 0) + ab @ rho_S @ ab.conj().T
            blocks[(0, 1)] = blocks.get((0, 1), 0) + ba @ rho_S @ ab.conj().T
            blocks[(1, 0)] = blocks.get((1, 0), 0) + ab @ rho_S @ ba.conj().T
    out = np.zeros((2 * n, 2 * n), complex)
    for cp in range(2):
        for c in range(2):
            E = np.zeros((2, 2), complex)
            E[cp, c] = 1.0
            out += rho_c[cp, c] * np.kron(E, blocks.get((cp, c), np.zeros((n, n), complex)))
    return out


def _QFI_sld(rho, drho, eps=1e-9):
    rho = (rho + rho.conj().T) / 2
    m = rho.shape[0]
    w, V = np.linalg.eigh(rho)
    d = V.conj().T @ drho @ V
    F = 0.0
    for i in range(m):
        for j in range(m):
            if w[i] + w[j] > eps:
                F += 2.0 * abs(d[i, j])**2 / (w[i] + w[j])
    return F


def _QFI_theta(theta, lam, mode, rho_S, rho_c):
    B = _depolarizing_kraus(lam)

    def build(th):
        KA = [_Rx(th)]
        if mode == "seq":
            return _apply_kraus(_apply_kraus(rho_S, KA), B)
        return _quantum_switch(rho_c, rho_S, KA, B)

    h = 1e-4
    r0, rp, rm = build(theta), build(theta + h), build(theta - h)
    return _QFI_sld(r0, (rp - rm) / (2 * h))


def _density_ok(rho):
    herm = np.allclose(rho, rho.conj().T, atol=1e-9)
    tr = abs(np.trace(rho) - 1) < 1e-9
    evals = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    return herm and tr and evals.min() > -1e-9


def _rand_cptp(dim, rng, nk=2):
    Ks = [rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)) for _ in range(nk)]
    S = sum(K.conj().T @ K for K in Ks)
    w, V = np.linalg.eigh(S)
    Sinv = V @ np.diag(1.0 / np.sqrt(np.clip(w, 1e-12, None))) @ V.conj().T
    return [K @ Sinv for K in Ks]


def main() -> None:
    # qg identidades
    _close(milliqang_from_p0(1.0), 1000.0)
    _close(milliqang_from_p0(0.0), -1000.0)
    _close(milliqang_from_p0(0.5), 0.0)
    _close(p0_from_milliqang(1000.0), 1.0)
    _close(shots_for_resolution(1.0, math.pi / 2.0), 1000000.0)
    prof = qg_z_profile({(0, 0): 90, (0, 1): 10, (1, 0): 20, (1, 1): 80})
    _close(prof[0][0], 0.0)
    _close(prof[1][0], 0.1)
    _close(1000.0 * prof[1][0], 100.0)

    rng = np.random.default_rng(7)
    n = 2
    A = _rand_cptp(n, rng)
    B = _rand_cptp(n, rng)
    psi = rng.normal(size=n) + 1j * rng.normal(size=n)
    rho_S = np.outer(psi, psi.conj())
    rho_S /= np.trace(rho_S)
    rho_c_plus = np.full((2, 2), 0.5, complex)

    # Quantum Switch CPTP + orden
    assert _density_ok(_quantum_switch(np.array([[1, 0], [0, 0]], complex), rho_S, A, B)), "QS c=|0> not density"
    assert _density_ok(_quantum_switch(np.array([[0, 0], [0, 1]], complex), rho_S, A, B)), "QS c=|1> not density"
    assert _density_ok(_quantum_switch(rho_c_plus, rho_S, A, B)), "QS c=|+> not density"
    out0 = _quantum_switch(np.array([[1, 0], [0, 0]], complex), rho_S, A, B)
    out1 = _quantum_switch(np.array([[0, 0], [0, 1]], complex), rho_S, A, B)
    BA = _apply_kraus(_apply_kraus(rho_S, A), B)
    AB = _apply_kraus(_apply_kraus(rho_S, B), A)
    assert np.allclose(out0[0:n, 0:n], BA, atol=1e-9), "c=|0> != B∘A"
    assert np.allclose(out1[n:2 * n, n:2 * n], AB, atol=1e-9), "c=|1> != A∘B"

    # despolarizante conmuta con unitario
    lam = 0.3
    U = _Rx(0.4)
    rho = rho_S
    D = _apply_kraus(rho, _depolarizing_kraus(lam))
    DU = _apply_kraus(U @ rho @ U.conj().T, _depolarizing_kraus(lam))
    assert np.allclose(DU, U @ D @ U.conj().T, atol=1e-9), "D_lam does not commute with unitary"

    # ventaja metrológica QS verificada (no universal; control no rastreado; λ=0.5)
    rho_S0 = np.array([[1, 0], [0, 0]], complex)
    seq = _QFI_theta(0.3, 0.5, "seq", rho_S0, rho_c_plus)
    qs = _QFI_theta(0.3, 0.5, "QS", rho_S0, rho_c_plus)
    assert qs > seq + 1e-6, "QS advantage not reproduced"
    assert abs(qs - 0.4984) < 1e-3 and abs(seq - 0.25) < 1e-3

    # cota valor débil anómalo m-qg: |qg_Z^w| <= 1/|<Phi|Psi>| ; m-qg^w <= 1000/sqrt(p_post)
    Phi = np.array([1, 1e-3], complex)
    Psi = np.array([1, 0], complex)
    Phi = Phi / np.linalg.norm(Phi)
    overlap = np.vdot(Phi, Psi)
    num = np.vdot(Phi, SZ @ Psi)
    weak = num / overlap
    p_post = abs(overlap)**2
    assert abs(weak.real) <= 1.0 / abs(overlap) + 1e-9
    assert 1000.0 * abs(weak.real) <= 1000.0 / math.sqrt(p_post) + 1e-6

    # Page-Wootters discreto: ‖Ĥ_total|Ψ‖=0
    H_total = np.kron(SZ, I2) + np.kron(I2, SZ)
    psi4 = np.zeros(4, complex)
    psi4[1] = 1
    psi4[2] = 1
    psi4 /= np.sqrt(2)
    _close(np.linalg.norm(H_total @ psi4), 0.0)
    assert np.allclose(np.linalg.norm(H_total @ psi4), 0.0, atol=1e-12)

    print({
        "media": 0.0, "desvio": 0.0, "varianza": 0.0,
        "qg": "qg_Z/m-qg/qga; no CTC; no native QS/TSVF/Page-Wootters; m-qg!=mHa",
        "backend": "exact-numpy + optional simulated", "seed": 7,
        "QFI_seq": round(float(seq), 6), "QFI_QS": round(float(qs), 6),
        "Hnorm_PW": 0.0, "m_qg_weak_bound": "1000/sqrt(p_post)",
    })
    print("verify_cap86: OK; indefinite-causal-order/TSVF/Page-Wootters physical claims remain unverified")


if __name__ == "__main__":
    main()
