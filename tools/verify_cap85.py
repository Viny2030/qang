# tools/verify_cap85.py
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang.interop import canonical_counts, filtered_qg_z_profile, qg_z_profile  # noqa: E402
from qang.probability import milliqang_from_p0, p0_from_milliqang, shot_noise_milliqang, shots_for_resolution  # noqa: E402


def _close(a: float, b: float, tol: float = 1e-9) -> None:
    assert math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol), (a, b)


def _ci(Q_t: float, Q_c: float, kappa: float = 1.0, lam: float = 1.0) -> tuple[float, np.ndarray]:
    h = np.array([[kappa * Q_t, lam * Q_c], [lam * Q_c, -kappa * Q_t]], float)
    evals, evecs = np.linalg.eigh(h)
    R = math.hypot(kappa * Q_t, lam * Q_c)
    return 2.0 * R, evecs[:, 0]


def main() -> None:
    # qg_Z = 1 - 2 P(b=1); m-qg = 1000 qg_Z; p0=(1+qg_Z)/2.
    for z in np.linspace(-1.0, 1.0, 11):
        p0 = (1.0 + float(z)) / 2.0
        _close(milliqang_from_p0(p0), 1000.0 * float(z))
        _close(p0_from_milliqang(1000.0 * float(z)), p0)

    # Single-qubit shot noise: sigma_m = 1000 |sin theta| / sqrt(N); shots_for_resolution floors at 1.
    _close(shot_noise_milliqang(math.pi / 2.0, 1024), 1000.0 / 32.0)
    _close(shot_noise_milliqang(math.pi / 4.0, 1024), (1000.0 / math.sqrt(2.0)) / 32.0)
    _close(shots_for_resolution(1.0, math.pi / 2.0), 1_000_000)
    _close(shots_for_resolution(0.1, math.pi / 2.0), 100_000_000)
    _close(shots_for_resolution(1.0, math.pi / 4.0), 500_000)
    assert shots_for_resolution(1.0, 0.0) == 1

    # Minimal conical intersection: Delta E = 2 sqrt((kappa Q_t)^2 + (lambda Q_c)^2); gap=0 at Q_t=Q_c=0.
    gap, _ = _ci(0.0, 0.0)
    _close(gap, 0.0)
    gap, _ = _ci(0.3, 0.0)
    _close(gap, 0.6)
    gap, _ = _ci(0.0, 0.3)
    _close(gap, 0.6)

    # qang.interop reading: qg_Z=1-2P(b=1), qubit0-first canonical counts; weight filter keeps w=N.
    canon = canonical_counts({"01": 500, "10": 500}, sdk="qiskit", n_qubits=2)
    profile = qg_z_profile(canon)
    assert len(profile) == 2
    _close(1000.0 * (profile[0][0] - profile[1][0]), 0.0)
    filtered = filtered_qg_z_profile(canon, 1)
    _close(1000.0 * (filtered[0][0] - filtered[1][0]), 0.0)

    # Weight-1 vibronic observable: Delta qg_Z = 2(n1-n0) in m-qg; pure orbitals -> +/-2000 m-qg, seam -> 0.
    def dqg_milli(profile: list[tuple[float, float]]) -> float:
        return 1000.0 * (profile[0][0] - profile[1][0])

    _close(dqg_milli(qg_z_profile(canonical_counts({"10": 100}, sdk="qiskit", n_qubits=2))), 2000.0)
    _close(dqg_milli(qg_z_profile(canonical_counts({"01": 100}, sdk="qiskit", n_qubits=2))), -2000.0)

    # T1 model witness (Ch. 28): W=+1000 gamma m-qg in the half-filled model; not energy.
    def witness_mqg(mean_qz: float, n: int, N: int) -> float:
        return 1000.0 * (mean_qz - (1.0 - 2.0 * N / n))

    _close(witness_mqg(0.05, 4, 2), 50.0)
    _close(witness_mqg(0.0, 4, 2), 0.0)

    print({"qg": "qg_Z/m-qg; m-qg is not mHa; chemical accuracy 1.6 mHa separate", "backend": "exact-numpy", "seed": 175002})
    print("verify_cap85: OK; non-adiabatic/multireference/periodic/spectroscopy physical claims remain unverified")


if __name__ == "__main__":
    main()
