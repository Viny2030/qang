# tools/verify_cap84.py
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang.core import Qang, qg_s_from_qg_z  # noqa: E402
from qang.formulation import apply_gate, conserves_weight, is_clifford, pauli, qg_values  # noqa: E402
from qang.probability import milliqang_from_p0, p0_from_milliqang, shots_for_sign, shots_for_resolution, statistical_angle  # noqa: E402
from qang.qgeom import solid_angle_polygon  # noqa: E402
from qang.qnano import occupancy_qgz  # noqa: E402
from qang.statistics import delta_method_variance, qg_estimate  # noqa: E402


def _close(a: float, b: float, tol: float = 1e-9) -> None:
    assert math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol), (a, b)


def main() -> None:
    samples = np.linspace(-1.0, 1.0, 11)
    qg_z_values = []
    for z in samples:
        p0 = (1.0 + float(z)) / 2.0
        _close(milliqang_from_p0(p0), 1000.0 * float(z))
        _close(p0_from_milliqang(1000.0 * float(z)), p0)
        expected_qg_s = 0.0 if not 0.0 < p0 < 1.0 else -p0 * math.log2(p0) - (1.0 - p0) * math.log2(1.0 - p0)
        _close(qg_s_from_qg_z(float(z)), expected_qg_s)
        qg_z_values.append(float(z))

    q = Qang.from_probability(0.75, 0.25, mode="polar")
    _close(q.value, 0.5)
    _close(q.milliqang, 500.0)
    _close(q.to_probabilities()[0], 0.75)
    _close(q.to_theta(), math.pi / 3.0)
    _close(Qang.from_angles(math.pi / 3.0, mode="polar").value, 0.5)
    _close(Qang.from_milliqang(500.0).value, 0.5)
    _close(Qang.from_statevector(math.sqrt(0.75), 0.5).value, 0.5)

    _close(statistical_angle([1.0, 0.0], [0.0, 1.0]), math.pi / 2.0)
    _close(shots_for_sign(math.cos(math.pi / 3.0)), 27.0)
    _close(shots_for_resolution(10.0, math.pi / 2.0), 10000.0)
    _close(delta_method_variance([1.0], [[0.25]]), 0.25)
    _close(qg_estimate(50, 100, method="wilson").qg_z, 0.0)

    psi = np.array([1.0 + 0.0j, 0.0 + 0.0j])
    qg = qg_values(psi, n=1)
    qg_x = apply_gate(qg, pauli("X"))
    _close(qg.get("Z", 0.0), 1.0)
    _close(qg_x.get("Z", 0.0), -1.0)
    _close(qg_x.get("Y", 0.0), -qg.get("Y", 0.0))
    assert is_clifford(pauli("X")) and not conserves_weight(pauli("X"), 1)

    octant = solid_angle_polygon(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    _close(octant, -math.pi / 2.0, tol=1e-8)

    _close(occupancy_qgz(0.0), 0.0)
    _close(occupancy_qgz(1.0), -math.tanh(0.5))

    media = float(np.mean(qg_z_values))
    desvio = float(np.std(qg_z_values))
    varianza = float(np.var(qg_z_values))
    print(
        {
            "media": media,
            "desvio": desvio,
            "varianza": varianza,
            "qg": "qg_Z/m-qg/qga/qg_S; no C/no Zak/no Delta/no chi",
            "backend": "exact-numpy + optional AerSimulator",
            "seed": 0,
        }
    )
    print("verify_cap84: OK; topological/superconducting/cQED physical claims remain unverified")


if __name__ == "__main__":
    main()
