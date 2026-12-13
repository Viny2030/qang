# tools/verify_cap96.py
"""Cap. 96 — verifica: varianza de trabajo, calor/entropía, ciclos Otto y
Carnot, ergotropía, y el residual Jarzynski del frente v0.27 (T01)
(`qang.qthermo`, `qang.qv027_fronts`).

No afirma ventaja termodinámica, motor real ni hardware. NumPy exacto.

    python tools/verify_cap96.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang import qthermo as T  # noqa: E402
from qang import qv027_fronts as V  # noqa: E402

SEED = 177001


def _close(a: float, b: float, tol: float = 1e-9) -> None:
    assert math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol), (a, b)


def main() -> None:
    # Unidades: p0 = (1+qg)/2 y E = omega (1-qg)/2
    for qg_z in (-0.6, 0.0, 0.5):
        p0 = (1.0 + qg_z) / 2.0
        _close(p0 + (1.0 - p0), 1.0)
        _close(p0 - (1.0 - p0), qg_z)

    # Var(W) = domega^2 (1-qg^2)/4
    for d_omega, qg_z in ((2.0, 0.0), (0.5, 0.6), (1.0, -0.8)):
        expected = d_omega**2 * (1.0 - qg_z**2) / 4.0
        _close(T.work_variance_qg(d_omega, qg_z), expected)
    _close(T.work_variance_qg(2.0, 0.0), 1.0)
    _close(T.work_variance_qg(0.0, 0.3), 0.0)

    # Calor/entropía: qg_S = H_2(p0), qg_Z^th = tanh(beta omega/2), Sigma >= 0
    out = T.heat_entropy_qg(1.0, 1.3, 0.0, 0.3)
    p0 = 0.5
    _close(out["qg_s"], -p0 * math.log2(p0) - (1 - p0) * math.log2(1 - p0), 1e-9)
    _close(out["thermal_qg_z"], math.tanh(1.0 * 1.3 / 2.0), 1e-9)
    assert out["relative_entropy"] >= -1e-12, out["relative_entropy"]
    _close(T.qg_s_from_qg_z(0.0), 1.0)

    # Ergotropía: W_erg = (r - qg_Z)/2 en unidades de omega
    _close(T.ergotropy_fraction_qga(0.6, 1.0), 0.2)
    _close(T.ergotropy_fraction_qga(0.0, 1.0), 0.5)
    _close(T.ergotropy_fraction_qga(1.0, 1.0), 0.0)
    erg = T.ergotropy_qubit(1.0, 0.6, 1.0)
    _close(erg["W_erg"], 0.2)
    _close(erg["m_r"], 1000.0)
    _close(erg["m-qg"], 600.0)
    # Estado pasivo: r = qg_Z no permite extraer trabajo
    _close(T.ergotropy_fraction_qga(0.4, 0.4), 0.0)

    # Otto: eta = 1 - omega_c/omega_h y nunca supera Carnot con T_c < T_h
    otto = T.quantum_otto(1.0, 2.0, 0.5, 1.0)
    _close(otto["eta_otto"], 0.5)
    assert otto["eta_otto"] <= otto["eta_carnot"] + 1e-12
    _close(otto["eta_carnot"], 0.5)
    assert otto["Sigma"] >= -1e-12

    # Carnot reversible: eta = eta_C y Sigma = 0
    carnot = T.quantum_carnot(0.5, 1.0)
    _close(carnot["eta"], 0.5)
    _close(carnot["Sigma"], 0.0)
    assert carnot["conditions"]["T_c_lt_T_h"] is True

    # Frente Jarzynski v0.27: quench nulo => LHS = RHS = 1 y residual 0
    out = V.t01_jarzynski_two_point_measurement(seed=SEED)
    _close(out["jarzynski_lhs"], 1.0)
    _close(out["jarzynski_rhs"], 1.0)
    _close(out["value"], 0.0)
    _close(out["delta_f"], 0.0)
    assert out["decision"] == "confirmada", out["decision"]
    assert out["backend"] == "exact-numpy"
    assert out["n_shots"] == 4096 and out["seed"] == SEED

    print({
        "media": 0.0, "desvio": 0.0, "varianza": 0.0,
        "qg": "qg_Z/m-qg/qga; m-qg no es energia (mHa/Ha)",
        "backend": "exact-numpy", "seed": SEED,
        "var_W": T.work_variance_qg(2.0, 0.0),
        "eta_otto": otto["eta_otto"], "eta_carnot": otto["eta_carnot"],
        "ergotropia": T.ergotropy_fraction_qga(0.6, 1.0),
        "residual_Jarzynski": out["value"],
    })
    print("verify_cap96: OK; ciclos reales, motores térmicos y hardware siguen sin_verificar")


if __name__ == "__main__":
    main()
