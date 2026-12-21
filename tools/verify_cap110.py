"""tools/verify_cap110.py - Verificación del operador universal U3 en qg_Z (identidad algebraica)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qu3g import check_standard_gates, milliqang_after_u3, sweep_u3_gap, u3_parametrization_gap  # noqa: E402


def main() -> None:
    qs = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
    row = sweep_u3_gap(qs, [0.0, 0.7], [0.0, 1.3])
    gates = check_standard_gates()
    m_err = max(abs(milliqang_after_u3(q, m) - q * m) for q in qs for m in (-1000.0, -375.0, 0.0, 620.0, 1000.0))

    print("backend=python-numpy status=exact seed=N/A")
    print(f"grid_size={row['grid_size']:.0f} q={qs} phi=(0,0.7) lam=(0,1.3)")
    print(
        "sin_qang: theta=arccos(q); c=cos(theta/2), s=sin(theta/2); "
        f"gap_mean={row['parametrization_mean']:.6e} gap_std={row['parametrization_std']:.6e} "
        f"gap_var={row['parametrization_var']:.6e} gap_max={row['parametrization_max']:.6e}"
    )
    print(
        "con_qang: c=sqrt((1+q)/2), s=sqrt((1-q)/2); m_out=q*m_in; "
        f"algebra_gap_max={row['algebra_max']:.6e} m_gap_max={m_err:.6e}"
    )
    print("standard_gates: " + " ".join(f"{k}={v:.2e}" for k, v in gates.items()))
    print(f"extremes: gap(theta=0)={u3_parametrization_gap(1.0):.2e} gap(theta=pi)={u3_parametrization_gap(-1.0):.2e}")

    assert row["parametrization_max"] < 5e-15, "parametrización qg y trigonométrica difieren"
    assert row["algebra_max"] < 1e-15, "qang.algebra.u3_qang y qu3g difieren"
    assert max(gates.values()) < 1e-15, "compuertas estándar no coinciden"
    assert m_err < 1e-12, "identidad m_out = q*m_in falla"
    print("verify_cap110: OK (exact algebra; no quantum advantage)")


if __name__ == "__main__":
    main()
