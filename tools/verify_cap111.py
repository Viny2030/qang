"""tools/verify_cap111.py - Verificación de las lecturas de Cartan en m-qg (identidad de coordenadas)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qqudit import cartan_milliqang, leakage_readings, qubit_limit, qudit_readings, sweep_cartan_roundtrip  # noqa: E402


def main() -> None:
    qb = qubit_limit([0.75, 0.25])
    leak = leakage_readings(0.7, 0.2, 0.1)
    row = sweep_cartan_roundtrip([2, 3, 4, 6])
    contrast = qudit_readings([0.7, 0.2, 0.1])

    print("backend=python-numpy status=exact seed=N/A")
    print(f"d=2: qg_z={qb['qg_z']:+.6f} m_mqg={qb['m_mqg']:+.6f} gap={qb['gap']:.2e}")
    print(
        "sin_qang: p=(0.70,0.20,0.10) dof=2; "
        f"con_qang: m1={leak['m1_mqg']:+.6f} m2={leak['m2_mqg']:+.6f} m-qg dof={contrast['con_dof']}"
    )
    print(
        f"sweep: points={row['points']:.0f} gap_mean={row['gap_mean']:.6e} gap_std={row['gap_std']:.6e} "
        f"gap_var={row['gap_var']:.6e} gap_max={row['gap_max']:.6e} orth_max={row['orth_max']:.6e}"
    )
    m = cartan_milliqang([0.7, 0.2, 0.1])
    print(f"reconstruction: p_back=({', '.join(f'{x:.6f}' for x in contrast['con_qang_p'])}) gap={contrast['roundtrip_gap']:.2e}")

    assert abs(qb["qg_z"] - 0.5) < 1e-12
    assert abs(leak["m1_mqg"] - 500.0) < 1e-12
    assert abs(leak["m2_mqg"] - 404.145188432738) < 1e-12
    assert contrast["sin_dof"] == contrast["con_dof"] == 2
    assert m.shape == (2,)
    assert row["gap_max"] < 1e-14 and row["orth_max"] < 1e-12
    print("verify_cap111: OK (exact coordinate identity; no quantum advantage)")


if __name__ == "__main__":
    main()
