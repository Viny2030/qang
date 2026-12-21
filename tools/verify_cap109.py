"""tools/verify_cap109.py - Verificación algebraica de la analogía del decibelio en qang."""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qdecibel import cascade_db, db_to_transmission, decibel_vs_qang  # noqa: E402


def main() -> None:
    taus = (0.5, 0.8, 0.9)
    product = math.prod(taus)
    db_gain = cascade_db(taus)
    roundtrip_err = abs(db_to_transmission(db_gain) - product)
    assert roundtrip_err < 1e-12, f"dB round-trip error demasiado alto: {roundtrip_err}"

    print("backend=python-math status=exact seed=N/A")
    print(f"transmissions={taus} product={product:.6f} db_gain={db_gain:.6f} db_roundtrip_err={roundtrip_err:.2e}")

    for p0 in (0.25, 0.50, 0.75):
        row = decibel_vs_qang(p0, taus)
        assert abs(row["staged_gap_residual_mqg"]) < 1e-12
        print(
            f"sin_qang: p0={p0:.2f} p_out={row['p_out']:.6f} "
            f"delta_p={row['delta_p']:+.6f} db_gain={row['db_gain']:+.6f}"
        )
        print(
            f"con_qang: qg_z_out={row['qg_z_out']:+.6f} "
            f"delta_theta_rad={row['delta_theta_rad']:+.6f} "
            f"delta_m_mqg={row['delta_m_mqg']:+.6f} "
            f"staged_residual={row['staged_gap_residual_mqg']:.2e}"
        )

    print("verify_cap109: OK (exact algebra; no quantum advantage)")


if __name__ == "__main__":
    main()
