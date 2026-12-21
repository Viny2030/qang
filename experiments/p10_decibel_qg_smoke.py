"""Smoke algebra for Cap. 109: dB additivity vs qang affine reading (no advantage claim).

    python experiments/p10_decibel_qg_smoke.py --p0 0.25 0.5 0.75
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qdecibel import decibel_vs_qang  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--p0", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    parser.add_argument("--transmissions", type=float, nargs="+", default=[0.5, 0.8, 0.9])
    args = parser.parse_args()

    rows = [decibel_vs_qang(p0, args.transmissions) for p0 in args.p0]
    print("backend=python-math status=exact seed=N/A")
    print(f"product={math.prod(args.transmissions):.6g} db_gain={rows[0]['db_gain']:.6g}")
    for row in rows:
        summary = " ".join(
            f"{key}={row[key]:.6g}"
            for key in ("p0", "p_out", "delta_p", "qg_z_out", "delta_theta_rad", "delta_m_mqg")
        )
        print(summary)
    for key in ("delta_p", "delta_theta_rad", "delta_m_mqg"):
        values = [row[key] for row in rows]
        mean = math.fsum(values) / len(values)
        var = math.fsum((v - mean) ** 2 for v in values) / len(values)
        print(f"{key}_mean={mean:.6g} {key}_std={math.sqrt(var):.6g} {key}_var={var:.6g}")


if __name__ == "__main__":
    main()
