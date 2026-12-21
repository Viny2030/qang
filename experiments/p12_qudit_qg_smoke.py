"""Smoke for Cap. 111: qudit Cartan readings in m-qg vs the population vector (identity, no gain).

    python experiments/p12_qudit_qg_smoke.py --d 2 3 4 6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qqudit import sweep_cartan_roundtrip  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, nargs="+", default=[2, 3, 4, 6])
    args = parser.parse_args()
    row = sweep_cartan_roundtrip(args.d)
    print("backend=python-numpy status=exact seed=N/A")
    print(f"dims={args.d} points={row['points']:.0f}")
    print(
        f"gap_mean={row['gap_mean']:.6e} gap_std={row['gap_std']:.6e} "
        f"gap_var={row['gap_var']:.6e} gap_max={row['gap_max']:.6e} orth_max={row['orth_max']:.6e}"
    )
    print("sin_qang: d populations (d-1 dof) | con_qang: d-1 m-qg readings (d-1 dof) | no gain")


if __name__ == "__main__":
    main()
