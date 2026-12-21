"""Smoke for Cap. 110: U3_qang vs the theta-trigonometric baseline (identity, no advantage claim).

    python experiments/p11_u3_qg_smoke.py --q -1 -0.5 0 0.5 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qu3g import milliqang_after_u3, sweep_u3_gap  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--q", type=float, nargs="+", default=[-1.0, -0.5, 0.0, 0.5, 1.0])
    parser.add_argument("--phi", type=float, nargs="+", default=[0.0, 0.7])
    parser.add_argument("--lam", type=float, nargs="+", default=[0.0, 1.3])
    parser.add_argument("--m-in", type=float, default=500.0)
    args = parser.parse_args()

    row = sweep_u3_gap(args.q, args.phi, args.lam)
    print("backend=python-numpy status=exact seed=N/A")
    print(f"grid_size={row['grid_size']:.0f} m_in={args.m_in:g}")
    print(
        f"gap_mean={row['parametrization_mean']:.6e} gap_std={row['parametrization_std']:.6e} "
        f"gap_var={row['parametrization_var']:.6e} gap_max={row['parametrization_max']:.6e}"
    )
    print(f"algebra_gap_max={row['algebra_max']:.6e}")
    for q in args.q:
        print(f"q={q:+.6g} m_out={milliqang_after_u3(q, args.m_in):+.6f} m_qg expected={q * args.m_in:+.6f}")


if __name__ == "__main__":
    main()
