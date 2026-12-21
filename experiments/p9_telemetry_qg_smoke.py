"""Smoke exploration for Cap. 108: angular telemetry drift (no advantage claim).

    python experiments/p9_telemetry_qg_smoke.py --seeds 0 1 2 --n 512
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qtelemetry import angular_drift_score, symmetry_residual  # noqa: E402


def run(seed: int, n: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    base = np.sin(2.0 * np.pi * 15.0 * t) + rng.normal(0.0, 0.1, size=n)
    nominal = np.sin(2.0 * np.pi * 15.0 * t) + rng.normal(0.0, 0.1, size=n)
    drift = nominal + 0.45 * np.sin(2.0 * np.pi * 63.0 * t) + 0.25
    return {
        "seed": float(seed),
        "n": float(n),
        "drift_nominal_rad": angular_drift_score(base, nominal),
        "drift_fault_rad": angular_drift_score(base, drift),
        "z_nominal": abs(float(np.mean(nominal) - np.mean(base))) / max(float(np.std(base)), 1e-12),
        "z_fault": abs(float(np.mean(drift) - np.mean(base))) / max(float(np.std(base)), 1e-12),
        "sym_res_nominal": symmetry_residual(nominal, order=2),
        "sym_res_fault": symmetry_residual(drift, order=2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n", type=int, default=512)
    args = parser.parse_args()
    rows = [run(seed, args.n) for seed in args.seeds]
    print("backend=numpy-rng status=exploratory/unverified")
    for row in rows:
        summary = " ".join(f"{k}={v:.6g}" for k, v in row.items())
        print(summary)
    for key in ("drift_nominal_rad", "drift_fault_rad", "z_nominal", "z_fault", "sym_res_nominal", "sym_res_fault"):
        values = np.array([row[key] for row in rows], dtype=float)
        print(f"{key}_mean={values.mean():.6g} {key}_std={values.std():.6g} {key}_var={values.var():.6g}")


if __name__ == "__main__":
    main()
