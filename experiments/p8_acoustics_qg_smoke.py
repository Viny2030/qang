"""Smoke exploration for Cap. 107: spectral qg representation (no quantum advantage claim).

    python experiments/p8_acoustics_qg_smoke.py --seed 42 --n 1024
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qacoustics import (  # noqa: E402
    angles_to_spectrum,
    qg_z_from_spectrum,
    snr_db,
    spectrum_to_angles,
    symmetry_filter,
)


def run(seed: int, n: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    clean = np.sin(2.0 * np.pi * 12.0 * t) + 0.6 * np.sin(2.0 * np.pi * 40.0 * t)
    noisy = clean + rng.normal(0.0, 0.35, size=n)

    spec_clean = np.abs(np.fft.rfft(clean)) ** 2
    spec_noisy = np.abs(np.fft.rfft(noisy)) ** 2
    scale = float(np.max(spec_noisy))
    p_clean = np.clip(spec_clean / scale, 0.0, 1.0)
    p_noisy = np.clip(spec_noisy / scale, 0.0, 1.0)

    p_roundtrip = angles_to_spectrum(spectrum_to_angles(p_clean))
    p_filt, kept = symmetry_filter(p_noisy, threshold=0.05)
    noise_floor = float(np.median(p_noisy))
    wiener_gain = np.maximum(0.0, 1.0 - noise_floor / np.maximum(p_noisy, 1e-12))
    p_wiener = p_noisy * wiener_gain

    return {
        "seed": float(seed),
        "n": float(n),
        "roundtrip_max_err": float(np.max(np.abs(p_clean - p_roundtrip))),
        "kept_fraction": kept,
        "snr_raw_db": snr_db(p_clean, p_noisy),
        "snr_qang_sym_db": snr_db(p_clean, p_filt),
        "snr_wiener_db": snr_db(p_clean, p_wiener),
        "mean_qg_z_clean": float(np.mean(qg_z_from_spectrum(p_clean))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=1024)
    args = parser.parse_args()
    out = run(args.seed, args.n)
    print("backend=numpy-rng+numpy-fft status=exploratory/unverified")
    for key in (
        "seed",
        "n",
        "roundtrip_max_err",
        "kept_fraction",
        "snr_raw_db",
        "snr_qang_sym_db",
        "snr_wiener_db",
        "mean_qg_z_clean",
    ):
        print(f"{key}={out[key]:.6g}")


if __name__ == "__main__":
    main()
