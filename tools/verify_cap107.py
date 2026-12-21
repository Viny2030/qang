"""tools/verify_cap107.py - Verificación numérica de qang.qacoustics vs baseline FFT."""
from __future__ import annotations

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


def main() -> None:
    rng = np.random.default_rng(42)
    n = 1024
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    clean = np.sin(2.0 * np.pi * 12.0 * t) + 0.6 * np.sin(2.0 * np.pi * 40.0 * t)
    noisy = clean + rng.normal(0.0, 0.35, size=n)

    spec_clean = np.abs(np.fft.rfft(clean)) ** 2
    spec_noisy = np.abs(np.fft.rfft(noisy)) ** 2
    scale = float(np.max(spec_noisy))
    p_clean = np.clip(spec_clean / scale, 0.0, 1.0)
    p_noisy = np.clip(spec_noisy / scale, 0.0, 1.0)

    p_roundtrip = angles_to_spectrum(spectrum_to_angles(p_clean))
    max_err = float(np.max(np.abs(p_clean - p_roundtrip)))
    assert max_err < 1e-12, f"round-trip error demasiado alto: {max_err}"

    p_filt, kept = symmetry_filter(p_noisy, threshold=0.05)
    snr_raw = snr_db(p_clean, p_noisy)
    snr_qang = snr_db(p_clean, p_filt)

    noise_floor = float(np.median(p_noisy))
    wiener_gain = np.maximum(0.0, 1.0 - noise_floor / np.maximum(p_noisy, 1e-12))
    p_wiener = p_noisy * wiener_gain
    snr_wiener = snr_db(p_clean, p_wiener)

    print(f"roundtrip_max_err={max_err:.2e}")
    print(f"kept_fraction={kept:.4f}")
    print(f"snr_raw_db={snr_raw:.2f} snr_qang_sym_db={snr_qang:.2f} snr_wiener_db={snr_wiener:.2f}")
    print(f"mean_qg_z_clean={float(np.mean(qg_z_from_spectrum(p_clean))):.4f}")
    print("verify_cap107: OK (unverified on real hardware/audio datasets)")


if __name__ == "__main__":
    main()
