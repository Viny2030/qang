"""Spectral smoothing of bounded qang qg_Z outputs with finite-shot noise."""
from __future__ import annotations

import numpy as np


def qg_s(z: np.ndarray) -> np.ndarray:
    p = np.clip((1 + z) / 2, 0, 1)
    q = 1 - p
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, -p * np.log2(p), 0)
        terms += np.where(q > 0, -q * np.log2(q), 0)
    return terms


def spectral_smooth(y: np.ndarray, cutoff: float, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Return low-pass Fourier reconstruction and retained-frequency mask."""
    omega = 2 * np.pi * np.fft.fftfreq(len(y), d=dx)
    keep = np.abs(omega) <= cutoff
    return np.fft.ifft(np.fft.fft(y) * keep).real, keep


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def metrics(y_clean: np.ndarray, y_est: np.ndarray, keep: np.ndarray) -> dict[str, float]:
    m_clean, m_est = 1000 * y_clean, 1000 * y_est
    spectrum = np.abs(np.fft.fft(y_est)) ** 2
    total = spectrum.sum()
    tail = float(spectrum[~keep].sum() / total) if total else 0.0
    return {
        "rmse": rmse(y_est, y_clean),
        "delta_m_qg_rmse": rmse(m_est, m_clean),
        "qg_s_est": float(qg_s(y_est).mean()),
        "qg_s_clean": float(qg_s(y_clean).mean()),
        "spectral_tail": tail,
        "range_violation": float(np.mean(np.abs(y_est) > 1)),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(175002)
    n, dx, n_shots, cutoff = 128, 1.0 / 128, 16, 20.0
    x = np.arange(n) * dx
    y_clean = 0.55 * np.sin(2 * np.pi * 3 * x) + 0.1
    k0 = rng.binomial(n_shots, np.clip((1 + y_clean) / 2, 0, 1))
    y_shot = 2 * k0 / n_shots - 1
    y_smooth, keep = spectral_smooth(y_shot, cutoff, dx)
    print("clean", metrics(y_clean, y_clean, keep))
    print("finite_shot", metrics(y_clean, y_shot, keep))
    print("spectral_smoothing", metrics(y_clean, y_smooth, keep))
    print("shot_sigma_m_qg_mean", float(1000 * np.sqrt((1 - y_clean**2) / n_shots).mean()))
