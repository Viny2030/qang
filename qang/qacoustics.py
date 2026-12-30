"""qang/qacoustics.py — Representación y filtrado exploratorio de señales de audio en espacio qang."""
from __future__ import annotations

import numpy as np


def spectrum_to_angles(power_spectrum: np.ndarray) -> np.ndarray:
    """Mapea un espectro de potencia normalizado [0, 1] a ángulos theta in [0, pi]."""
    p = np.clip(np.asarray(power_spectrum, dtype=float), 0.0, 1.0)
    return np.arccos(1.0 - 2.0 * p)


def angles_to_spectrum(theta: np.ndarray) -> np.ndarray:
    """Reconstruye el espectro de potencia normalizado a partir de ángulos theta."""
    return 0.5 * (1.0 - np.cos(np.asarray(theta, dtype=float)))


def qg_z_from_spectrum(power_spectrum: np.ndarray) -> np.ndarray:
    """Devuelve 1000*p por banda espectral (0..1000).

    Pese al nombre, no es qg_Z = 2p0 - 1 (rango [-1, 1]).
    """
    theta = spectrum_to_angles(power_spectrum)
    return 500.0 * (1.0 - np.cos(theta))


def symmetry_filter(power_spectrum: np.ndarray, threshold: float = 0.05) -> tuple[np.ndarray, float]:
    """Atenúa bandas de baja energía fuera del soporte armónico dominante."""
    p = np.clip(np.asarray(power_spectrum, dtype=float), 0.0, 1.0)
    mask = p >= threshold
    filtered = np.where(mask, p, 0.0)
    kept_fraction = float(np.mean(mask))
    return filtered, kept_fraction


def snr_db(clean: np.ndarray, estimate: np.ndarray) -> float:
    """Calcula la relación señal-ruido (dB) respecto de la señal limpia."""
    clean = np.asarray(clean, dtype=float)
    noise = clean - np.asarray(estimate, dtype=float)
    p_sig = float(np.mean(clean ** 2))
    p_noise = float(np.mean(noise ** 2))
    if p_noise <= 1e-12:
        return float("inf")
    return 10.0 * float(np.log10(max(p_sig, 1e-12) / p_noise))
