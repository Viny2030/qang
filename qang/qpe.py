"""qang.qpe -- estimación de fase leída en qga: transformada de Fourier e iterativa.

La fase ``phi`` va en qga (1000 qga = 1 vuelta). El registro de conteo usa las
potencias ``U**(2**j)``, ``j = 0..t-1``. Dos lecturas:

* QFT inversa: un histograma sobre ``2**t`` valores; se toma la moda.
* Iterativa: un qubit por potencia, medido en X e Y; la fase de cada potencia es
  el azimut ``atan2(qg_Y, qg_X)`` y se desenrolla de la potencia menor a la mayor.

Ruido: visibilidad ``v`` por qubit (igual para todas las potencias) y errores de
lectura ``e01 = P(1|0)``, ``e10 = P(0|1)``. Son técnicas conocidas; ``qang`` aporta
las unidades y las funciones. Simulación NumPy, sin hardware.
"""
from __future__ import annotations

import numpy as np

from .qcolor import apply_readout
from .qecho import invert_readout
from .qga import QGA_PER_TURN, azimuth_qga

__all__ = [
    "qft_distribution", "estimate_qft", "quadratures", "sample_quadratures",
    "correct_readout", "estimate_iterative", "circular_error_qga", "applications",
]


def _check(t: int, v: float) -> None:
    if t < 1:
        raise ValueError("t must be at least 1")
    if not 0.0 <= v <= 1.0:
        raise ValueError("v must lie in [0, 1]")


def qft_distribution(phase_qga: float, t: int, v: float = 1.0, e01: float = 0.0,
                     e10: float = 0.0) -> np.ndarray:
    """Probabilidad de cada ``y``: ``2**-t * prod_j (1 + v cos(2 pi 2**j (phi - y/2**t)))``."""
    _check(t, v)
    delta = phase_qga / QGA_PER_TURN - np.arange(2**t) / 2**t
    powers = 2 ** np.arange(t)
    p = np.prod(1.0 + v * np.cos(2 * np.pi * np.outer(delta, powers)), axis=1) / 2**t
    return apply_readout(p, e01, e10)


def estimate_qft(weights) -> float:
    """Fase en qga del valor más frecuente."""
    w = np.asarray(weights)
    return float(np.argmax(w) * QGA_PER_TURN / w.size)


def quadratures(phase_qga: float, t: int, v: float = 1.0, e01: float = 0.0,
                e10: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Lecturas esperadas ``qg_X`` y ``qg_Y`` de cada potencia."""
    _check(t, v)
    angle = 2 * np.pi * phase_qga / QGA_PER_TURN * 2.0 ** np.arange(t)
    shrink, offset = 1.0 - e01 - e10, e10 - e01
    return shrink * v * np.cos(angle) + offset, shrink * v * np.sin(angle) + offset


def sample_quadratures(qg_x, qg_y, shots: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Muestreo binomial de cada cuadratura con ``shots`` disparos."""
    def draw(m):
        p0 = np.clip((1.0 + np.asarray(m)) / 2.0, 0.0, 1.0)
        return 2.0 * rng.binomial(shots, p0) / shots - 1.0
    return draw(qg_x), draw(qg_y)


def correct_readout(qg, e01: float, e10: float) -> np.ndarray:
    """Deshace los errores de lectura conocidos (``qang.qecho.invert_readout``, en m-qg)."""
    return invert_readout(1000.0 * np.asarray(qg, dtype=float), e01, e10) / 1000.0


def estimate_iterative(qg_x, qg_y) -> float:
    """Fase en qga a partir de las cuadraturas de las potencias 1, 2, 4, ...

    Una potencia con ``qg_X = qg_Y = 0`` no tiene azimut y no cambia la estimación.
    """
    estimate = 0.0
    for j, (x, y) in enumerate(zip(qg_x, qg_y)):
        if x == 0.0 and y == 0.0:
            continue
        base = azimuth_qga(float(x), float(y)) / 2**j
        step = QGA_PER_TURN / 2**j
        estimate = (base + round((estimate - base) / step) * step) % QGA_PER_TURN
    return float(estimate)


def circular_error_qga(a: float, b: float) -> float:
    """Distancia entre dos fases sobre el círculo, en qga."""
    d = abs(a - b) % QGA_PER_TURN
    return float(min(d, QGA_PER_TURN - d))


def applications(t: int, shots: int) -> int:
    """Usos de ``U`` de la versión iterativa: dos bases, ``shots`` disparos, potencias 1..2**(t-1)."""
    return 2 * shots * (2**t - 1)
