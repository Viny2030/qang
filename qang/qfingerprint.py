"""qang.qfingerprint -- huellas cuánticas: ¿son iguales x e y? (Buhrman et al., 2001).

Huella: ``|h_x> = m**-0.5 sum_i (-1)**E(x)_i |i>`` con ``E`` un código lineal aleatorio.
El árbitro hace un SWAP test. Ruido: cada huella es ``v|h><h| + (1-v) I/m`` y la
ancilla tiene errores de lectura. La separación asintótica en comunicación es del
protocolo; en los tamaños simulados aquí no hay ventaja sobre enviar ``x``.
"""
from __future__ import annotations

import math

import numpy as np

from . import qfalsify

__all__ = ["random_code", "codeword", "max_overlap", "accept_probability", "rounds_needed", "qubits"]


def random_code(n: int, m: int, seed: int = 0) -> np.ndarray:
    """Matriz generadora ``n x m`` sobre GF(2)."""
    return np.random.default_rng(seed).integers(0, 2, size=(n, m))


def codeword(generator: np.ndarray, x: int) -> np.ndarray:
    bits = (x >> np.arange(generator.shape[0])) & 1
    return bits @ generator % 2


def max_overlap(generator: np.ndarray) -> float:
    """Máximo ``|<h_x|h_y>|`` con ``x != y``: por linealidad, sobre las palabras no nulas."""
    n, m = generator.shape
    return max(abs(1.0 - 2.0 * codeword(generator, z).sum() / m) for z in range(1, 2**n))


def accept_probability(overlap: float, m: int, v: float = 1.0, e01: float = 0.0,
                       e10: float = 0.0) -> float:
    """Probabilidad de leer «pasa» (ancilla en 0) en un SWAP test."""
    if not 0.0 <= v <= 1.0:
        raise ValueError("v must lie in [0, 1]")
    p = 0.5 * (1.0 + v * v * overlap**2 + (1.0 - v * v) / m)
    return (1.0 - e01) * p + e10 * (1.0 - p)


def rounds_needed(overlap: float, m: int, v: float = 1.0, alpha: float = 0.05,
                  power: float = 0.9) -> int:
    """Pruebas para decidir «iguales» frente al peor par distinto."""
    return qfalsify.shots_for_power(accept_probability(overlap, m, v), accept_probability(1.0, m, v),
                                    alpha, power)


def qubits(m: int, rounds: int) -> int:
    """Qubits enviados por las dos partes."""
    return 2 * rounds * math.ceil(math.log2(m))
