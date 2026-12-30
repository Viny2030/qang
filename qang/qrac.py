"""qang.qrac -- códigos de acceso aleatorio 2->1 y 3->1 leídos en qg.

Alicia codifica ``n`` bits en un qubit; Bob elige cuál leer. Ejes: X, Z (y Y para
tres bits); el vector de Bloch de la entrada es ``sum (-1)**b_i eje_i / sqrt(n)``.
Ideal: ``1/2 + 1/(2 sqrt(n))``; máximo clásico 3/4. Ruido: visibilidad, T1 y
errores de lectura. La ventaja es del protocolo, conocido; ``qang`` no la crea.
"""
from __future__ import annotations

import itertools
import math

from . import qfalsify

__all__ = ["CLASSICAL", "classical_value", "success", "mqg", "visibility_threshold", "rounds_needed"]

CLASSICAL = 0.75


def classical_value(n: int) -> float:
    """Máximo clásico con un bit, por búsqueda exhaustiva."""
    inputs = list(itertools.product((0, 1), repeat=n))
    best = 0
    for code in itertools.product((0, 1), repeat=len(inputs)):
        score = 0
        for i in range(n):
            for message in (0, 1):
                hits = [x[i] for x, m in zip(inputs, code) if m == message]
                score += max(sum(hits), len(hits) - sum(hits))
        best = max(best, score)
    return best / (n * len(inputs))


def success(n: int, v: float = 1.0, t1: float = 0.0, e01: float = 0.0, e10: float = 0.0) -> float:
    """Probabilidad media de acierto sobre entradas y bit pedido."""
    if n not in (2, 3):
        raise ValueError("n must be 2 or 3")
    if not all(0.0 <= p <= 1.0 for p in (v, t1, e01, e10)):
        raise ValueError("noise parameters must lie in [0, 1]")
    keep = 1.0 - t1
    shrink = [math.sqrt(keep), keep, math.sqrt(keep)][:n]  # ejes X, Z, Y
    signal = sum(shrink) / n * v / math.sqrt(n)
    return 0.5 + 0.5 * (1.0 - e01 - e10) * signal


def mqg(p: float) -> float:
    return 1000.0 * (2.0 * p - 1.0)


def visibility_threshold(n: int) -> float:
    """Visibilidad por debajo de la cual se pierde la ventaja sobre 3/4."""
    return math.sqrt(n) / 2.0


def rounds_needed(p: float, alpha: float = 0.05, power: float = 0.9) -> int:
    return qfalsify.shots_for_power(CLASSICAL, p, alpha, power)
