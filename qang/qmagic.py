"""qang.qmagic -- juego del cuadrado mágico de Mermin-Peres leído en m-qg.

Alicia recibe una fila y Bob una columna de un cuadrado 3x3 de signos. Alicia
debe dar tres signos con producto +1, Bob tres con producto -1, y ambos deben
coincidir en la casilla común. Ningún método clásico gana más de 8/9 de las
rondas; con dos pares de Bell y medidas ideales se gana siempre.

La ventaja es del protocolo cuántico, conocido en la literatura; qang solo la
expresa como lectura (``m-qg = 1000(2p - 1)``), calcula umbrales de ruido y el
presupuesto de rondas. Todo es simulación NumPy exacta o con semilla: sin
hardware, y sin separación entre los jugadores no hay prueba de no localidad.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from . import qfalsify

__all__ = [
    "CLASSICAL_WIN", "SQUARE_LABELS", "observable", "classical_value",
    "shared_state", "win_probability", "win_probability_formula", "mqg",
    "visibility_threshold", "readout_threshold", "t1_threshold",
    "rounds_needed", "simulate_rounds", "evaluate_rounds",
]

CLASSICAL_WIN = 8.0 / 9.0

SQUARE_LABELS = (("IZ", "ZI", "ZZ"), ("XI", "IX", "XX"), ("-XZ", "-ZX", "YY"))

_PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def observable(row: int, col: int) -> np.ndarray:
    """Observable de dos qubits de la casilla ``(row, col)``; índices 0..2."""
    label = SQUARE_LABELS[row][col]
    sign = -1.0 if label.startswith("-") else 1.0
    a, b = label.lstrip("-")
    return sign * np.kron(_PAULI[a], _PAULI[b])


def classical_value() -> float:
    """Máximo clásico por búsqueda exhaustiva de estrategias deterministas."""
    def lines(parity: int) -> list[tuple[int, ...]]:
        return [s for s in itertools.product((1, -1), repeat=3) if math.prod(s) == parity]

    best = 0
    for alice in itertools.product(lines(1), repeat=3):
        for bob in itertools.product(lines(-1), repeat=3):
            best = max(best, sum(alice[i][j] == bob[j][i] for i in range(3) for j in range(3)))
    return best / 9.0


def shared_state(v: float = 1.0, gamma: float = 0.0) -> np.ndarray:
    """Dos pares ``Phi+`` con visibilidad ``v`` cada uno, en orden (A1, A2, B1, B2),
    seguidos de amortiguamiento de amplitud ``gamma`` en los cuatro qubits."""
    if not 0.0 <= v <= 1.0 or not 0.0 <= gamma <= 1.0:
        raise ValueError("v and gamma must lie in [0, 1]")
    phi = np.array([1, 0, 0, 1], dtype=complex) / math.sqrt(2)
    pair = v * np.outer(phi, phi) + (1.0 - v) * np.eye(4) / 4.0
    rho = np.kron(pair, pair).reshape([2] * 8).transpose(0, 2, 1, 3, 4, 6, 5, 7).reshape(16, 16)
    if gamma:
        k0 = np.array([[1, 0], [0, math.sqrt(1.0 - gamma)]], dtype=complex)
        k1 = np.array([[0, math.sqrt(gamma)], [0, 0]], dtype=complex)
        for q in range(4):
            ops = [np.kron(np.kron(np.eye(1 << q), k), np.eye(1 << (3 - q))) for k in (k0, k1)]
            rho = sum(o @ rho @ o.conj().T for o in ops)
    return rho


def _answers(first: int, second: int, parity: int) -> tuple[int, int, int]:
    """Los dos signos medidos y el tercero, deducido por la regla de paridad."""
    return first, second, parity * first * second


def _outcomes(o1: np.ndarray, o2: np.ndarray, e: float) -> list[tuple[tuple[int, int], np.ndarray]]:
    """POVM de la medida conjunta de dos observables con error de lectura ``e`` por bit."""
    signs = (1, -1)
    proj = {(a, b): (np.eye(4) + a * o1) @ (np.eye(4) + b * o2) / 4.0 for a in signs for b in signs}
    out = []
    for read in proj:
        povm = sum(((1 - e) if read[0] == a else e) * ((1 - e) if read[1] == b else e) * p
                   for (a, b), p in proj.items())
        out.append((read, povm))
    return out


def _joint(rho: np.ndarray, row: int, col: int, e: float) -> list[tuple[float, bool]]:
    """(probabilidad, gana) de cada par de lecturas para la pregunta ``(row, col)``."""
    alice = _outcomes(observable(row, 0), observable(row, 1), e)
    bob = _outcomes(observable(0, col).T, observable(1, col).T, e)
    out = []
    for a_read, a_povm in alice:
        for b_read, b_povm in bob:
            p = float(np.real(np.trace(rho @ np.kron(a_povm, b_povm))))
            win = _answers(*a_read, 1)[col] == _answers(*b_read, -1)[row]
            out.append((p, win))
    return out


def win_probability(v: float = 1.0, e: float = 0.0, gamma: float = 0.0) -> float:
    """Probabilidad exacta de ganar con preguntas uniformes."""
    if not 0.0 <= e <= 0.5:
        raise ValueError("e must lie in [0, 0.5]")
    rho = shared_state(v, gamma)
    return float(np.mean([sum(p for p, win in _joint(rho, i, j, e) if win)
                          for i in range(3) for j in range(3)]))


def win_probability_formula(v: float = 1.0, e: float = 0.0) -> float:
    """Fórmula cerrada (sin T1): ``1/2 + (1/18) sum v**w (1 - 2e)**m``.

    ``w`` es el número de qubits no triviales de la casilla y ``m`` el número de
    bits leídos de los que depende la casilla común en ambos jugadores (un
    signo deducido por paridad usa dos).
    """
    total = 0.0
    for i in range(3):
        for j in range(3):
            w = sum(c != "I" for c in SQUARE_LABELS[i][j].lstrip("-"))
            m = (2 if j == 2 else 1) + (2 if i == 2 else 1)
            total += v ** w * (1.0 - 2.0 * e) ** m
    return 0.5 + total / 18.0


def mqg(p: float) -> float:
    """Lectura de una probabilidad de ganar: ``1000 (2p - 1)``."""
    return 1000.0 * (2.0 * p - 1.0)


def _root(f, lo: float, hi: float) -> float:
    """Bisección de una función con cambio de signo en ``[lo, hi]``."""
    flo = f(lo)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if (f(mid) > 0) == (flo > 0):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def visibility_threshold() -> float:
    """Visibilidad por par bajo la cual no se supera 8/9: raíz de ``5v^2 + 4v - 7``."""
    return (-4.0 + math.sqrt(156.0)) / 10.0


def readout_threshold() -> float:
    """Error de lectura por bit sobre el cual no se supera 8/9 (``v = 1``, ``gamma = 0``)."""
    return _root(lambda e: win_probability_formula(1.0, e) - CLASSICAL_WIN, 0.0, 0.5)


def t1_threshold() -> float:
    """``gamma`` por qubit sobre el cual no se supera 8/9 (``v = 1``, ``e = 0``)."""
    return _root(lambda g: win_probability(1.0, 0.0, g) - CLASSICAL_WIN, 0.0, 0.5)


def rounds_needed(p: float, alpha: float = 0.05, target: float = 0.9) -> int:
    """Rondas para superar 8/9 con potencia ``target`` si la probabilidad real es ``p``."""
    if p <= CLASSICAL_WIN:
        raise ValueError("p must exceed the classical value 8/9")
    return qfalsify.shots_for_power(CLASSICAL_WIN, min(p, 1.0 - 1e-9), alpha, target)


def simulate_rounds(n: int, v: float = 1.0, e: float = 0.0, gamma: float = 0.0,
                    seed: int = 175006) -> int:
    """Victorias en ``n`` rondas independientes con preguntas uniformes (todas cuentan)."""
    if n <= 0:
        raise ValueError("n must be > 0")
    rho = shared_state(v, gamma)
    p = np.array([sum(q for q, win in _joint(rho, i, j, e) if win)
                  for i in range(3) for j in range(3)])
    rng = np.random.default_rng(seed)
    questions = rng.integers(0, 9, n)
    return int(np.sum(rng.random(n) < p[questions]))


def evaluate_rounds(wins: int, n: int, alpha: float = 0.05) -> str:
    """Regla binomial de ``qang.qfalsify`` para la predicción ``p > 8/9``."""
    return qfalsify.decide(int(wins), int(n), CLASSICAL_WIN, alpha)
