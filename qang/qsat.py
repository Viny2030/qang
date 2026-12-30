"""qang.qsat -- MaxSAT: QAOA de una capa y corrección de lectura de las cláusulas.

Variable ``i`` = bit ``i`` del índice; literal ``+i+1`` o ``-(i+1)``. El número de
cláusulas satisfechas se escribe como suma de correladores ``<Z_S>``; con error de
lectura simétrico ``e`` cada uno se encoge ``(1-2e)**|S|`` y se deshace con
``qang.qecho.invert_readout``. Sin ventaja: el óptimo se halla por fuerza bruta.
"""
from __future__ import annotations

import itertools

import numpy as np

from .qecho import invert_readout
from .qga import radians_from_qga

__all__ = ["random_formula", "satisfied", "run_qaoa", "correlators", "expected_from_correlators",
           "correct_correlators"]


def random_formula(n: int, m: int, seed: int = 0) -> list[tuple[int, ...]]:
    """3-SAT aleatorio: ``m`` cláusulas de tres variables distintas."""
    rng = np.random.default_rng(seed)
    return [tuple(int(v + 1) * int(rng.choice((-1, 1))) for v in rng.choice(n, 3, replace=False))
            for _ in range(m)]


def _bits(n: int) -> np.ndarray:
    return (np.arange(2**n)[:, None] >> np.arange(n)) & 1


def satisfied(n: int, clauses) -> np.ndarray:
    """Cláusulas satisfechas por cada asignación."""
    bits = _bits(n)
    total = np.zeros(2**n)
    for clause in clauses:
        total += np.any([bits[:, abs(lit) - 1] == (lit > 0) for lit in clause], axis=0)
    return total


def run_qaoa(n: int, clauses, phase_qga: float, mix_qga: float) -> np.ndarray:
    """Probabilidades tras una capa (fase sobre cláusulas y mezclador X)."""
    cost = satisfied(n, clauses)
    psi = np.exp(-1j * radians_from_qga(phase_qga) * cost) / np.sqrt(2**n)
    beta = radians_from_qga(mix_qga)
    u = np.array([[np.cos(beta), -1j * np.sin(beta)], [-1j * np.sin(beta), np.cos(beta)]])
    for q in range(n):
        psi = np.einsum("ab,xby->xay", u, psi.reshape(-1, 2, 1 << q)).reshape(-1)
    return np.abs(psi) ** 2


def correlators(probs, n: int, clauses) -> dict:
    """``<Z_S>`` de todos los subconjuntos de variables que aparecen en alguna cláusula."""
    z = 1 - 2 * _bits(n)
    subsets = {s for c in clauses for k in (1, 2, 3)
               for s in itertools.combinations(sorted(abs(lit) - 1 for lit in c), k)}
    return {s: float(np.asarray(probs) @ np.prod(z[:, s], axis=1)) for s in subsets}


def expected_from_correlators(corr: dict, clauses) -> float:
    """Media de cláusulas satisfechas; ``insatisfecha = prod (1 + s_i z_i) / 2``."""
    total = 0.0
    for clause in clauses:
        unsat = 1.0
        for k in (1, 2, 3):
            for lits in itertools.combinations(sorted(clause, key=abs), k):
                unsat += np.prod(np.sign(lits)) * corr[tuple(abs(x) - 1 for x in lits)]
        total += 1.0 - unsat / 8.0
    return float(total)


def correct_correlators(corr: dict, e: float) -> dict:
    out = {}
    for subset, value in corr.items():
        m = 1000.0 * value
        for _ in subset:
            m = invert_readout(m, e, e)
        out[subset] = m / 1000.0
    return out
