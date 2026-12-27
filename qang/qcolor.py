"""qang.qcolor -- coloreado de grafos en codificación one-hot y filtro de sector por nodo.

Un qubit por par (nodo, color): el qubit ``node*c + color`` (bit ``i`` del índice =
qubit ``i``, como en ``qang.sectors``). Una lectura es válida cuando cada nodo
tiene exactamente un 1. El circuito es un QAOA con fase sobre las aristas del
mismo color y mezclador XY dentro de cada nodo, que conserva el peso de cada nodo.

Con T1 igual en todos los qubits, el filtro por nodo recupera la distribución
ideal y conserva la fracción ``(1-t1)**(nodos*capas)``. No crea coloraciones
correctas: corrige la estimación a costa de disparos. Con desfase o errores de
lectura deja de ser exacto. Simulación NumPy con matriz densidad (hasta
``MAX_QUBITS`` qubits); sin hardware y sin ventaja sobre un algoritmo clásico.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .qga import radians_from_qga

__all__ = [
    "TRIANGLE", "CYCLE4", "MAX_QUBITS", "basis_index", "valid_mask", "conflicts",
    "filter_coloring", "kept_fraction", "shots_needed", "witness_mqg",
    "apply_readout", "run_qaoa",
]

TRIANGLE = ((0, 1), (1, 2), (0, 2))
CYCLE4 = ((0, 1), (1, 2), (2, 3), (0, 3))
MAX_QUBITS = 10


def basis_index(colors: Sequence[int], n_colors: int) -> int:
    """Índice de la base que asigna ``colors[node]`` a cada nodo."""
    return sum(1 << (node * n_colors + color) for node, color in enumerate(colors))


def _bits(n_qubits: int) -> np.ndarray:
    return (np.arange(2**n_qubits)[:, None] >> np.arange(n_qubits)) & 1


def valid_mask(n_nodes: int, n_colors: int) -> np.ndarray:
    """Lecturas con exactamente un color por nodo."""
    bits = _bits(n_nodes * n_colors).reshape(-1, n_nodes, n_colors)
    return (bits.sum(axis=2) == 1).all(axis=1)


def conflicts(n_nodes: int, n_colors: int, edges) -> np.ndarray:
    """Pares (arista, color) con los dos extremos encendidos, para cada lectura.

    En una lectura válida es el número de aristas con ambos extremos del mismo color.
    """
    bits = _bits(n_nodes * n_colors).reshape(-1, n_nodes, n_colors)
    return sum((bits[:, a] * bits[:, b]).sum(axis=1) for a, b in edges)


def filter_coloring(probs, n_nodes: int, n_colors: int) -> tuple[np.ndarray, float]:
    """Conserva las lecturas válidas y renormaliza. Devuelve (distribución, fracción)."""
    p = np.asarray(probs, dtype=float)
    keep = valid_mask(n_nodes, n_colors)
    out = np.where(keep, p, 0.0)
    kept = out.sum()
    total = p.sum()
    if kept > 0:
        out = out / kept
    return out, float(kept / total) if total > 0 else 0.0


def kept_fraction(t1: float, n_nodes: int, layers: int) -> float:
    """Fracción de disparos válidos bajo T1 igual: hay una excitación por nodo."""
    return float((1.0 - t1) ** (n_nodes * layers))


def shots_needed(useful: int, kept: float) -> int:
    """Disparos totales para esperar ``useful`` disparos válidos."""
    if not 0.0 < kept <= 1.0:
        raise ValueError("kept must lie in (0, 1]")
    return math.ceil(useful / kept - 1e-9)


def witness_mqg(probs, n_nodes: int, n_colors: int) -> float:
    """``1000 (media de qg_Z - (1 - 2/c))``: 0 si se conserva una excitación por nodo."""
    n = n_nodes * n_colors
    mean_qgz = 1.0 - 2.0 * float(np.asarray(probs) @ _bits(n).mean(axis=1))
    return 1000.0 * (mean_qgz - (1.0 - 2.0 / n_colors))


def apply_readout(probs, e01: float = 0.0, e10: float = 0.0) -> np.ndarray:
    """Errores de lectura independientes: ``e01 = P(1|0)``, ``e10 = P(0|1)``."""
    if not 0.0 <= e01 <= 1.0 or not 0.0 <= e10 <= 1.0:
        raise ValueError("e01 and e10 must lie in [0, 1]")
    p = np.asarray(probs, dtype=float)
    n = p.size.bit_length() - 1
    confusion = np.array([[1.0 - e01, e10], [e01, 1.0 - e10]])
    for q in range(n):
        block = p.reshape(-1, 2, 1 << q)
        p = np.einsum("ab,xby->xay", confusion, block).reshape(-1)
    return p


def _mixer(n_nodes: int, n_colors: int, beta: float) -> np.ndarray:
    """Unitaria XY en anillo dentro de cada nodo (un solo par si hay dos colores)."""
    n = n_nodes * n_colors
    u = np.eye(2**n, dtype=complex)
    idx = np.arange(2**n)
    pairs = [(k, (k + 1) % n_colors) for k in range(n_colors if n_colors > 2 else 1)]
    for node in range(n_nodes):
        for a, b in pairs:
            qa, qb = node * n_colors + a, node * n_colors + b
            low = idx[((idx >> qa) & 1 == 1) & ((idx >> qb) & 1 == 0)]
            high = low ^ (1 << qa) ^ (1 << qb)
            x, y = u[low].copy(), u[high].copy()
            u[low] = math.cos(beta) * x - 1j * math.sin(beta) * y
            u[high] = -1j * math.sin(beta) * x + math.cos(beta) * y
    return u


def _damp(rho: np.ndarray, n: int, t1: float) -> np.ndarray:
    keep = math.sqrt(1.0 - t1)
    for q in range(n):
        shape = (2 ** (n - q - 1), 2, 2**q)
        r = rho.reshape(shape + shape)
        out = np.empty_like(r)
        out[:, 0, :, :, 0, :] = r[:, 0, :, :, 0, :] + t1 * r[:, 1, :, :, 1, :]
        out[:, 1, :, :, 1, :] = (1.0 - t1) * r[:, 1, :, :, 1, :]
        out[:, 0, :, :, 1, :] = keep * r[:, 0, :, :, 1, :]
        out[:, 1, :, :, 0, :] = keep * r[:, 1, :, :, 0, :]
        rho = out.reshape(rho.shape)
    return rho


def run_qaoa(n_nodes: int, n_colors: int, edges, angles_qga, t1: float = 0.0,
             dephasing: float = 0.0) -> np.ndarray:
    """Probabilidades de lectura tras el QAOA, con ruido después de cada capa.

    El estado inicial es el producto de un estado W por nodo. ``angles_qga`` es una
    lista de pares (fase, mezclador) en qga. ``t1`` es la probabilidad de relajación
    y ``dephasing`` la de un error Z, por qubit y por capa.
    """
    n = n_nodes * n_colors
    if n > MAX_QUBITS:
        raise ValueError(f"density matrix limited to {MAX_QUBITS} qubits, got {n}")
    if not 0.0 <= t1 <= 1.0 or not 0.0 <= dephasing <= 1.0:
        raise ValueError("t1 and dephasing must lie in [0, 1]")
    psi = valid_mask(n_nodes, n_colors).astype(complex)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    cost = conflicts(n_nodes, n_colors, edges)
    hamming = _bits(n).sum(axis=1)
    idx = np.arange(2**n)
    flips = hamming[idx[:, None] ^ idx[None, :]]
    for phase_qga, mix_qga in angles_qga:
        phase = np.exp(-1j * radians_from_qga(phase_qga) * cost)
        u = _mixer(n_nodes, n_colors, radians_from_qga(mix_qga)) * phase[None, :]
        rho = u @ rho @ u.conj().T
        if t1:
            rho = _damp(rho, n, t1)
        if dephasing:
            rho = rho * (1.0 - 2.0 * dephasing) ** flips
    return np.real(np.diag(rho)).copy()
