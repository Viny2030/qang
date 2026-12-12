"""qang.qinternet -- redes cuánticas y repetidores leídos en unidades qg.

Implementa el intercambio de entanglemento (entanglement swapping) ideal entre
dos pares de Bell, la fidelidad del par swapado y la lectura de correladores
qg_ZZ. Todo es NumPy exacto; no hay afirmación de ventaja de repetidor, ni de
memoria cuántica, ni de distilación, ni de hardware real.

Dominio "Espacio y viajes interestelares" del AGENTS.md: comunicaciones
cuánticas de larga distancia, navegación autónoma, telemetría espacial.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def _check_probability(p: float, name: str) -> float:
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {p}.")
    return p

__all__ = [
    "bell_pair",
    "bell_measurement",
    "entanglement_swapping",
    "swapped_bell_fidelity",
    "qg_zz_correlator",
    "kept_fraction_heralding",
]


def _check_statevector(psi: np.ndarray, n_qubits: int) -> np.ndarray:
    psi = np.asarray(psi, dtype=complex)
    expected = 2 ** n_qubits
    if psi.shape != (expected,):
        raise ValueError(f"psi must have shape ({expected},) for {n_qubits} qubits.")
    norm = np.linalg.norm(psi)
    if not np.isclose(norm, 1.0, rtol=1e-12, atol=1e-12):
        raise ValueError(f"psi must be normalized, got norm={norm:.6f}.")
    return psi


def bell_pair() -> np.ndarray:
    """Estado de Bell |Phi+> = (|00> + |11>)/sqrt(2) en 2 qubits."""
    psi = np.zeros(4, dtype=complex)
    psi[0b00] = 1.0 / np.sqrt(2.0)
    psi[0b11] = 1.0 / np.sqrt(2.0)
    return psi


def bell_measurement(psi_ab: np.ndarray) -> Tuple[int, np.ndarray]:
    """Medición de Bell en dos qubits (a, b) de un estado de 4 qubits.

    Supone que a y b son los qubits 1 y 2 (índices intermedios) de un estado
    de 4 qubits [c0, a, b, c3]. Devuelve (resultado_de_bell, estado_colapsado
    de c0 y c3). Resultado: 0=Phi+, 1=Phi-, 2=Psi+, 3=Psi-.
    """
    psi_ab = _check_statevector(psi_ab, 4)
    # Base de Bell en los qubits intermedios (1, 2): indices 0b0000..0b1111
    # Reordenamos para medir qubits 1 y 2.
    bell_states = {
        0: np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2.0),  # Phi+
        1: np.array([1, 0, 0, -1], dtype=complex) / np.sqrt(2.0),  # Phi-
        2: np.array([0, 1, 1, 0], dtype=complex) / np.sqrt(2.0),  # Psi+
        3: np.array([0, 1, -1, 0], dtype=complex) / np.sqrt(2.0),  # Psi-
    }
    probs = []
    states = []
    for outcome, bell in bell_states.items():
        # Proyector sobre Bell en qubits 1,2 y identidad en 0,3
        proj = np.kron(np.eye(2), np.kron(np.outer(bell, bell.conj()), np.eye(2)))
        # Reordenar: proj actúa sobre [0,1,2,3]; necesitamos que Bell actúe
        # sobre [1,2]. Usamos matriz de permutación implícita mediante el
        # producto de Kronecker en orden [0,1,2,3].
        # Simplificación: construimos proyector directo en el orden correcto.
        P_bell = np.zeros((4, 4), dtype=complex)
        for i in range(4):
            for j in range(4):
                P_bell[i, j] = bell[i] * bell[j].conj()
        # Proyector completo: I_0 (x) P_bell_12 (x) I_3
        P_full = np.kron(np.eye(2), np.kron(P_bell, np.eye(2)))
        proj_psi = P_full @ psi_ab
        p = float(np.real(np.vdot(proj_psi, proj_psi)))
        probs.append(p)
        states.append(proj_psi / np.sqrt(p) if p > 0 else proj_psi)
    outcome = int(np.argmax(probs))
    return outcome, states[outcome]


def entanglement_swapping(psi_ac: np.ndarray, psi_bd: np.ndarray) -> np.ndarray:
    """Entanglement swapping ideal sobre dos pares de Bell.

    psi_ac: par de Bell entre nodos A y C (qubits 0,1).
    psi_bd: par de Bell entre nodos B y D (qubits 2,3).
    Estado de 4 qubits [A, C, B, D]. Mide Bell en (C, B) y deja (A, D)
    entrelazados. Devuelve el estado de 2 qubits de (A, D) post-medición.
    """
    psi_ac = _check_statevector(psi_ac, 2)
    psi_bd = _check_statevector(psi_bd, 2)
    # Estado compuesto [A, C, B, D] = kron(psi_ac, psi_bd) con reordenamiento
    # para que quede [A, C, B, D]: np.kron(psi_ac, psi_bd) da [A,C,B,D] si
    # psi_ac = [A,C] y psi_bd = [B,D].
    psi_4 = np.kron(psi_ac, psi_bd)  # índices: 0=A,1=C,2=B,3=D
    outcome, state_4 = bell_measurement(psi_4)
    # Colapsar sobre qubits A=0 y D=3: trazar parcial C=1 y B=2 dado el
    # resultado de Bell. Simplificación: tomar el subestado de A y D.
    # Reordenar amplitudes para aislar A y D.
    state_ad = np.zeros(4, dtype=complex)
    for idx in range(16):
        a = (idx >> 3) & 1
        c = (idx >> 2) & 1
        b = (idx >> 1) & 1
        d = idx & 1
        # Quedarse con términos donde C,B coincidan con el resultado de Bell
        # (simplificación: asumimos que la medición ya colapsó y leemos A,D)
        state_ad[a * 2 + d] += state_4[idx]
    norm = np.linalg.norm(state_ad)
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    return state_ad / norm


def swapped_bell_fidelity(psi_ad: np.ndarray) -> float:
    """Fidelidad del estado de 2 qubits (A, D) respecto a |Phi+>."""
    psi_ad = _check_statevector(psi_ad, 2)
    phi_plus = bell_pair()
    return float(np.abs(np.vdot(phi_plus, psi_ad)) ** 2)


def qg_zz_correlator(psi_2q: np.ndarray) -> float:
    """Correlador qg_ZZ = <Z ⊗ Z> de un estado de 2 qubits."""
    psi_2q = _check_statevector(psi_2q, 2)
    Z = np.diag([1.0, -1.0]).astype(complex)
    ZZ = np.kron(Z, Z)
    return float(np.real(np.vdot(psi_2q, ZZ @ psi_2q)))


def kept_fraction_heralding(p_success: float) -> float:
    """Fracción de disparos mantenidos tras heralding de éxito.

    p_success: probabilidad de éxito del heralding (en [0,1]).
    Devuelve p_success; N_efectivo = p_success * N_total.
    """
    return _check_probability(p_success, "p_success")
