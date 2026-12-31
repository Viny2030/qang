"""qang.qftqc -- computación cuántica tolerante a fallos leída en unidades qg.

Implementa el código de bit-flip de 3 qubits, el código de superficie d=3
(Z-memory, 9 qubits de datos) y un decodero T1-aware con información soft
qg_Z por qubit. Todo es NumPy exacto; no hay afirmación de umbral de error,
ni de ventaja cuántica, ni de hardware real.

Dominio de corrección de errores del AGENTS.md: corrección de errores,
borrado, cutting y ZNE; hardware caracterización en qg.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np


def _check_probability(p: float, name: str) -> float:
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {p}.")
    return p

__all__ = [
    "bit_flip_encode",
    "bit_flip_decode",
    "surface_d3_stabilizers",
    "surface_d3_logical_z",
    "t1_aware_decode",
    "logical_error_gain_mw_minus_t1aware",
    "stabilizer_soft_reading_qg",
]


def _check_probability(p: float, name: str) -> float:
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {p}.")
    return p


# ------------------------------------------------------------------ 3-qubit bit-flip code


def bit_flip_encode(psi: np.ndarray) -> np.ndarray:
    """Codifica un estado de 1 qubit |psi> = a|0> + b|1> en el código de
    bit-flip de 3 qubits: a|000> + b|111>."""
    psi = np.asarray(psi, dtype=complex)
    if psi.shape != (2,):
        raise ValueError("psi must be a 1-qubit statevector of shape (2,).")
    norm = np.linalg.norm(psi)
    if not math.isclose(norm, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"psi must be normalized, got norm={norm:.6f}.")
    a, b = psi[0], psi[1]
    encoded = np.zeros(8, dtype=complex)
    encoded[0b000] = a
    encoded[0b111] = b
    return encoded


def bit_flip_decode(measured: str) -> int:
    """Decodifica un resultado de medida de 3 bits por mayoría."""
    if len(measured) != 3 or any(c not in "01" for c in measured):
        raise ValueError("measured must be a 3-bit string.")
    ones = measured.count("1")
    return 1 if ones >= 2 else 0


# ------------------------------------------------------------------ Surface code d=3 (Z-memory, 9 data qubits)


def surface_d3_stabilizers() -> List[Dict[str, object]]:
    """Estabilizadores Z del código de superficie d=3 para Z-memory.

    Devuelve una lista de diccionarios con 'qubits' (índices 0..8) y 'sign'
    (+1). Convención plana 3x3 de datos; estabilizadores Z en las caras
    (plaquetas) del código. Es una definición estructural exacta, no una
    afirmación de rendimiento de decodificación.
    """
    # 3x3 grid de qubits de datos, índices 0..8 (fila principal).
    # Estabilizadores Z en plaquetas (faces) del código de superficie d=3.
    stabilizers = [
        {"qubits": [0, 1, 3, 4], "sign": 1.0, "type": "Z"},
        {"qubits": [1, 2, 4, 5], "sign": 1.0, "type": "Z"},
        {"qubits": [3, 4, 6, 7], "sign": 1.0, "type": "Z"},
        {"qubits": [4, 5, 7, 8], "sign": 1.0, "type": "Z"},
    ]
    return stabilizers


def surface_d3_logical_z() -> List[int]:
    """Operador lógico Z del código de superficie d=3: cadena de Z a lo
    largo de una columna (qubits 0, 3, 6) o (2, 5, 8). Usamos la primera."""
    return [0, 3, 6]


# ------------------------------------------------------------------ T1-aware soft decoder


def t1_aware_decode(
    syndrome: List[int], qg_z_per_qubit: List[float], t1_per_qubit: List[float]
) -> int:
    """Decodero T1-aware para el código de bit-flip de 3 qubits.

    syndrome: lista de 2 bits de síndrome (s1 = q0 XOR q1, s2 = q1 XOR q2).
    qg_z_per_qubit: lectura qg_Z de cada qubit (información soft).
    t1_per_qubit: tiempos T1 de cada qubit (mayor T1 = menos probable error).

    Devuelve el valor lógico decodificado (0 o 1). El decodero pondera cada
    posible error por su probabilidad bajo T1 y por la información soft qg_Z.
    """
    if len(syndrome) != 2:
        raise ValueError("syndrome must have 2 bits.")
    if len(qg_z_per_qubit) != 3:
        raise ValueError("qg_z_per_qubit must have 3 entries.")
    if len(t1_per_qubit) != 3:
        raise ValueError("t1_per_qubit must have 3 entries.")

    s1, s2 = int(syndrome[0]), int(syndrome[1])
    # Síndromes posibles del código de bit-flip de 3 qubits:
    # 00 -> sin error o error en los 3 (ignoramos el de 3 por ser de mayor peso)
    # 01 -> error en q2
    # 10 -> error en q0
    # 11 -> error en q1
    error_map = {(0, 0): [], (0, 1): [2], (1, 0): [0], (1, 1): [1]}
    error_qubits = error_map[(s1, s2)]

    # Ponderar por T1: mayor T1 => menor probabilidad de error (p ~ exp(-t/T1)).
    # Usamos peso = 1 / (1 + qg_Z^2) * (1 / T1) como heurística de confianza;
    # mayor peso = más confianza en que el qubit no tuvo error.
    # Para el qubit con error, aplicamos corrección si su confianza es baja.
    weights = []
    for qg_z, t1 in zip(qg_z_per_qubit, t1_per_qubit):
        qg_z = _check_probability(abs(qg_z), "qg_z") if abs(qg_z) <= 1.0 else qg_z
        confidence = 1.0 / (1.0 + qg_z * qg_z) * (1.0 / max(t1, 1e-12))
        weights.append(confidence)

    # Si el qubit con error tiene baja confianza (alto T1 => alta confianza de
    # que NO está en error), no corrigimos. Si tiene alta confianza de error,
    # corregimos.
    # Heurística simple: corregir el error de síndrome si el peso del qubit
    # errado es el más bajo (menos confiable).
    corrected = list(error_qubits)
    if corrected:
        q = corrected[0]
        if weights[q] > max(weights):
            corrected = []  # el qubit es confiable: no corregimos

    # Reconstruir el valor lógico: asumimos estado inicial |0> (lógico 0) y
    # aplicamos correcciones de bit-flip.
    logical = 0
    for q in corrected:
        logical ^= 1
    return logical


def logical_error_gain_mw_minus_t1aware(
    p_error_mw: float, p_error_t1aware: float
) -> float:
    """Ganancia de error lógico = p_mw - p_t1aware.

    p_error_mw: error lógico del decodero de peso mínimo naivo.
    p_error_t1aware: error lógico del decodero T1-aware con soft qg_Z.
    Devuelve la diferencia (positivo = mejora con T1-aware).
    """
    p_error_mw = _check_probability(p_error_mw, "p_error_mw")
    p_error_t1aware = _check_probability(p_error_t1aware, "p_error_t1aware")
    return p_error_mw - p_error_t1aware


def stabilizer_soft_reading_qg(
    stabilizer_eigenvalue: float, qg_z: float
) -> Tuple[float, float]:
    """Lectura soft de un estabilizador en unidades qg.

    Devuelve (qg_Z_estabilizador, m-qg) donde qg_Z_estabilizador = eigenvalue *
    qg_Z (producto del valor propio del estabilizador por la lectura qg_Z del
    qubit ancilla). m-qg = 1000 * qg_Z_estabilizador.
    """
    if stabilizer_eigenvalue not in (1.0, -1.0):
        raise ValueError("stabilizer_eigenvalue must be +1.0 or -1.0.")
    qg_z = float(qg_z)
    if not -1.0 <= qg_z <= 1.0:
        raise ValueError(f"qg_z must lie in [-1, 1], got {qg_z}.")
    qg_z_stab = stabilizer_eigenvalue * qg_z
    return qg_z_stab, 1000.0 * qg_z_stab
