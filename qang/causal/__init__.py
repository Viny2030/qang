"""qang.causal — EXPERIMENTAL.

La interfaz y los criterios de decisión pueden cambiar sin aviso entre
versiones; no usar sus resultados como evidencia causal sin validarlos.
Aquí qg_S es la entropía lineal (1 - r^2)/2, entre 0 y 0.5, y no la entropía de
Shannon H((1 + qg_Z)/2) de ``qang.core``.
"""
from .types import BlochCounts, TwoQubitCounts
from .metrics import (
    wrap_angle,
    qang_state,
    geodesic_angle,
    csi_qang,
    bures_bloch_distance,
    correlator_matrix_t,
    chsh_max,
)
from .shots import bloch_from_density, simulate_bloch_shots, qiskit_circuit_shots
from .estimator import qang_causal_estimate

__all__ = [
    "BlochCounts",
    "TwoQubitCounts",
    "wrap_angle",
    "qang_state",
    "geodesic_angle",
    "csi_qang",
    "bures_bloch_distance",
    "correlator_matrix_t",
    "chsh_max",
    "bloch_from_density",
    "simulate_bloch_shots",
    "qiskit_circuit_shots",
    "qang_causal_estimate",
]
