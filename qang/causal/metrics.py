from __future__ import annotations

from typing import Dict, Optional
import numpy as np

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = {"X": SX, "Y": SY, "Z": SZ}


def wrap_angle(delta: np.ndarray | float) -> np.ndarray | float:
    """Envuelve una diferencia angular al intervalo (-pi, pi]."""
    return (delta + np.pi) % (2.0 * np.pi) - np.pi


def qang_state(
    ex: np.ndarray | float,
    ey: np.ndarray | float,
    ez: np.ndarray | float,
    eps: float = 1e-12,
    r_min: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Calcula el vector causal q_A = (theta, phi, r, qg_Z, qg_S).

    Si r_min > 0 y r < r_min, phi y theta se marcan como NaN para evitar
    singularidades polares/ecuatoriales en estados maximamente mezclados.
    """
    ex = np.asarray(ex, dtype=float)
    ey = np.asarray(ey, dtype=float)
    ez = np.asarray(ez, dtype=float)

    r_norm = np.sqrt(ex**2 + ey**2 + ez**2)
    r_safe = np.maximum(r_norm, eps)
    theta = np.arccos(np.clip(ez / r_safe, -1.0, 1.0))
    phi = np.arctan2(ey, ex)

    if r_min > 0.0:
        mask_undef = r_norm < r_min
        if np.any(mask_undef):
            theta = np.where(mask_undef, np.nan, theta)
            phi = np.where(mask_undef, np.nan, phi)

    # Entropía lineal normalizada S_L = 1 - Tr(rho^2) = 0.5 * (1 - r^2)
    qg_s = np.clip(0.5 * (1.0 - r_norm**2), 0.0, 0.5)

    return {
        "ex": ex,
        "ey": ey,
        "ez": ez,
        "theta": theta,
        "phi": phi,
        "r": r_norm,
        "qg_Z": ez,
        "qg_S": qg_s,
    }


def geodesic_angle(r0: np.ndarray, r1: np.ndarray, eps: float = 1e-12) -> float:
    """Ángulo geodésico entre las direcciones de Bloch r0 y r1 (invariante a rotación)."""
    n0 = float(np.linalg.norm(r0))
    n1 = float(np.linalg.norm(r1))
    if n0 < eps or n1 < eps:
        return 0.0
    cos_ang = float(np.clip(np.dot(r0, r1) / (n0 * n1), -1.0, 1.0))
    return float(np.arccos(cos_ang))


def csi_qang(r0: np.ndarray, r1: np.ndarray, eps: float = 1e-6) -> float:
    """Índice de especificidad causal corregido (rotación pura -> 1.0, mezcla pura -> 0.0).

    Compara el desplazamiento angular geodésico (d_geo) frente al cambio radial |Δr|.
    """
    n0 = float(np.linalg.norm(r0))
    n1 = float(np.linalg.norm(r1))
    d_geo = geodesic_angle(r0, r1, eps=eps)
    d_rad = abs(n1 - n0)
    return float(d_geo / (d_geo + d_rad + eps))


def bures_bloch_distance(r0: np.ndarray, r1: np.ndarray) -> float:
    """Distancia de Bures entre dos matrices densidad de 1 qubit en Bloch."""
    r0 = np.asarray(r0, dtype=float)
    r1 = np.asarray(r1, dtype=float)
    n0_sq = float(np.clip(np.dot(r0, r0), 0.0, 1.0))
    n1_sq = float(np.clip(np.dot(r1, r1), 0.0, 1.0))
    fid = 0.5 * (1.0 + float(np.dot(r0, r1)) + np.sqrt(max(0.0, (1.0 - n0_sq) * (1.0 - n1_sq))))
    fid = float(np.clip(fid, 0.0, 1.0))
    return float(np.sqrt(max(0.0, 2.0 * (1.0 - np.sqrt(fid)))))


def correlator_matrix_t(rho_ab: np.ndarray) -> np.ndarray:
    """Calcula el tensor de correlación de Pauli T_ij = <sigma_i ⊗ sigma_j>."""
    axes = ("X", "Y", "Z")
    t_mat = np.zeros((3, 3), dtype=float)
    for i, a in enumerate(axes):
        for j, b in enumerate(axes):
            op = np.kron(PAULIS[a], PAULIS[b])
            t_mat[i, j] = float(np.real(np.trace(rho_ab @ op)))
    return t_mat


def chsh_max(t_mat: np.ndarray) -> float:
    """Máximo testigo Bell-CHSH por el criterio de Horodecki: 2 * sqrt(lambda1 + lambda2)."""
    eigs = np.sort(np.linalg.eigvalsh(t_mat.T @ t_mat))
    return float(2.0 * np.sqrt(max(0.0, float(eigs[-1] + eigs[-2]))))
