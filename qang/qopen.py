"""qang.qopen — Lindblad dynamics of one qubit in qg observables.

Standard open-system simulation: d(rho)/dt = -i[H, rho] + sum_k D[L_k] rho,
with D[L] rho = L rho L^dag - 1/2 {L^dag L, rho}. Integrator: RK4 (NumPy only).

Readings are the existing qang metrics applied to rho(t):

* ``qg_z_density``   : Tr(rho Z) = qg_Z, in [-1, 1].
* ``qg_s_from_qg_z`` : H((1 + qg_Z)/2), Shannon entropy of the Z-outcome.
* ``azimuth_qga``    : phase of (Tr rho X, Tr rho Y), in qga; undefined at a pole.
* ``von_neumann_entropy`` : S(rho), NOT qg_S; reported separately to avoid conflation.

Amplitude damping changes qg_Z; Z dephasing leaves qg_Z and qg_S unchanged and
kills the transverse Bloch length. No hardware claim and no new physical result.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .core import qg_s_from_qg_z
from .mixed import qg_z_density, von_neumann_entropy
from .qga import azimuth_qga

SIGMA_X = np.array([[0, 1], [1, 0]], dtype=complex)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=complex)
SIGMA_MINUS = np.array([[0, 1], [0, 0]], dtype=complex)
IDENTITY_2 = np.eye(2, dtype=complex)


def _matrix(value: object, name: str) -> np.ndarray:
    mat = np.asarray(value, dtype=complex)
    if mat.shape != (2, 2):
        raise ValueError(f"{name} must be 2x2, got shape {mat.shape}.")
    return mat


def amplitude_damping_jump(gamma: float) -> list[np.ndarray]:
    """L = sqrt(gamma) |0><1|; excited population decays as exp(-gamma t)."""
    if gamma < 0.0:
        raise ValueError(f"gamma must be non-negative, got {gamma}.")
    return [np.sqrt(gamma) * SIGMA_MINUS]


def dephasing_jump(gamma_phi: float) -> list[np.ndarray]:
    """L = sqrt(gamma_phi/2) Z; transverse Bloch length decays as exp(-gamma_phi t)."""
    if gamma_phi < 0.0:
        raise ValueError(f"gamma_phi must be non-negative, got {gamma_phi}.")
    return [np.sqrt(gamma_phi / 2.0) * SIGMA_Z]


def hamiltonian_z(omega: float) -> np.ndarray:
    """H = omega Z/2; the azimuth precesses at omega (rad/s)."""
    return (omega / 2.0) * SIGMA_Z


def lindblad_rhs(
    rho: object,
    hamiltonian: object,
    jump_ops: Sequence[object],
) -> np.ndarray:
    """Right-hand side of the Lindblad master equation for a 2x2 rho."""
    mat = _matrix(rho, "rho")
    h = _matrix(hamiltonian, "hamiltonian")
    out = -1j * (h @ mat - mat @ h)
    for raw in jump_ops:
        jump = _matrix(raw, "jump operator")
        jd = jump.conj().T
        jd_j = jd @ jump
        out += jump @ mat @ jd - 0.5 * (jd_j @ mat + mat @ jd_j)
    return out


def rk4_step(
    rho: object,
    hamiltonian: object,
    jump_ops: Sequence[object],
    dt: float,
) -> np.ndarray:
    """One Runge-Kutta-4 step; trace is preserved to machine precision."""
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}.")
    k1 = lindblad_rhs(rho, hamiltonian, jump_ops)
    k2 = lindblad_rhs(np.asarray(rho, dtype=complex) + 0.5 * dt * k1, hamiltonian, jump_ops)
    k3 = lindblad_rhs(np.asarray(rho, dtype=complex) + 0.5 * dt * k2, hamiltonian, jump_ops)
    k4 = lindblad_rhs(np.asarray(rho, dtype=complex) + dt * k3, hamiltonian, jump_ops)
    return np.asarray(rho, dtype=complex) + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def evolve(
    rho0: object,
    hamiltonian: object,
    jump_ops: Sequence[object],
    t_max: float,
    steps: int,
) -> np.ndarray:
    """Density matrices at t = 0, dt, ..., t_max; shape (steps + 1, 2, 2)."""
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}.")
    if t_max <= 0.0:
        raise ValueError(f"t_max must be positive, got {t_max}.")
    start = _matrix(rho0, "rho0")
    dt = t_max / steps
    history = np.empty((steps + 1, 2, 2), dtype=complex)
    history[0] = start
    for i in range(steps):
        history[i + 1] = rk4_step(history[i], hamiltonian, jump_ops, dt)
    return history


def bloch(rho: object) -> tuple[float, float, float]:
    """(qg_X, qg_Y, qg_Z) = (Tr rho X, Tr rho Y, Tr rho Z)."""
    mat = _matrix(rho, "rho")
    return (
        float(np.real(np.trace(mat @ SIGMA_X))),
        float(np.real(np.trace(mat @ SIGMA_Y))),
        qg_z_density(mat),
    )


def qg_readings(rho: object) -> dict[str, float | None]:
    """qg_Z, qg_S, azimuth in qga, transverse length, purity and von Neumann entropy."""
    qx, qy, qz = bloch(rho)
    try:
        phase: float | None = float(azimuth_qga(qx, qy))
    except ValueError:
        phase = None
    mat = _matrix(rho, "rho")
    return {
        "qg_z": qz,
        "qg_s": float(qg_s_from_qg_z(qz)),
        "azimuth_qga": phase,
        "transverse": float(math.hypot(qx, qy)),
        "purity": float(np.real(np.trace(mat @ mat))),
        "von_neumann_entropy": von_neumann_entropy(mat),
    }


def trajectory_step(
    psi: object,
    hamiltonian: object,
    jump_ops: Sequence[object],
    dt: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int | None]:
    """One Monte-Carlo-wavefunction step; returns (state, jump index or None)."""
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}.")
    ket = np.asarray(psi, dtype=complex).reshape(2)
    h = _matrix(hamiltonian, "hamiltonian")
    h_eff = h - 0.5j * sum(
        (_matrix(raw, "jump operator").conj().T @ _matrix(raw, "jump operator") for raw in jump_ops),
        np.zeros((2, 2), dtype=complex),
    )
    rates = [dt * float(np.real(np.vdot(ket, _matrix(raw, "jump operator").conj().T @ _matrix(raw, "jump operator") @ ket)))
             for raw in jump_ops]
    total = min(1.0, float(sum(rates)))
    draw = float(rng.random())
    if total > 0.0 and draw < total:
        target = draw
        for index, rate in enumerate(rates):
            target -= rate
            if target <= 0.0:
                jumped = _matrix(jump_ops[index], "jump operator") @ ket
                norm = float(np.linalg.norm(jumped))
                if norm == 0.0:
                    break
                return jumped / norm, index
    no_jump = ket - 1j * (h_eff @ ket) * dt
    norm = float(np.linalg.norm(no_jump))
    return no_jump / norm, None


def trajectory_ensemble(
    psi0: object,
    hamiltonian: object,
    jump_ops: Sequence[object],
    t_max: float,
    steps: int,
    n_trajectories: int,
    seed: int,
) -> dict[str, object]:
    """Mean readings of an unravelled ensemble at t_max; seed makes it reproducible."""
    if steps <= 0 or n_trajectories <= 0 or t_max <= 0.0:
        raise ValueError("steps, n_trajectories and t_max must be positive.")
    rng = np.random.default_rng(seed)
    dt = t_max / steps
    states = np.asarray(psi0, dtype=complex).reshape(2)
    finals = np.empty((n_trajectories, 2), dtype=complex)
    jumps = 0
    for k in range(n_trajectories):
        ket = states
        for _ in range(steps):
            ket, index = trajectory_step(ket, hamiltonian, jump_ops, dt, rng)
            if index is not None:
                jumps += 1
        finals[k] = ket
    readings = [qg_reading_state(ket) for ket in finals]
    keys = ("qg_z", "qg_s", "transverse", "purity", "von_neumann_entropy")
    summary: dict[str, object] = {
        key: float(np.mean([float(r[key]) for r in readings])) for key in keys
    }
    summary.update({"n_trajectories": n_trajectories, "jump_events": jumps, "seed": seed, "dt": dt})
    return summary


def qg_reading_state(psi: object) -> dict[str, float | None]:
    """qg readings of a pure state given as a statevector."""
    ket = np.asarray(psi, dtype=complex).reshape(-1, 1)
    norm = float(np.real(np.vdot(ket, ket)))
    if abs(norm - 1.0) > 1e-6:
        raise ValueError(f"statevector must be normalized, got norm={norm:.6f}.")
    return qg_readings(ket @ ket.conj().T)  # type: ignore[return-value]
