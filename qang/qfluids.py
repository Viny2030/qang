"""qang.qfluids -- hidrodinámica cuántica y simulación de fluidos en unidades qg.

El módulo **no añade física de fluidos nueva**: resuelve ecuaciones canonicas
(Navier–Stokes incompresible 2D, ecuación de calor/difusión, ecuación de onda
acústica) y resuelve los observables a la escala qg (qg_Z, qg_S, m-qg, qga).
Todo es NumPy exacto; no hay afirmación de ventaja cuántica, ni de hardware, ni
de simulación de fluidos real sin datos de entrada declarados.

Dominio "Agua" del AGENTS.md: simulación molecular de fluidos/soluciones y
propagación en medios acuáticos, leída con la ecuación de qang.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

__all__ = [
    "navier_stokes_2d_step",
    "incompressible_projection",
    "vorticity",
    "kinetic_energy_qg",
    "enstrophy_qg",
    "heat_equation_step",
    "temperature_reading_qg",
    "acoustic_wave_step",
    "pressure_reading_qg",
    "shot_noise_milliqang_fluid",
    "shots_for_resolution_fluid",
]


def _check_nonneg(value: float, name: str) -> float:
    v = float(value)
    if v < 0.0:
        raise ValueError(f"{name} must be non-negative, got {v}.")
    return v


def _check_in_unit_interval(value: float, name: str) -> float:
    v = float(value)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got {v}.")
    return v


# ------------------------------------------------------------------ Navier–Stokes 2D (incompressible, vorticity form)


def navier_stokes_2d_step(
    omega: np.ndarray,
    psi: np.ndarray,
    nu: float,
    dt: float,
    dx: float,
    dy: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Un paso de tiempo de Navier–Stokes 2D incompressible en forma de vorticia.

    omega = d(v)/dx - d(u)/dy (vorticia), psi = función de corriente con
    u = d(psi)/dy, v = -d(psi)/dx. Diferencias finitas centradas, proyector
    de incompresibilidad implícito por la ecuación de Poisson para psi.

    Devuelve (omega_nuevo, psi_nuevo). No hay afirmación de estabilidad ni de
    convergencia para dt/dx arbitrarios: el llamante debe verificar CFL.
    """
    omega = np.asarray(omega, dtype=float)
    psi = np.asarray(psi, dtype=float)
    nu = _check_nonneg(nu, "nu")
    dt = _check_nonneg(dt, "dt")
    dx = _check_nonneg(dx, "dx")
    dy = _check_nonneg(dy, "dy")
    if omega.shape != psi.shape:
        raise ValueError("omega and psi must have the same shape.")

    # Advección de vorticia: d(omega)/dt + u d(omega)/dx + v d(omega)/dy = nu laplacian(omega)
    u = np.gradient(psi, dy, axis=1)
    v = -np.gradient(psi, dx, axis=0)
    d_omega_dx = np.gradient(omega, dx, axis=1)
    d_omega_dy = np.gradient(omega, dy, axis=0)
    lap_omega = (
        np.gradient(np.gradient(omega, dx, axis=1), dx, axis=1)
        + np.gradient(np.gradient(omega, dy, axis=0), dy, axis=0)
    )

    omega_new = omega + dt * (-u * d_omega_dx - v * d_omega_dy + nu * lap_omega)
    # Proyector de incompresibilidad: resolver Poisson para psi a partir de omega_new
    psi_new = _solve_poisson_2d(omega_new, dx, dy)
    return omega_new, psi_new


def _solve_poisson_2d(source: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Resuelve laplacian(psi) = source con condiciones de contorno de Dirichlet
    (psi=0 en los bordes) por relajación de Jacobi.

    El axis 1 usa ``dx`` y el axis 0 usa ``dy``, igual que
    :func:`incompressible_projection`. Itera hasta que el residuo cae por
    debajo de la tolerancia (o agota ``max_iter``); método determinista, sin
    dependencias externas.
    """
    psi = np.zeros_like(source, dtype=float)
    denom = 2.0 / (dx * dx) + 2.0 / (dy * dy)
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    max_iter = 20_000
    tol = 1e-12
    for _ in range(max_iter):
        psi_new = psi.copy()
        psi_new[1:-1, 1:-1] = (
            (psi[1:-1, 2:] + psi[1:-1, :-2]) * inv_dx2
            + (psi[2:, 1:-1] + psi[:-2, 1:-1]) * inv_dy2
            - source[1:-1, 1:-1]
        ) / denom
        delta = np.max(np.abs(psi_new - psi))
        psi = psi_new
        if delta < tol:
            break
    return psi


def incompressible_projection(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> Tuple[np.ndarray, np.ndarray]:
    """Proyector de incompresibilidad Helmholtz-Hodge en red 2D (diferencias finitas).

    Devuelve (u_div_free, v_div_free) tal que d(u)/dx + d(v)/dy = 0 (hasta
    error de redondeo). No es un módulo de física de fluidos: es una operación
    de álgebra lineal discreta leída en qg si se desea.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    dx = _check_nonneg(dx, "dx")
    dy = _check_nonneg(dy, "dy")
    if u.shape != v.shape:
        raise ValueError("u and v must have the same shape.")

    div = np.gradient(u, dx, axis=1) + np.gradient(v, dy, axis=0)
    phi = _solve_poisson_2d(div, dx, dy)
    u_new = u - np.gradient(phi, dx, axis=1)
    v_new = v - np.gradient(phi, dy, axis=0)
    return u_new, v_new


def vorticity(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Vorticia discreta omega = d(v)/dx - d(u)/dy."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    dx = _check_nonneg(dx, "dx")
    dy = _check_nonneg(dy, "dy")
    return np.gradient(v, dx, axis=1) - np.gradient(u, dy, axis=0)


# ------------------------------------------------------------------ Readings in qg units


def kinetic_energy_qg(u: np.ndarray, v: np.ndarray, rho: float = 1.0) -> float:
    """Energía cinética por unidad de masa, K = 0.5 * rho * <u^2 + v^2>.

    Devuelve el escalar; si se desea expresar en m-qg, usar
    ``1000.0 * (2 * K / (rho * L^2) - 1)`` con L una escala de longitud
    declarada por el llamante. Este módulo no inventa L ni rho.
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    rho = _check_nonneg(rho, "rho")
    if u.shape != v.shape:
        raise ValueError("u and v must have the same shape.")
    return float(0.5 * rho * np.mean(u * u + v * v))


def enstrophy_qg(omega: np.ndarray) -> float:
    """Enstrofia, Omega = <omega^2>."""
    omega = np.asarray(omega, dtype=float)
    return float(np.mean(omega * omega))


def temperature_reading_qg(T_field: np.ndarray, T_ref: float) -> float:
    """Lectura de temperatura en unidades qg: qg_Z = (T - T_ref) / (T + T_ref).

    Mapea T in [0, inf) a qg_Z in (-1, 1]. T_ref > 0 es la temperatura de
    referencia declarada por el llamante (no inventada aquí).
    """
    T_field = np.asarray(T_field, dtype=float)
    T_ref = _check_nonneg(T_ref, "T_ref")
    if T_ref <= 0.0:
        raise ValueError("T_ref must be > 0.")
    qg_z = (T_field - T_ref) / (T_field + T_ref)
    return float(np.mean(qg_z))


def pressure_reading_qg(p_field: np.ndarray, p_ref: float) -> float:
    """Lectura de presión en unidades qg: qg_Z = (p - p_ref) / (p + p_ref).

    p_ref > 0 declarada por el llamante. qg_Z in (-1, 1].
    """
    p_field = np.asarray(p_field, dtype=float)
    p_ref = _check_nonneg(p_ref, "p_ref")
    if p_ref <= 0.0:
        raise ValueError("p_ref must be > 0.")
    qg_z = (p_field - p_ref) / (p_field + p_ref)
    return float(np.mean(qg_z))


# ------------------------------------------------------------------ Heat equation (diffusion)


def heat_equation_step(
    T: np.ndarray, alpha: float, dt: float, dx: float, dy: float
) -> np.ndarray:
    """Un paso de la ecuación del calor 2D: dT/dt = alpha * laplacian(T).

    Diferencias finitas centradas, condiciones de contorno de Neumann (flujo
    cero en los bordes). Devuelve T_nuevo.
    """
    T = np.asarray(T, dtype=float)
    alpha = _check_nonneg(alpha, "alpha")
    dt = _check_nonneg(dt, "dt")
    dx = _check_nonneg(dx, "dx")
    dy = _check_nonneg(dy, "dy")
    lap_T = (
        np.gradient(np.gradient(T, dx, axis=1), dx, axis=1)
        + np.gradient(np.gradient(T, dy, axis=0), dy, axis=0)
    )
    return T + dt * alpha * lap_T


# ------------------------------------------------------------------ Acoustic wave (pressure)


def acoustic_wave_step(
    p: np.ndarray, vx: np.ndarray, vy: np.ndarray, c: float, dt: float, dx: float, dy: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Un paso de ecuaciones de onda acústica linealizada 2D (primero en orden).

    d(p)/dt = -rho c^2 (d(vx)/dx + d(vy)/dy)
    d(v)/dt = -(1/rho) grad(p)

    rho se cancela si se usa c^2 = bulk_modulus/rho y se lee p directamente.
    Devuelve (p_nuevo, vx_nuevo, vy_nuevo).
    """
    p = np.asarray(p, dtype=float)
    vx = np.asarray(vx, dtype=float)
    vy = np.asarray(vy, dtype=float)
    c = _check_nonneg(c, "c")
    dt = _check_nonneg(dt, "dt")
    dx = _check_nonneg(dx, "dx")
    dy = _check_nonneg(dy, "dy")
    if not (p.shape == vx.shape == vy.shape):
        raise ValueError("p, vx, vy must have the same shape.")

    div_v = np.gradient(vx, dx, axis=1) + np.gradient(vy, dy, axis=0)
    dp = -c * c * div_v
    dvx = -np.gradient(p, dx, axis=1)
    dvy = -np.gradient(p, dy, axis=0)
    return p + dt * dp, vx + dt * dvx, vy + dt * dvy


# ------------------------------------------------------------------ Shot noise (qg reading of fluid observables)


def shot_noise_milliqang_fluid(qg_z: float, n_shots: int) -> float:
    """Ruido de disparo de una lectura qg_Z de un observable fluido:
    sigma_m = 1000 * sqrt(1 - qg_Z^2) / sqrt(N) m-qg."""
    qg_z = _check_in_unit_interval(abs(qg_z), "qg_z") if abs(qg_z) <= 1.0 else _check_in_unit_interval(qg_z, "qg_z")
    n_shots = int(n_shots)
    if n_shots <= 0:
        raise ValueError("n_shots must be positive.")
    return 1000.0 * math.sqrt(1.0 - qg_z * qg_z) / math.sqrt(n_shots)


def shots_for_resolution_fluid(delta_mqg: float, qg_z: float) -> int:
    """N disparos para resolver delta_mqg con una lectura qg_Z de fluido."""
    qg_z = _check_in_unit_interval(abs(qg_z), "qg_z") if abs(qg_z) <= 1.0 else _check_in_unit_interval(qg_z, "qg_z")
    delta_mqg = _check_nonneg(delta_mqg, "delta_mqg")
    if delta_mqg <= 0.0:
        raise ValueError("delta_mqg must be positive.")
    denom = 1000.0 * math.sqrt(1.0 - qg_z * qg_z)
    if denom <= 0.0:
        return 1
    return int(math.ceil((denom / delta_mqg) ** 2))
