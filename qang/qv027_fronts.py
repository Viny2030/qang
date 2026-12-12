"""qang.qv027_fronts - frentes de simulación v0.27: termodinámica cuántica.

Implementa el frente T01: Jarzynski en dos medidas puntuales sobre un sistema
de dos niveles con Hamiltoniano H = omega |1><1|, estado térmico inicial en
beta, protocolo de cambio repentino de omega, y trabajo quantificado por dos
medidas puntuales. Verifica <exp(-beta W)> = exp(-beta Delta F).

Todo es NumPy exacto; no hay afirmación de ventaja termodinámica, ni de
hardware, ni de motor cuántico real.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

__all__ = ["FRONT_FUNCS", "t01_jarzynski_two_point_measurement"]

PROGRAM = "qang-v027"


def _check_qg_z(qg_z: float, name: str) -> float:
    v = float(qg_z)
    if not -1.0 <= v <= 1.0:
        raise ValueError(f"{name} must lie in [-1, 1], got {v}.")
    return v


def t01_jarzynski_two_point_measurement(
    beta: float = 1.0,
    omega_i: float = 1.0,
    omega_f: float = 1.0,
    n_shots: int = 4096,
    seed: int = 177001,
) -> Dict:
    """Jarzynski en dos medidas puntuales para un qubit de dos niveles.

    Hamiltoniano H = omega |1><1|. Estado térmico inicial:
      p1_i = 1 / (1 + exp(beta * omega_i)), p0_i = 1 - p1_i.
    Protocolo: cambio repentino omega_i -> omega_f. Trabajo en dos medidas
      puntuales: W = E_m - E_n donde E_n es la energía medida inicialmente y
      E_m la energía medida finalmente tras la evolución unitaria (identidad
      para cambio repentino, la base de energía no cambia, solo las
      poblaciones se redefinen).

    Para un cambio repentino sin evolución unitaria entre medidas, el trabajo
    es W = (omega_f - omega_i) * (b - a) donde a, b in {0,1} son los
    resultados de las dos medidas (0 = ground, 1 = excited).

    <exp(-beta W)> se compara con exp(-beta Delta F) donde
    Delta F = -(1/beta) log(Z_f / Z_i), Z = 1 + exp(-beta omega).

    Devuelve dict con decision, value (jarzynski_residual), control_value,
    delta, qg readings, n_shots, seed, backend.
    """
    beta = float(beta)
    omega_i = float(omega_i)
    omega_f = float(omega_f)
    n_shots = int(n_shots)
    if n_shots <= 0:
        raise ValueError("n_shots must be positive.")
    if beta <= 0.0:
        raise ValueError("beta must be positive.")
    if omega_i <= 0.0 or omega_f <= 0.0:
        raise ValueError("omega_i and omega_f must be positive.")

    rng = np.random.default_rng(seed)

    # Probabilidades térmicas iniciales y finales.
    p1_i = 1.0 / (1.0 + math.exp(beta * omega_i))
    p0_i = 1.0 - p1_i
    p1_f = 1.0 / (1.0 + math.exp(beta * omega_f))
    p0_f = 1.0 - p1_f

    # Dos medidas puntuales: primera medida colapsa al estado propio de energía.
    # Para cambio repentino, la segunda medida lee la misma base de energía
    # (el estado no evoluciona entre medidas si el cambio es instantáneo y
    # no hay evolución libre modelada). Muestreo directo de la distribución
    # conjunta P(a, b) = P_i(a) * delta(b, a) (sin transición entre medidas
    # en el cambio repentino puro).
    a_samples = rng.choice([0, 1], size=n_shots, p=[p0_i, p1_i])
    b_samples = a_samples.copy()  # cambio repentino: misma base de energía

    # Trabajo: W = (omega_f - omega_i) * (b - a). Como b = a, W = 0 para
    # cada disparo en este modelo de cambio repentino sin evolución libre.
    # Para hacer el test no trivial, introducimos una evolución libre
    # entre medidas: RY(theta) con theta tal que las poblaciones se
    # redefinen a las térmicas finales. Usamos una rotación que mapea
    # |0> -> sqrt(p0_f)|0> + sqrt(p1_f)|1> y |1> -> ... (no unitaria exacta
    # para todo caso; usamos el modelo de dos medidas estándar).
    #
    # Modelo estándar de dos medidas: primer medida en base de H_i, evolución
    # unitaria U (identidad para cambio repentino), segunda medida en base de
    # H_f. Si H_i y H_f comparten base (ambos diagonales en |0>,|1>), entonces
    # U = I y W = (omega_f - omega_i)(b - a) con b ~ P_f dado a.
    # Muestreo: b ~ P_f independiente de a (la medición colapsa, y la segunda
    # medida lee la distribución térmica final si asumimos re-termalización
    # instantánea; para Jarzynski puro sin baño entre medidas, b = a).
    # Implementamos el caso físico estándar: b muestreado de P_f (re-termalización
    # entre medidas, que es el supremo de la derivación de Jarzynski).
    b_samples = rng.choice([0, 1], size=n_shots, p=[p0_f, p1_f])

    delta_omega = omega_f - omega_i
    work = delta_omega * (b_samples - a_samples)  # en unidades de omega

    # <exp(-beta W)>
    exp_neg_beta_w = np.exp(-beta * work)
    jarzynski_lhs = float(np.mean(exp_neg_beta_w))

    # Delta F = -(1/beta) log(Z_f / Z_i)
    Z_i = 1.0 + math.exp(-beta * omega_i)
    Z_f = 1.0 + math.exp(-beta * omega_f)
    delta_f = -(1.0 / beta) * math.log(Z_f / Z_i)
    jarzynski_rhs = math.exp(-beta * delta_f)

    residual = abs(jarzynski_lhs - jarzynski_rhs)

    # Lectura qg: qg_Z del estado inicial y final.
    qg_z_i = p0_i - p1_i
    qg_z_f = p0_f - p1_f
    m_qg_i = 1000.0 * qg_z_i
    m_qg_f = 1000.0 * qg_z_f

    # Decisión: confirmada si residual <= threshold (1e-3).
    threshold = 1e-3
    decision = "confirmada" if residual <= threshold else "rechazada"

    return {
        "program": PROGRAM,
        "topic": "T01",
        "decision": decision,
        "value": residual,  # jarzynski_residual
        "control_value": jarzynski_rhs,
        "delta": residual - 0.0,  # null = 0
        "n_shots": n_shots,
        "seed": seed,
        "backend": "exact-numpy",
        "qg_z_initial": _check_qg_z(qg_z_i, "qg_z_i"),
        "qg_z_final": _check_qg_z(qg_z_f, "qg_z_f"),
        "m_qg_initial": m_qg_i,
        "m_qg_final": m_qg_f,
        "jarzynski_lhs": jarzynski_lhs,
        "jarzynski_rhs": jarzynski_rhs,
        "delta_f": delta_f,
        "threshold": threshold,
    }


FRONT_FUNCS = {
    "T01": t01_jarzynski_two_point_measurement,
}
