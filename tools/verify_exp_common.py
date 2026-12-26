"""Utilidades compartidas para los verificadores experimentales F1--F8.

Resolucion angular fijada por el proyecto: N = 65536 shots,
sigma = qang.qga.angle_sigma_qga(N) qga y umbral de falsacion 5*sigma.
Cada estimacion independiente es un ensayo de Bernoulli: exito si la distancia
circular al valor predicho no excede el umbral. Bajo la hipotesis nula de fase
uniforme en [0, 1000) qga, p0 = 2*delta/1000. Todo resultado se etiqueta
explicitamente como ``exact``, ``simulado`` o ``unverified``.
"""
from __future__ import annotations

import cmath
import math
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from qang.qga import cone_phase_qga
from qang.geometric import geometric_phase_qg, pancharatnam_phase
from qang.qecho import invert_readout
from qang.qfalsify import binom_upper, decide
from qang.qga import angle_sigma_qga, azimuth_qga
from qang.phase import QangPhi

QGA_PER_TURN: float = 1000.0
SHOTS: int = 65_536
E01: float = 0.02
E10: float = 0.06
SEED: int = 21
CONE_LOOP_POINTS = 4096
N_ESTIMATES: int = 600
ALPHA: float = 0.05
SIGMA_QGA: float = float(angle_sigma_qga(SHOTS))
DELTA_5SIGMA_QGA: float = 3.108
P0_HIT: float = 2.0 * DELTA_5SIGMA_QGA / QGA_PER_TURN

RESOLUTION_TABLE: Tuple[Tuple[int, float, float], ...] = (
    (16_384, 1.243, 6.217),
    (32_768, 0.879, 4.396),
    (65_536, 0.622, 3.108),
)


def circular_distance_qga(a: float, b: float) -> float:
    """Distancia minima en el circulo de 1000 qga entre dos lecturas angulares."""
    d = abs((a - b) % QGA_PER_TURN)
    return min(d, QGA_PER_TURN - d)


def phase_qga_from_complex(z: complex) -> float:
    """Invierte un numero unitario con QangPhi.from_complex y devuelve qga."""
    return float((QangPhi.from_complex(z).phi * QGA_PER_TURN) % QGA_PER_TURN)


def signal_phase_qga(signal_turns: float) -> float:
    """Codifica una senal adimensional como fase qg_Phi y la lee en qga."""
    return phase_qga_from_complex(cmath.exp(2j * math.pi * float(signal_turns)))


def born_p0(signal_turns: float, basis: str) -> float:
    """P(0) del circuito H - RZ(2 pi s) medido en la base X o Y (regla de Born)."""
    h = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    phi = 2.0 * math.pi * float(signal_turns)
    rz = np.diag([cmath.exp(-0.5j * phi), cmath.exp(0.5j * phi)])
    psi = rz @ h @ np.array([1.0, 0.0], dtype=complex)
    rotation = h if basis == "X" else h @ np.diag([1.0, -1.0j])
    return float(abs((rotation @ psi)[0]) ** 2)


def noisy_phase_samples(signal_turns: float, rng: np.random.Generator) -> np.ndarray:
    """Estima la fase M veces a partir de conteos: SHOTS disparos en X y en Y.

    Cada disparo sale de la regla de Born del circuito, sufre el error de lectura
    (e01, e10) y la media se corrige con la inversion afin. La dispersion de las
    estimaciones viene del muestreo, no de un sigma impuesto. Comprueba como se
    codifica y se lee un numero, no el modelo fisico del que sale ese numero.
    """
    means = []
    for basis in ("X", "Y"):
        p0 = born_p0(signal_turns, basis)
        p0_read = p0 * (1.0 - E01) + (1.0 - p0) * E10
        counts = rng.binomial(SHOTS, min(max(p0_read, 0.0), 1.0), size=N_ESTIMATES)
        mqg = 1000.0 * (2.0 * counts / SHOTS - 1.0)
        means.append([invert_readout(float(m), E01, E10) for m in mqg])
    return np.asarray([azimuth_qga(float(x), float(y)) for x, y in zip(*means)])


def falsify_angular(prediction_qga: float, samples: Sequence[float]) -> Tuple[str, int, float]:
    """Devuelve (decision, aciertos, p_valor) segun qang.qfalsify."""
    hits = int(sum(circular_distance_qga(float(s), prediction_qga) <= DELTA_5SIGMA_QGA for s in samples))
    p_value = float(binom_upper(hits, len(samples), P0_HIT))
    return decide(hits, len(samples), P0_HIT, ALPHA), hits, p_value


def geometric_cone_qga(qg_z: float) -> float:
    """Fase geometrica exacta de un cono cerrado: 1000*p0 mod 1000 (angulo solido)."""
    return float(cone_phase_qga(max(-1.0, min(1.0, float(qg_z)))))


def pancharatnam_loop_qga(qg_z: float) -> float:
    """Fase de Pancharatnam del mismo cono, como lazo discreto de CONE_LOOP_POINTS estados.

    Calculo independiente del anterior; converge a la fase exacta con error O(1/N^2).
    Un lazo de pocos puntos NO es un cono: con 4 puntos la fase es la de un cuadrado.
    """
    z = max(-1.0, min(1.0, float(qg_z)))
    theta = math.acos(z)
    path = [
        (math.sin(theta) * math.cos(a), math.sin(theta) * math.sin(a), z)
        for a in (2.0 * math.pi * k / CONE_LOOP_POINTS for k in range(CONE_LOOP_POINTS))
    ]
    return phase_qga_from_complex(geometric_phase_qg(path).value)


def pancharatnam_qga(states: Iterable[np.ndarray]) -> float:
    """Fase de Pancharatnam de un lazo cerrado, expresada en qga."""
    gamma = pancharatnam_phase(list(states))
    return float((gamma / (2.0 * math.pi) * QGA_PER_TURN) % QGA_PER_TURN)


def emit(title: str, rows: Sequence[Tuple[str, object, str]]) -> None:
    """Imprime una fila por resultado con su etiqueta de evidencia."""
    print(title)
    for name, value, status in rows:
        print(f"  {name}: {value} [{status}]")
