"""P3 Óptica (simulado): indistinguibilidad por Hong-Ou-Mandel / SWAP test.

Modelo declarado: dos fotones con indistinguibilidad ``M = |<a|b>|^2`` y
envolventes gaussianas dan coincidencias ``P_c(tau) = (1 - M exp(-(tau/s)^2))/2``.
En ``tau = 0``, ``P_c`` es la probabilidad de leer 1 en el ancilla de un SWAP
test, así que ``qg = 1 - 2 P_c = M`` y coincide con la visibilidad
``V = 1 - P_c/P_dist``.

Con el mismo total de disparos se comparan:
  - lectura directa ``qg`` en ``tau = 0`` (supone calibrada la posición del valle);
  - línea base: ajuste del valle HOM en varios retardos, con la posición libre.

SIMULACIÓN FÍSICA ESTÁNDAR. Anchura ``s`` supuesta conocida. Sin fotones reales,
sin hardware, sin ganancia medida. Backend: NumPy (muestreo binomial).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang.qecho import invert_readout  # noqa: E402

SIGMA_TAU = 1.0
DELAYS = np.linspace(-3.0, 3.0, 13)
TAU0_GRID = np.linspace(-1.0, 1.0, 401)
# Diseño de tres retardos (25/50/25 % de los disparos): línea base más fuerte que la rejilla uniforme.
THREE_DELAYS = np.array([-0.7, 0.0, 0.7])
THREE_WEIGHTS = (1, 2, 1)
SHOTS = 13_000
TRIALS = 2_000
SEED = 176001


def coincidence_probability(m, tau, sigma: float = SIGMA_TAU):
    """P_c = (1 - M exp(-(tau/sigma)^2)) / 2."""
    return 0.5 * (1.0 - m * np.exp(-((np.asarray(tau, float) / sigma) ** 2)))


def direct_visibility(p_read, e01: float = 0.0, e10: float = 0.0):
    """qg = 1 - 2 p, con la inversión de lectura de ``qang.qecho``."""
    mqg = 1000.0 * (1.0 - 2.0 * np.asarray(p_read, float))
    value = invert_readout(mqg, e01, e10) / 1000.0
    return float(value) if value.ndim == 0 else value


def fit_dip(taus, p_read, sigma: float = SIGMA_TAU, e01: float = 0.0, e10: float = 0.0,
            counts=None):
    """Mínimos cuadrados (ponderados por ``counts``) de (V, tau0): V en forma cerrada sobre una rejilla de tau0."""
    q = np.atleast_2d(direct_visibility(p_read, e01, e10))
    g = np.exp(-(((np.asarray(taus, float)[None, :] - TAU0_GRID[:, None]) / sigma) ** 2))
    n = np.ones(g.shape[1]) if counts is None else np.asarray(counts, float)
    norm = np.sum(g * g * n, axis=1)
    proj = (q * n) @ g.T
    best = np.argmax(proj ** 2 / norm, axis=1)
    v = proj[np.arange(len(q)), best] / norm[best]
    tau0 = TAU0_GRID[best]
    if np.ndim(p_read) == 1:
        return float(v[0]), float(tau0[0])
    return v, tau0


def swap_circuit_qg(x, y) -> float:
    """qg del ancilla en el circuito SWAP test de ``qang.ibm`` (statevector): |<x|y>|^2."""
    from qiskit.quantum_info import Statevector

    from qang.ibm import swap_test_circuit

    state = Statevector(swap_test_circuit(x, y, measure=False))
    p0, p1 = state.probabilities([0])
    return float(p0 - p1)


def _summary(estimates, truth: float) -> dict:
    mean = float(np.mean(estimates))
    var = float(np.var(estimates, ddof=1))
    return {"media": mean, "bias": mean - truth, "std": var ** 0.5, "var": var}


def compare(m: float, shots: int = SHOTS, trials: int = TRIALS, tau0: float = 0.0,
            e01: float = 0.0, e10: float = 0.0, seed: int = SEED,
            delays=DELAYS, weights=None) -> dict:
    """Lectura directa frente a ajuste del valle, con el mismo total de disparos."""
    rng = np.random.default_rng(seed)

    def read(p):
        return p * (1.0 - e10) + (1.0 - p) * e01

    p_zero = read(coincidence_probability(m, -tau0))
    direct = direct_visibility(rng.binomial(shots, p_zero, size=trials) / shots, e01, e10)
    delays = np.asarray(delays, float)
    w = np.ones(len(delays)) if weights is None else np.asarray(weights, float)
    n = np.floor(shots * w / w.sum()).astype(int)
    p_scan = read(coincidence_probability(m, delays - tau0))
    counts = rng.binomial(n, p_scan, size=(trials, len(delays)))
    fitted, _ = fit_dip(delays, counts / n, e01=e01, e10=e10, counts=n)
    return {"direct": _summary(direct, m), "fit": _summary(fitted, m)}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shots", type=int, default=SHOTS)
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    rows = []
    for m in (0.5, 0.9, 0.99):
        for tau0 in (0.0, 0.1, 0.5):
            r = compare(m, args.shots, args.trials, tau0, 0.03, 0.02, args.seed)
            three = compare(m, args.shots, args.trials, tau0, 0.03, 0.02, args.seed,
                            delays=THREE_DELAYS, weights=THREE_WEIGHTS)["fit"]
            rows.append({"M": m, "tau0": tau0,
                         "fit3_bias": round(three["bias"], 5), "fit3_std": round(three["std"], 5), **{
                f"{name}_{key}": round(r[name][key], 5)
                for name in ("direct", "fit") for key in ("bias", "std")
            }})
    print(json.dumps({"shots": args.shots, "trials": args.trials, "seed": args.seed,
                      "e01": 0.03, "e10": 0.02, "backend": "numpy binomial (simulado)",
                      "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
