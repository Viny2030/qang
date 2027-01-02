"""P4 (simulado): aprender dos acoplamientos de un hamiltoniano a partir de conteos.

``H = J1 Z0Z1 + J2 Z1Z2 + h (X0+X1+X2)`` con ``h`` conocido, estado inicial
``|000>`` y medida en la base Z en dos tiempos. Con H real e inicial real las
probabilidades no distinguen el signo de J: se supone ``J > 0``.

Con el mismo total de disparos se comparan:
  - máxima verosimilitud sobre los 8 conteos (línea base);
  - mínimos cuadrados ponderados sobre los momentos locales ``qg_Z`` y ``qg_ZZ``
    (3 + 2 rasgos por tiempo);
y ambos con la cota de Cramér-Rao. Métrica: RMSE de ``||J_est - J||``.

SIMULACIÓN FÍSICA ESTÁNDAR. Sin hardware, sin ruido de lectura ni de compuertas,
sin ganancia medida. Backend: NumPy exacto + muestreo multinomial.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

FIELD = 1.0
TIMES = (0.5, 1.0)
TRUTH = (1.0, 0.7)
STEP = 0.005
RANGE = (0.4, 1.6)
SEED = 176002

_BITS = np.array([[(x >> (2 - q)) & 1 for q in range(3)] for x in range(8)])
_Z = 1.0 - 2.0 * _BITS
# filas: qg_Z0, qg_Z1, qg_Z2, qg_Z0Z1, qg_Z1Z2
_FEATURES = np.stack([_Z[:, 0], _Z[:, 1], _Z[:, 2], _Z[:, 0] * _Z[:, 1], _Z[:, 1] * _Z[:, 2]])


def _field() -> np.ndarray:
    x = np.zeros((8, 8))
    for state in range(8):
        for q in range(3):
            x[state, state ^ (1 << q)] = FIELD
    return x


def probabilities(couplings) -> np.ndarray:
    """P(x) con forma (n_J, n_tiempos, 8)."""
    j = np.atleast_2d(np.asarray(couplings, float))
    h = np.broadcast_to(_field(), (len(j), 8, 8)).copy()
    diag = j[:, :1] * _FEATURES[3] + j[:, 1:] * _FEATURES[4]
    idx = np.arange(8)
    h[:, idx, idx] += diag
    energy, vec = np.linalg.eigh(h)
    out = []
    for t in TIMES:
        amp = np.einsum("nxk,nk->nx", vec, np.exp(-1j * energy * t) * vec[:, 0, :])
        out.append(np.abs(amp) ** 2)
    return np.stack(out, axis=1)


def moments(p) -> np.ndarray:
    """Los cinco momentos qg de una o varias distribuciones sobre 8 resultados."""
    return np.asarray(p) @ _FEATURES.T


def build_grid() -> dict:
    axis = np.arange(RANGE[0], RANGE[1] + STEP / 2, STEP)
    j = np.array([(a, b) for a in axis for b in axis])
    p = np.concatenate([probabilities(chunk) for chunk in np.array_split(j, 20)])
    return {"j": j, "logp": np.log(np.clip(p, 1e-300, None)), "m": moments(p)}


def estimate(freq, shots_per_time: int, grid: dict, method: str) -> np.ndarray:
    """J estimado para cada réplica; ``freq`` con forma (réplicas, n_tiempos, 8)."""
    freq = np.asarray(freq, float)
    if method == "ml":
        score = freq.reshape(len(freq), -1) @ grid["logp"].reshape(len(grid["j"]), -1).T
        return grid["j"][np.argmax(score, axis=1)]
    if method != "moments":
        raise ValueError("method must be 'ml' or 'moments'.")
    observed = moments(freq).reshape(len(freq), -1)
    model = grid["m"].reshape(len(grid["j"]), -1)
    # peso 1/varianza binomial, calculado con lo observado
    w = shots_per_time / np.clip(1.0 - observed ** 2, 1.0 / shots_per_time, None)
    cost = w @ (model ** 2).T - 2.0 * (w * observed) @ model.T
    return grid["j"][np.argmin(cost, axis=1)]


def cramer_rao(shots_per_time: int, truth=TRUTH, eps: float = 1e-5) -> dict:
    """RMSE mínimo de ||J|| con todos los conteos y con los momentos locales."""
    j = np.asarray(truth, float)
    p = probabilities(j[None])[0]
    dp = np.stack([(probabilities((j + d)[None])[0] - probabilities((j - d)[None])[0]) / (2 * eps)
                   for d in eps * np.eye(2)])
    full, local = np.zeros((2, 2)), np.zeros((2, 2))
    for k in range(len(TIMES)):
        keep = p[k] > 1e-12
        full += shots_per_time * (dp[:, k, keep] / p[k, keep]) @ dp[:, k, keep].T
        mean = _FEATURES @ p[k]
        cov = (_FEATURES * p[k]) @ _FEATURES.T - np.outer(mean, mean)
        dm = dp[:, k] @ _FEATURES.T
        local += shots_per_time * dm @ np.linalg.pinv(cov) @ dm.T
    return {name: float(np.sqrt(np.trace(np.linalg.inv(f)))) for name, f in (("full", full), ("moments", local))}


def compare(shots: int = 4000, trials: int = 500, seed: int = SEED, grid: dict | None = None) -> dict:
    """``shots`` es el total, repartido por igual entre los tiempos."""
    grid = build_grid() if grid is None else grid
    per_time = shots // len(TIMES)
    p = probabilities(np.array([TRUTH]))[0]
    rng = np.random.default_rng(seed)
    freq = np.stack([rng.multinomial(per_time, row / row.sum(), size=trials) for row in p], axis=1) / per_time
    result = {"crb": cramer_rao(per_time)}
    for method in ("ml", "moments"):
        error = estimate(freq, per_time, grid, method) - np.asarray(TRUTH)
        result[method] = {"rmse": float(np.sqrt(np.mean(np.sum(error ** 2, axis=1)))),
                          "bias": [float(b) for b in error.mean(axis=0)]}
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    grid = build_grid()
    rows = []
    for shots in (1000, 4000, 16000):
        r = compare(shots, args.trials, args.seed, grid)
        rows.append({"N": shots, "ml": round(r["ml"]["rmse"], 5), "moments": round(r["moments"]["rmse"], 5),
                     "crb_full": round(r["crb"]["full"], 5), "crb_moments": round(r["crb"]["moments"], 5)})
    print(json.dumps({"truth": TRUTH, "trials": args.trials, "seed": args.seed,
                      "backend": "numpy exacto + multinomial (simulado)", "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
