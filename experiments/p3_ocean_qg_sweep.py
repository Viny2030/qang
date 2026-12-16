"""P3 Agua (simulado): barrido con ruido de medición sobre `qang.qocean`.

Hidrodinámica costera determinista (cap. 99) + ruido gaussiano declarado sobre
los tres observables medidos (nivel en el mareógrafo, celeridad y fase de
llegada), con semillas fijas. Métricas resumen: media, desvío y varianza en
unidades físicas (sin qang) y en m-qg / qga (con qang).

SIMULACIÓN FÍSICA ESTÁNDAR. No datos reales, no asimilación, no pronóstico de
mareas ni hardware. `m-qg` no es metro, m/s ni rad. Backend: NumPy exacto.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang import qocean as O  # noqa: E402

# --- Escenario declarado (idéntico al cap. 99) ---
NX, DX, DT, N_STEPS = 64, 250.0, 10.0, 30
GAUGE_IDX = 48
AMP_M, CENTER_M, SIGMA_M = 0.5, 8000.0, 1200.0
DEPTH_SHORE_M, DEPTH_OFFSHORE_M = 2.0, 30.0
DEPTH_BIAS = 1.01
PERIOD_S = 200.0
N_SHOTS = 10000

# --- Ruido de medición declarado (sigma por semilla) ---
NOISE = {
    "eta_gauge_m": 1.0e-3,   # m
    "celerity_m_s": 0.02,    # m/s
    "arrival_phase_rad": 0.005,  # rad
}


def _stats(values):
    arr = np.asarray(values, float)
    n = int(arr.size)
    mean = float(arr.mean()) if n else None
    if n < 2:
        return {"n": n, "media": mean, "desvio": None, "varianza": None}
    var = float(arr.var(ddof=1))
    return {"n": n, "media": mean, "desvio": float(math.sqrt(var)), "varianza": var}


def _run(depth: np.ndarray) -> dict:
    """Estado truth o medido: nivel en el mareógrafo y fase lineal al final."""
    eta = O.gaussian_surface(NX, AMP_M, CENTER_M, SIGMA_M, DX)
    u = np.zeros(NX + 1, dtype=float)
    peak = float(eta[GAUGE_IDX])
    for _ in range(N_STEPS):
        eta, u = O.shallow_water_step(eta, u, depth, DT, DX)
        peak = max(peak, float(eta[GAUGE_IDX]))
    c_gauge = O.celerity_m_s(float(depth[GAUGE_IDX]))
    omega = 2.0 * math.pi / PERIOD_S
    phase = (omega * GAUGE_IDX * DX / c_gauge - omega * N_STEPS * DT) % (2.0 * math.pi)
    return {
        "eta_gauge_m": peak,
        "celerity_m_s": c_gauge,
        "arrival_phase_rad": phase,
    }


def truth_obs() -> dict:
    return _run(O.linear_depth(NX, DEPTH_SHORE_M, DEPTH_OFFSHORE_M))


def measured_obs(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    base = _run(O.linear_depth(NX, DEPTH_SHORE_M, DEPTH_OFFSHORE_M) * DEPTH_BIAS)
    return {k: float(base[k] + rng.normal(0.0, NOISE[k])) for k in base}


def run(*, seeds):
    truth = truth_obs()
    rows = []
    for seed in seeds:
        meas = measured_obs(int(seed))
        base = O.compare_without_qang(truth, meas)
        q = O.compare_with_qang(truth, meas, 1.0, 10.0, N_SHOTS)
        rows.append({"seed": int(seed), "sin_qang": base, "con_qang": q})

    def col(section, key):
        return [r[section][key] for r in rows if key in r[section]]

    metrics = {}
    for key in ("abs_err_eta_gauge_m", "abs_err_celerity_m_s", "abs_err_arrival_phase_rad"):
        metrics[key] = _stats(col("sin_qang", key))
    for key in (
        "eta_error_mqg",
        "celerity_error_mqg",
        "phase_error_qga",
        "max_abs_error_mqg",
        "phase_shot_sigma_mqg",
    ):
        metrics[key] = _stats(col("con_qang", key))

    return {
        "experimento": "p3_ocean_qg_sweep",
        "estado": "simulado",
        "clasificacion": "simulacion fisica estandar",
        "backend": "numpy/exacto",
        "seeds": list(seeds),
        "n_runs": len(seeds),
        "escenario": {
            "grid": NX, "dx_m": DX, "dt_s": DT, "pasos": N_STEPS,
            "gauge_idx": GAUGE_IDX, "amplitud_m": AMP_M,
            "depth_shore_m": DEPTH_SHORE_M, "depth_offshore_m": DEPTH_OFFSHORE_M,
            "depth_bias": DEPTH_BIAS, "n_shots": N_SHOTS,
        },
        "ruido_declarado_sigma": NOISE,
        "metricas": metrics,
        "por_semilla": rows,
        "nota": (
            "Ruido gaussiano declarado sobre observables del cap. 99; sin datos "
            "reales, asimilación ni pronóstico de mareas. m-qg no es metro ni m/s; "
            "qga no es rad leído."
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/results/p3_ocean_qg_sweep.json"))
    args = ap.parse_args()
    seeds = [0, 1] if args.smoke else list(range(5))
    res = run(seeds=seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    for key, st in res["metricas"].items():
        print(f"{key}: media={st['media']:.6g} desvio={st['desvio']:.6g} varianza={st['varianza']:.6g}")
    print(f"backend={res['backend']} seeds={res['seeds']} estado={res['estado']}")


if __name__ == "__main__":
    main()
