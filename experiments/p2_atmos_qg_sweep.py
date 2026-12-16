"""P2 Aire (simulado): barrido con ruido de medición sobre `qang.qatmos`.

Advección-difusión 2D determinista (cap. 98) + ruido gaussiano declarado sobre
los tres observables medidos (campo medio, velocidad y dirección del viento),
con semillas fijas. Métricas resumen: media, desvío y varianza en unidades
físicas (sin qang) y en m-qg / qga (con qang).

SIMULACIÓN FÍSICA ESTÁNDAR. No datos reales, no NWP, no asimilación, no
hardware. `m-qg` no es kelvin, m/s ni rad. Backend: NumPy exacto.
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

from qang import qatmos as A  # noqa: E402

# --- Escenario declarado (idéntico al cap. 98) ---
NX, NY = 32, 32
DX = DY = 1000.0
AMP = 10.0
CENTER = (15000.0, 15000.0)
SIGMA = (4000.0, 4000.0)
U, V = 8.0, 3.0
DT = 60.0
STEPS = 5
KAPPA_TRUTH = 0.0
KAPPA_MEAS = 50.0
FIELD_REF = 1.0
WIND_REF = 10.0
N_SHOTS = 10000

# --- Ruido de medición declarado (sigma por semilla) ---
NOISE = {
    "field_mean": 1.0e-3,   # unidades del campo (declaradas)
    "wind_speed": 0.05,     # m/s
    "wind_dir_rad": 0.005,  # rad
}


def _stats(values):
    arr = np.asarray(values, float)
    n = int(arr.size)
    mean = float(arr.mean()) if n else None
    if n < 2:
        return {"n": n, "media": mean, "desvio": None, "varianza": None}
    var = float(arr.var(ddof=1))
    return {"n": n, "media": mean, "desvio": float(math.sqrt(var)), "varianza": var}


def _run_field(kappa: float) -> float:
    f = A.gaussian_blob_2d(NX, NY, AMP, CENTER, SIGMA, dx=DX, dy=DY)
    for _ in range(STEPS):
        f = A.advection_diffusion_step(f, U, V, DT, DX, DY, kappa)
    return float(f.mean())


def truth_obs() -> dict:
    return {
        "field_mean": _run_field(KAPPA_TRUTH),
        "wind_speed": math.hypot(U, V),
        "wind_dir_rad": math.atan2(V, U),
    }


def measured_obs(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    base = {
        "field_mean": _run_field(KAPPA_MEAS),
        "wind_speed": 8.6,
        "wind_dir_rad": 0.37,
    }
    return {
        k: float(base[k] + rng.normal(0.0, NOISE[k])) for k in base
    }


def run(*, seeds):
    truth = truth_obs()
    rows = []
    for seed in seeds:
        meas = measured_obs(seed)
        base = A.compare_without_qang(truth, meas)
        q = A.compare_with_qang(truth, meas, FIELD_REF, WIND_REF, N_SHOTS)
        rows.append({"seed": int(seed), "sin_qang": base, "con_qang": q})

    def col(section, key):
        return [r[section][key] for r in rows if key in r[section]]

    metrics = {}
    for key in ("abs_err_field_mean", "abs_err_wind_speed", "abs_err_wind_dir_rad"):
        metrics[key] = _stats(col("sin_qang", key))
    for key in (
        "field_error_mqg",
        "wind_error_mqg",
        "wind_dir_error_qga",
        "max_abs_error_mqg",
        "wind_dir_shot_sigma_mqg",
    ):
        metrics[key] = _stats(col("con_qang", key))

    return {
        "experimento": "p2_atmos_qg_sweep",
        "estado": "simulado",
        "clasificacion": "simulacion fisica estandar",
        "backend": "numpy/exacto",
        "seeds": list(seeds),
        "n_runs": len(seeds),
        "escenario": {
            "grid": [NX, NY], "dx_dy_m": [DX, DY], "amplitud": AMP,
            "u_m_s": U, "v_m_s": V, "dt_s": DT, "pasos": STEPS,
            "kappa_truth": KAPPA_TRUTH, "kappa_measured": KAPPA_MEAS,
            "field_ref": FIELD_REF, "wind_ref": WIND_REF, "n_shots": N_SHOTS,
        },
        "ruido_declarado_sigma": NOISE,
        "metricas": metrics,
        "por_semilla": rows,
        "nota": (
            "Ruido gaussiano declarado sobre observables del cap. 98; sin datos "
            "reales, NWP ni hardware. m-qg no es kelvin ni m/s; qga no es rad leido."
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/results/p2_atmos_qg_sweep.json"))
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
