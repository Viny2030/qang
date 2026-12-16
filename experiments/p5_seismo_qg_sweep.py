"""P5 Tierra (simulado): barrido con ruido de medición sobre `qang.qseismo`.

Sismología de ondas 1D determinista (cap. 100) + ruido gaussiano declarado
sobre los cuatro observables medidos (desplazamiento, velocidad, llegada y
energía), con semillas fijas. Métricas resumen: media, desvío y varianza en
unidades físicas (sin qang) y en m-qg (con qang).

SIMULACIÓN FÍSICA ESTÁNDAR. No datos reales, no inversión sismológica, no
predicción de terremotos ni hardware. `m-qg` no es metro, m/s, s ni Joule.
Backend: NumPy exacto.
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

from qang import qseismo as S  # noqa: E402

# --- Escenario declarado (idéntico al cap. 100) ---
NX, DX, DT, N_STEPS = 201, 10.0, 0.001, 900
SOURCE_IDX, RECV_IDX = 20, 140
F0, T0, THRESH = 8.0, 0.08, 1e-8
C, C_BIAS = 2000.0, 1.02
DISP_REF, VEL_REF, ENERGY_REF = 1e-6, 1e-5, 1e-9
N_SHOTS = 10000

# --- Ruido de medición declarado (sigma por semilla) ---
NOISE = {
    "peak_displacement_m": 1.0e-8,   # m
    "peak_velocity_m_s": 1.0e-6,     # m/s
    "arrival_s": 1.0e-4,             # s
    "energy_proxy": 1.0e-10,         # proxy adimensional
}


def _stats(values):
    arr = np.asarray(values, float)
    n = int(arr.size)
    mean = float(arr.mean()) if n else None
    if n < 2:
        return {"n": n, "media": mean, "desvio": None, "varianza": None}
    var = float(arr.var(ddof=1))
    return {"n": n, "media": mean, "desvio": float(math.sqrt(var)), "varianza": var}


def _run(c: float) -> dict:
    u = np.zeros(NX)
    up = np.zeros(NX)
    trace = []
    peak_u = peak_v = energy = 0.0
    for i in range(N_STEPS):
        src = S.ricker_source(i * DT, F0, T0)
        u, up = S.elastic_wave_step_1d(u, up, c, DT, DX, source=src, source_index=SOURCE_IDX)
        ui = float(u[RECV_IDX])
        peak_u = max(peak_u, abs(ui))
        peak_v = max(peak_v, abs((ui - float(up[RECV_IDX])) / DT))
        energy += ui * ui
        trace.append(ui)
    idx = S.arrival_sample(np.asarray(trace), THRESH)
    return {
        "peak_displacement_m": peak_u,
        "peak_velocity_m_s": peak_v,
        "arrival_s": (idx * DT) if idx >= 0 else float("nan"),
        "energy_proxy": energy,
    }


def truth_obs() -> dict:
    return _run(C)


def measured_obs(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    base = _run(C * C_BIAS)
    return {k: float(base[k] + rng.normal(0.0, NOISE[k])) for k in NOISE}


def run(*, seeds):
    truth = truth_obs()
    rows = []
    for seed in seeds:
        meas = measured_obs(int(seed))
        base = S.compare_without_qang(truth, meas)
        q = S.compare_with_qang(truth, meas, DISP_REF, VEL_REF, ENERGY_REF, N_SHOTS)
        rows.append({"seed": int(seed), "sin_qang": base, "con_qang": q})

    def col(section, key):
        return [r[section][key] for r in rows if key in r[section]]

    metrics = {}
    for key in (
        "abs_err_peak_displacement_m",
        "abs_err_peak_velocity_m_s",
        "abs_err_arrival_s",
        "abs_err_energy_proxy",
    ):
        metrics[key] = _stats(col("sin_qang", key))
    for key in (
        "displacement_error_mqg",
        "velocity_error_mqg",
        "arrival_error_mqg",
        "energy_error_mqg",
        "max_abs_error_mqg",
        "shot_sigma_mqg",
    ):
        metrics[key] = _stats(col("con_qang", key))

    return {
        "experimento": "p5_seismo_qg_sweep",
        "estado": "simulado",
        "clasificacion": "simulacion fisica estandar",
        "backend": "numpy/exacto",
        "seeds": list(seeds),
        "n_runs": len(seeds),
        "escenario": {
            "nx": NX, "dx_m": DX, "dt_s": DT, "pasos": N_STEPS,
            "c_m_s": C, "c_bias": C_BIAS, "n_shots": N_SHOTS,
        },
        "ruido_declarado_sigma": NOISE,
        "metricas": metrics,
        "por_semilla": rows,
        "nota": (
            "Ruido gaussiano declarado sobre observables del cap. 100; sin datos "
            "reales, inversión sismológica ni predicción de terremotos. m-qg no "
            "es metro, m/s, s ni Joule."
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/results/p5_seismo_qg_sweep.json"))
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
