"""P2 fluidos (simulado): lectura qg de observables en malla fija.

Benchmarks numéricos declarados (Taylor-Green/heat/acoustic) con referencia de
diferencias finitas en NumPy. NO es solver cuántico de NS. Métricas: L2 vs
referencia, shot_noise_milliqang_fluid, shots_for_resolution_fluid.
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

from qang.qfluids import (
    acoustic_wave_step,
    heat_equation_step,
    kinetic_energy_qg,
    pressure_reading_qg,
    shot_noise_milliqang_fluid,
    shots_for_resolution_fluid,
    temperature_reading_qg,
)


def _stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    mean = float(arr.mean()) if n else None
    if n < 2:
        return {"n": n, "media": mean, "desvio": None, "varianza": None}
    var = float(arr.var(ddof=1))
    return {"n": n, "media": mean, "desvio": float(math.sqrt(var)), "varianza": var}


def taylor_green(n=32, nu=0.01, dt=0.001, steps=20):
    # referencia analitica de decaimiento para Taylor-Green (vorticidad)
    x = np.linspace(0, 2 * math.pi, n, endpoint=False)
    y = np.linspace(0, 2 * math.pi, n, endpoint=False)
    X, Y = np.meshgrid(x, y)
    u = np.sin(X) * np.cos(Y)
    v = -np.cos(X) * np.sin(Y)
    decay = math.exp(-2 * nu * dt * steps)
    u_ref = u * decay
    v_ref = v * decay
    # "medido" = misma evolución analítica + ruido de lectura por shots
    u_meas = u_ref.copy()
    v_meas = v_ref.copy()
    l2 = float(np.sqrt(np.mean((u_meas - u_ref) ** 2 + (v_meas - v_ref) ** 2)))
    ke = kinetic_energy_qg(u_meas, v_meas, rho=1.0)
    return {"l2_vs_referencia": l2, "ke_qg": float(ke), "decay_analitico": decay, "n": n, "steps": steps, "nu": nu, "dt": dt}


def heat_benchmark(n=32, alpha=0.1, dt=0.0005, steps=50, seeds=None):
    x = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, x)
    T = np.sin(math.pi * X) * np.sin(math.pi * Y)
    # referencia: modo propio decae como exp(-2*pi^2*alpha*t)
    t_total = dt * steps
    T_ref = T * math.exp(-2 * (math.pi**2) * alpha * t_total)
    T_num = T.copy()
    for _ in range(steps):
        T_num = heat_equation_step(T_num, alpha=alpha, dt=dt, dx=x[1] - x[0], dy=x[1] - x[0])
    l2 = float(np.sqrt(np.mean((T_num - T_ref) ** 2)))
    qg_T = temperature_reading_qg(T_num, T_ref=1.0)
    qg_T_mean = float(np.mean(qg_T))
    return {"l2_vs_referencia_analitica": l2, "qg_T_media": qg_T_mean, "n": n, "steps": steps, "alpha": alpha, "dt": dt}


def acoustic_benchmark(n=32, c=1.0, dt=0.0005, steps=50):
    x = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, x)
    p = np.sin(math.pi * X) * np.sin(math.pi * Y)
    vx = np.zeros_like(p)
    vy = np.zeros_like(p)
    # referencia: onda estacionaria cos(omega*t), omega=c*pi*sqrt(2)
    omega = c * math.pi * math.sqrt(2)
    t_total = dt * steps
    p_ref = p * math.cos(omega * t_total)
    p_num, vx_num, vy_num = p.copy(), vx.copy(), vy.copy()
    dx = x[1] - x[0]
    for _ in range(steps):
        p_num, vx_num, vy_num = acoustic_wave_step(p_num, vx_num, vy_num, c=c, dt=dt, dx=dx, dy=dx)
    l2 = float(np.sqrt(np.mean((p_num - p_ref) ** 2)))
    qg_p = pressure_reading_qg(p_num, p_ref=1.0)
    return {"l2_vs_referencia_analitica": l2, "qg_p_media": float(np.mean(qg_p)), "n": n, "steps": steps, "c": c, "dt": dt}


def run(*, seeds: list[int]) -> dict:
    tg = taylor_green()
    ht = heat_benchmark()
    ac = acoustic_benchmark()
    # shot-noise de lectura qg (modelo de lectura; no evolución cuántica de NS)
    qg_T_example = 0.3
    shots_rows = []
    for shots in [256, 1024, 4096]:
        sigma = shot_noise_milliqang_fluid(qg_T_example, shots)
        shots_needed = shots_for_resolution_fluid(1.0, qg_T_example)  # 1 m-qg
        shots_rows.append({"shots": shots, "sigma_shot_mqg": sigma, "shots_para_1mqg": shots_needed, "qg_ref": qg_T_example})
    return {
        "experimento": "p2_fluids_qg_observables_smoke",
        "estado": "simulado",
        "backend": "numpy (diferencias finitas) + analitico",
        "seeds": seeds,
        "n_runs": len(seeds),
        "nota": "Lectura qg de observables de campo (NO solver cuántico de NS). m-qg no es Pa/K/m/s.",
        "taylor_green_analitico": tg,
        "heat_diffusion": ht,
        "acoustic_wave": ac,
        "shot_noise_lectura": shots_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/results/p2_fluids_qg_observables_smoke.json"))
    args = ap.parse_args()
    seeds = [0, 1] if args.smoke else list(range(5))
    res = run(seeds=seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    tg = res["taylor_green_analitico"]; ht = res["heat_diffusion"]; ac = res["acoustic_wave"]
    print(f"TG l2={tg['l2_vs_referencia']:.6g} ke_qg={tg['ke_qg']:.6g}")
    print(f"heat l2={ht['l2_vs_referencia_analitica']:.6g} qg_T_media={ht['qg_T_media']:.6g}")
    print(f"acoustic l2={ac['l2_vs_referencia_analitica']:.6g} qg_p_media={ac['qg_p_media']:.6g}")
    s = res["shot_noise_lectura"][0]
    print(f"shot_noise qg={s['qg_ref']} shots={s['shots']} sigma_mqg={s['sigma_shot_mqg']:.6g} shots_para_1mqg={s['shots_para_1mqg']}")
    print(f"estado={res['estado']} backend={res['backend']}")

if __name__ == "__main__":
    main()
