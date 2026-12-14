"""P1 sweep (simulado): termodinámica qubit 2 niveles en unidades qg.

- Jarzynski (T01-style, quench repentino): residual <exp(-beta W)> - exp(-beta dF)
  exacto + estimación Monte Carlo por seeds (shots finitos).
- Otto/Carnot: identidades exactas (eta, Sigma) para parámetros declarados.

No afirma ventaja termodinámica/cuántica ni hardware. m-qg no es energía.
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

from qang.qthermo import quantum_carnot, quantum_otto, work_variance_qg
from qang.qv027_fronts import t01_jarzynski_two_point_measurement


def _stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    mean = float(arr.mean()) if n else None
    if n < 2:
        return {"n": n, "media": mean, "desvio": None, "varianza": None}
    var = float(arr.var(ddof=1))
    return {"n": n, "media": mean, "desvio": float(math.sqrt(var)), "varianza": var}


def _jarzynski_mc(beta: float, omega_i: float, omega_f: float, n_shots: int, rng: np.random.Generator, p_readout: float = 0.0) -> dict:
    # Quench repentino, misma base de energia (H = omega |1><1|).
    # Dos medidas puntuales: n ~ p_i (termico inicial), m = n (evolucion identidad),
    # W = omega_f*m - omega_i*n. p_readout: bitflip simetrico toy (declarado).
    p1_i = 1.0 / (1.0 + math.exp(beta * omega_i))
    n_true = (rng.random(n_shots) < p1_i).astype(float)  # 1=excited
    if p_readout > 0.0:
        flip_n = rng.random(n_shots) < p_readout
        flip_m = rng.random(n_shots) < p_readout
        n_obs = np.where(flip_n, 1.0 - n_true, n_true)
        m_obs = np.where(flip_m, 1.0 - n_true, n_true)
    else:
        n_obs = n_true
        m_obs = n_true
    w = omega_f * m_obs - omega_i * n_obs
    lhs = float(np.mean(np.exp(-beta * w)))
    z_i = 1.0 + math.exp(-beta * omega_i)
    z_f = 1.0 + math.exp(-beta * omega_f)
    delta_f = -(1.0 / beta) * math.log(z_f / z_i)
    rhs = float(math.exp(-beta * delta_f))
    return {"jarzynski_lhs_mc": lhs, "jarzynski_rhs_exact": rhs, "residual_mc": abs(lhs - rhs), "delta_f": delta_f, "p_readout": p_readout}


def run(*, seeds: list[int], n_shots: int, p_readout: float = 0.0) -> dict:
    # Casos declarados (simulado). Incluye caso nulo (control) y quench no nulo.
    cases = [
        {"beta": 1.0, "omega_i": 1.0, "omega_f": 1.0, "label": "control_nulo"},
        {"beta": 1.0, "omega_i": 1.0, "omega_f": 1.5, "label": "quench_0.5"},
        {"beta": 0.7, "omega_i": 0.8, "omega_f": 1.6, "label": "quench_beta0.7"},
    ]
    jar_rows = []
    for case in cases:
        residuals = []
        lhs_vals = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            r = _jarzynski_mc(case["beta"], case["omega_i"], case["omega_f"], n_shots, rng, p_readout=p_readout)
            residuals.append(r["residual_mc"])
            lhs_vals.append(r["jarzynski_lhs_mc"])
        exact_front = t01_jarzynski_two_point_measurement(
            beta=case["beta"], omega_i=case["omega_i"], omega_f=case["omega_f"], n_shots=n_shots, seed=seeds[0]
        ) if case["label"] == "control_nulo" else None
        jar_rows.append(
            {
                **case,
                "n_shots": n_shots,
                "p_readout_toy": p_readout,
                "residual_mc": _stats(residuals),
                "lhs_mc": _stats(lhs_vals),
                "rhs_exact": _jarzynski_mc(case["beta"], case["omega_i"], case["omega_f"], n_shots, np.random.default_rng(0), p_readout=0.0)["jarzynski_rhs_exact"],
                "front_t01_control": {k: exact_front[k] for k in ["value", "decision", "backend", "seed"]} if exact_front else None,
            }
        )

    # Otto/Carnot exactos (identidades; sin ruido)
    otto = quantum_otto(1.0, 2.0, 0.5, 1.0)
    carnot = quantum_carnot(0.5, 1.0)
    otto_row = {
        "eta_otto": otto["eta_otto"],
        "eta_carnot": otto["eta_carnot"],
        "sigma": otto["Sigma"],
        "work_variance_qg_delta_omega_2_qg0": work_variance_qg(2.0, 0.0),
        "m_qg_c": otto["m_c"],
        "m_qg_h": otto["m_h"],
    }
    return {
        "experimento": "p1_thermo_jarzynski_otto_sweep",
        "estado": "simulado",
        "backend": "numpy-rng (MC) + exact-numpy (identidades)",
        "seeds": seeds,
        "n_runs": len(seeds),
        "p_readout_toy": p_readout,
        "nota": "m-qg es lectura angular-probabilistica; no es energia (mHa/Ha). p_readout_toy es bitflip simetrico declarado (no calibracion).",
        "jarzynski": jar_rows,
        "otto_carnot_exact": {"otto": otto_row, "carnot_eta": carnot["eta"], "carnot_sigma": carnot["Sigma"]},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--p-readout", type=float, default=0.0, help="bitflip simetrico toy en lectura (declarado)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/results/p1_thermo_jarzynski_otto_sweep.json"))
    args = ap.parse_args()
    seeds = list(range(args.seeds if not args.smoke else 2))
    shots = 256 if args.smoke else args.shots
    res = run(seeds=seeds, n_shots=shots, p_readout=args.p_readout)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in res["jarzynski"]:
        r = row["residual_mc"]
        print(f"case={row['label']} beta={row['beta']} wi={row['omega_i']} wf={row['omega_f']} residual_media={r['media']:.6g} residual_var={r['varianza']} n={r['n']}")
    o = res["otto_carnot_exact"]["otto"]
    print(f"otto eta={o['eta_otto']} eta_carnot={o['eta_carnot']} sigma={o['sigma']:.6g} varW_qg0={o['work_variance_qg_delta_omega_2_qg0']}")
    print(f"estado={res['estado']} backend={res['backend']} seeds={len(seeds)} out={args.out}")


if __name__ == "__main__":
    main()
