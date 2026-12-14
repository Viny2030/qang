"""P1 sweep (simulado): sensor readout bias/inversion en unidades qg.

Modelo sintético (no hardware): sesgo de lectura afín + ruido de disparo binomial.
Compara crudo vs invertido. Reporta media/desvío/varianza por seeds (NA si n<2).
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

from qang.qsensors import readout_affine_invert, shot_noise_sensor_milliqang


def _stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    mean = float(arr.mean()) if n else None
    # Varianza/desvío entre seeds independientes: NA si n<2 (obs 0010).
    if n < 2:
        return {"n": n, "media": mean, "desvio": None, "varianza": None}
    var = float(arr.var(ddof=1))
    return {"n": n, "media": mean, "desvio": float(math.sqrt(var)), "varianza": var}


def run(*, seeds: list[int], shots_list: list[int], qg_true: float, e01: float, e10: float, gamma: float = 0.0) -> dict:
    # Modelo declarado (toy, simulado): contracción T1-like hacia polo qg=-1 (|1>), luego readout afín.
    # gamma=0 => sin relajación. No es calibración T1 física.
    denom = 1.0 - e01 - e10
    rows = []
    for shots in shots_list:
        raw_bias_mqg = []
        inv_bias_mqg = []
        sigma_model = shot_noise_sensor_milliqang(qg_true, shots)
        for seed in seeds:
            rng = np.random.default_rng(seed)
            qg_t1 = qg_true * (1.0 - gamma) - gamma  # toy: decaimiento hacia qg=-1
            p1_true = (1.0 - qg_t1) / 2.0
            p1_raw = (1.0 - e01) * p1_true + e10 * (1.0 - p1_true)
            counts1 = int(rng.binomial(shots, p1_raw))
            qg_raw = 1.0 - 2.0 * (counts1 / shots)
            qg_inv = readout_affine_invert(1000.0 * qg_raw, e01, e10) / 1000.0
            raw_bias_mqg.append((qg_raw - qg_true) * 1000.0)
            inv_bias_mqg.append((qg_inv - qg_true) * 1000.0)
        rows.append(
            {
                "shots": shots,
                "gamma_t1_toy": gamma,
                "sigma_shot_mqg_modelo": sigma_model,
                "sesgo_crudo_mqg": _stats(raw_bias_mqg),
                "sesgo_invertido_mqg": _stats(inv_bias_mqg),
            }
        )
    return {
        "experimento": "p1_sensors_readout_sweep",
        "estado": "simulado",  # modelo sintético; no hardware
        "backend": "numpy-rng",
        "qg_Z_verdadero": qg_true,
        "m_qg_verdadero": 1000.0 * qg_true,
        "e01": e01,
        "e10": e10,
        "gamma_t1_toy": gamma,
        "denominador_contraste": denom,
        "seeds": seeds,
        "n_runs": len(seeds),
        "nota": "m-qg es lectura angular-probabilistica (1000*qg_Z), no Tesla/m/s^2/mHa. gamma toy (contracción a qg=-1), no T1 físico calibrado.",
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.0, help="toy T1-like contraction toward qg=-1 (declared, no physical calibration)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/results/p1_sensors_readout_sweep.json"))
    args = ap.parse_args()
    seeds = list(range(args.seeds if not args.smoke else 2))
    shots_list = [256, 1024, 4096] if not args.smoke else [256, 1024]
    res = run(seeds=seeds, shots_list=shots_list, qg_true=0.2, e01=0.02, e10=0.03, gamma=args.gamma)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    # Resumen compacto (sin volcar JSON completo).
    for row in res["rows"]:
        c = row["sesgo_crudo_mqg"]
        i = row["sesgo_invertido_mqg"]
        print(
            f"shots={row['shots']} sigma_model_mqg={row['sigma_shot_mqg_modelo']:.3f} "
            f"crudo_media={c['media']:.3f} crudo_var={c['varianza']} "
            f"inv_media={i['media']:.3f} inv_var={i['varianza']} n={c['n']}"
        )
    print(f"estado={res['estado']} backend={res['backend']} seeds={len(seeds)} out={args.out}")


if __name__ == "__main__":
    main()
