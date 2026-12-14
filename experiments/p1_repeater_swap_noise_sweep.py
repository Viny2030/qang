"""P1 sweep (simulado): repetidor/swapping con depolarización declarada.

Compara correlador qg_ZZ de Bell ideal vs par swapado ruidoso (modelo simple:
mezcla depolarizante por segmento). Reporta media/desvío/varianza por seeds.
"""
from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
import math
from pathlib import Path

import numpy as np

from qang.qinternet import bell_pair, entanglement_swapping, qg_zz_correlator, swapped_bell_fidelity


def _stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    mean = float(arr.mean()) if n else None
    if n < 2:
        return {"n": n, "media": mean, "desvio": None, "varianza": None}
    var = float(arr.var(ddof=1))
    return {"n": n, "media": mean, "desvio": float(math.sqrt(var)), "varianza": var}


def run(*, seeds: list[int], p_noise_list: list[float], mc_per_seed: int = 256) -> dict:
    """Modelo toy declarado (simulado): por segmento, con prob p se reemplaza
    |Phi+> por un estado Bell aleatorio (muestra uniforme de 4 Bell). Swap ideal.
    No es canal físico completo; no hay memoria/hardware. Reporta MC por seed."""
    bell_basis = [
        np.array([1, 0, 0, 1], dtype=complex) / math.sqrt(2),
        np.array([1, 0, 0, -1], dtype=complex) / math.sqrt(2),
        np.array([0, 1, 1, 0], dtype=complex) / math.sqrt(2),
        np.array([0, 1, -1, 0], dtype=complex) / math.sqrt(2),
    ]
    rows = []
    for p_noise in p_noise_list:
        fidelities = []
        zz = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            f_acc = []
            z_acc = []
            for _ in range(mc_per_seed):
                a = bell_basis[int(rng.integers(0, 4))] if rng.random() < p_noise else bell_basis[0]
                b = bell_basis[int(rng.integers(0, 4))] if rng.random() < p_noise else bell_basis[0]
                swapped = entanglement_swapping(a, b)
                f_acc.append(float(swapped_bell_fidelity(swapped)))
                z_acc.append(float(qg_zz_correlator(swapped)))
            fidelities.append(float(np.mean(f_acc)))
            zz.append(float(np.mean(z_acc)))
        rows.append(
            {
                "p_depolarizante_por_segmento": p_noise,
                "fidelidad_swap_mc": _stats(fidelities),
                "qg_ZZ_swap_mc": _stats(zz),
            }
        )
    return {
        "experimento": "p1_repeater_swap_noise_sweep",
        "estado": "simulado",
        "backend": "numpy-rng+exact-swap",
        "baseline": "Bell ideal |Phi+> (p=0) vs swap con mezcla depolarizante toy por segmento",
        "seeds": seeds,
        "n_runs": len(seeds),
        "nota": "Modelo toy de ruido (no canal físico completo). Sin memoria cuántica/hardware.",
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/results/p1_repeater_swap_noise_sweep.json"))
    args = ap.parse_args()
    seeds = list(range(args.seeds if not args.smoke else 2))
    p_noise_list = [0.0, 0.05, 0.1, 0.2] if not args.smoke else [0.0, 0.1]
    res = run(seeds=seeds, p_noise_list=p_noise_list)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in res["rows"]:
        f = row["fidelidad_swap_mc"]
        z = row["qg_ZZ_swap_mc"]
        print(
            f"p={row['p_depolarizante_por_segmento']} fid_mc_media={f['media']:.4f} fid_mc_var={f['varianza']} "
            f"qgZZ_mc_media={z['media']:.4f} qgZZ_mc_var={z['varianza']} n={f['n']}"
        )
    print(f"estado={res['estado']} backend={res['backend']} seeds={len(seeds)} out={args.out}")


if __name__ == "__main__":
    main()
