"""P1 sweep (simulado): repetidor/swapping con depolarización CPTP declarada.

Modelo (declared): canal depolarizante de 2 qubits por segmento sobre |Phi+><Phi+|:
  rho_p = (1-p) |Phi+><Phi+| + p * I/4.
Swap ideal (B y C en Bell basis, proyectivo). Estado resultante en A,D:
  rho_AD = (1-p)^2 |Phi+><Phi+| + (1-(1-p)^2) * I/4.
Métricas exactas del modelo: fidelidad, qg_ZZ. Además MC por seeds (muestreo
de ramas de mezcla) para reportar media/desvío/varianza (NA si n<2).
No memoria cuántica, no hardware, no measured gain.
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

from qang.qinternet import bell_pair, entanglement_swapping, qg_zz_correlator, swapped_bell_fidelity


def _stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    mean = float(arr.mean()) if n else None
    if n < 2:
        return {"n": n, "media": mean, "desvio": None, "varianza": None}
    var = float(arr.var(ddof=1))
    return {"n": n, "media": mean, "desvio": float(math.sqrt(var)), "varianza": var}


def _bell_basis() -> list[np.ndarray]:
    s2 = math.sqrt(2)
    return [
        np.array([1, 0, 0, 1], dtype=complex) / s2,   # |Phi+>
        np.array([1, 0, 0, -1], dtype=complex) / s2,  # |Phi->
        np.array([0, 1, 1, 0], dtype=complex) / s2,   # |Psi+>
        np.array([0, 1, -1, 0], dtype=complex) / s2,  # |Psi->
    ]


def _sample_depolarized_bell(rng: np.random.Generator, p: float, basis: list[np.ndarray]) -> np.ndarray:
    """Muestra una rama del canal depolarizante 2q: |Phi+> con prob (1-p), sino Bell uniforme."""
    if rng.random() >= p:
        return basis[0]
    return basis[int(rng.integers(0, 4))]


def run(*, seeds: list[int], p_noise_list: list[float], mc_per_seed: int = 256) -> dict:
    basis = _bell_basis()
    rows = []
    for p_noise in p_noise_list:
        # Exacto (modelo CPTP declarado): rho_AD = (1-p)^2 Phi+ + (1-(1-p)^2) I/4
        f_exact = (1.0 - p_noise) ** 2 + (1.0 - (1.0 - p_noise) ** 2) / 4.0
        zz_exact = (1.0 - p_noise) ** 2  # <ZZ>_Phi+=1, otros Bell dan +1,-1,-1; mezcla uniforme da 0
        fidelities = []
        zz = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            f_acc = []
            z_acc = []
            for _ in range(mc_per_seed):
                a = _sample_depolarized_bell(rng, p_noise, basis)
                b = _sample_depolarized_bell(rng, p_noise, basis)
                swapped = entanglement_swapping(a, b)
                f_acc.append(float(swapped_bell_fidelity(swapped)))
                z_acc.append(float(qg_zz_correlator(swapped)))
            fidelities.append(float(np.mean(f_acc)))
            zz.append(float(np.mean(z_acc)))
        rows.append(
            {
                "p_depolarizante_por_segmento": p_noise,
                "fidelidad_exacta_modelo": f_exact,
                "qg_ZZ_exacta_modelo": zz_exact,
                "fidelidad_swap_mc": _stats(fidelities),
                "qg_ZZ_swap_mc": _stats(zz),
                "mc_per_seed": mc_per_seed,
            }
        )
    return {
        "experimento": "p1_repeater_swap_noise_sweep",
        "estado": "simulado",
        "backend": "numpy-rng+exact-swap (modelo CPTP depolarizante 2q declarado)",
        "baseline": "Bell ideal |Phi+> (p=0) vs swap con canal depolarizante por segmento",
        "modelo_ruido": "rho_p=(1-p)|Phi+><Phi+|+p*I/4 por segmento; swap ideal; resultado analítico rho_AD=(1-p)^2|Phi+><Phi+|+(1-(1-p)^2)I/4",
        "seeds": seeds,
        "n_runs": len(seeds),
        "nota": "Simulado. No memoria cuántica/hardware. m-qg no aplica (correlador adimensional qg_ZZ).",
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--mc-per-seed", type=int, default=256)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/results/p1_repeater_swap_noise_sweep.json"))
    args = ap.parse_args()
    seeds = list(range(args.seeds if not args.smoke else 2))
    p_noise_list = [0.0, 0.05, 0.1, 0.2] if not args.smoke else [0.0, 0.1]
    mc = 64 if args.smoke else args.mc_per_seed
    res = run(seeds=seeds, p_noise_list=p_noise_list, mc_per_seed=mc)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in res["rows"]:
        f = row["fidelidad_swap_mc"]
        z = row["qg_ZZ_swap_mc"]
        print(
            f"p={row['p_depolarizante_por_segmento']} fid_exact={row['fidelidad_exacta_modelo']:.6g} "
            f"fid_mc_media={f['media']:.6g} fid_mc_var={f['varianza']} "
            f"qgZZ_exact={row['qg_ZZ_exacta_modelo']:.6g} qgZZ_mc_media={z['media']:.6g} n={f['n']}"
        )
    print(f"estado={res['estado']} backend={res['backend']} seeds={len(seeds)} out={args.out}")


if __name__ == "__main__":
    main()
