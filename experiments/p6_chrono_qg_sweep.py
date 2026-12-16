"""P6 Tiempo (simulado): barrido con ruido de disparo sobre `qang.qchronos`.

Reloj Ramsey del cap. 101 con sesgo declarado del +2 % en omega y lectura
binomial de N disparos (semillas fijas). Métricas resumen: media, desvío y
varianza en unidades físicas (sin qang) y en m-qg / qga (con qang).

SIMULACIÓN FÍSICA ESTÁNDAR. No relojes reales, no datos atómicos, no hardware.
`m-qg` no es segundo ni metro; `qga` no es probabilidad. Backend: NumPy exacto.
La sección exploratoria `qang.qtimeloop` no interviene aquí.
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

from qang import qchronos as Q  # noqa: E402

OMEGA, T, T2, TAU = 1.0, math.pi / 2.0, 10.0, 1.0
BIAS = 0.02
N_SHOTS = 10000
CONTRAST = Q.contrast_ramsey(T, T2)


def _stats(values):
    arr = np.asarray(values, float)
    n = int(arr.size)
    mean = float(arr.mean()) if n else None
    if n < 2:
        return {"n": n, "media": mean, "desvio": None, "varianza": None}
    var = float(arr.var(ddof=1))
    return {"n": n, "media": mean, "desvio": float(math.sqrt(var)), "varianza": var}


def truth_obs() -> dict:
    phi = OMEGA * T
    return {
        "phase_rad": phi,
        "qg_z": CONTRAST * math.cos(phi),
        "imag_time_qz": Q.imaginary_time_qz(OMEGA, TAU),
    }


def measured_obs(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    omega = OMEGA * (1.0 + BIAS)
    phi = omega * T
    q_true = CONTRAST * math.cos(phi)
    k = int(rng.binomial(N_SHOTS, (1.0 + q_true) / 2.0))
    q_hat = 2.0 * k / N_SHOTS - 1.0
    phi_hat = Q.phase_from_qg_z(q_hat, CONTRAST) * (2.0 * math.pi / Q.QGA_PER_TURN)
    return {
        "phase_rad": phi_hat,
        "qg_z": q_hat,
        "imag_time_qz": Q.imaginary_time_qz(omega, TAU),
    }


def run(*, seeds):
    truth = truth_obs()
    rows = []
    for seed in seeds:
        meas = measured_obs(int(seed))
        base = Q.compare_without_qang(truth, meas)
        q = Q.compare_with_qang(truth, meas, CONTRAST, N_SHOTS)
        rows.append({"seed": int(seed), "sin_qang": base, "con_qang": q})

    def col(section, key):
        return [r[section][key] for r in rows if key in r[section]]

    metrics = {}
    for key in ("abs_err_phase_rad", "abs_err_imag_time_qz"):
        metrics[key] = _stats(col("sin_qang", key))
    for key in (
        "phase_error_qga",
        "qg_z_error_mqg",
        "imag_time_error_mqg",
        "shot_sigma_qga",
        "max_abs_error_mqg",
    ):
        metrics[key] = _stats(col("con_qang", key))

    return {
        "experimento": "p6_chrono_qg_sweep",
        "estado": "simulado",
        "clasificacion": "simulacion fisica estandar",
        "backend": "numpy/exacto",
        "seeds": list(seeds),
        "n_runs": len(seeds),
        "escenario": {
            "omega_rad_s": OMEGA, "T_s": T, "T2_s": T2, "tau": TAU,
            "bias_omega": BIAS, "contrast": CONTRAST, "n_shots": N_SHOTS,
        },
        "ruido_declarado": "binomial(N=10000) sobre la lectura Ramsey qg_Z",
        "metricas": metrics,
        "por_semilla": rows,
        "nota": (
            "Ruido de disparo binomial sobre el cap. 101; sin relojes reales, "
            "datos atómicos ni hardware. m-qg no es segundo; qga no es rad leido. "
            "qang.qtimeloop queda como modelado teorico exploratorio / unverified."
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/results/p6_chrono_qg_sweep.json"))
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
