"""P7 smoke (simulado): dinámica Lindblad de 1 qubit en observables qg.

Casos declarados: amplitude damping, dephasing puro y precesión Z. Sin datos
reales, sin hardware y sin afirmación de ventaja: es simulación física estándar.

    python experiments/p7_lindblad_qg_smoke.py --seeds 0 1 2 --n-shots 10000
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

from qang.qopen import amplitude_damping_jump, dephasing_jump, evolve, hamiltonian_z, qg_readings  # noqa: E402


def _plus() -> np.ndarray:
    ket = np.asarray([1, 1], dtype=complex) / np.sqrt(2)
    return ket.reshape(2, 1) @ ket.reshape(1, 2).conj()


def _excited() -> np.ndarray:
    ket = np.asarray([0, 1], dtype=complex)
    return ket.reshape(2, 1) @ ket.reshape(1, 2).conj()


def _stats(values: list[float]) -> dict[str, float | None]:
    arr = np.asarray(values, dtype=float)
    if arr.size < 2:
        return {"media": float(arr.mean()) if arr.size else None, "desvio": None, "varianza": None}
    var = float(arr.var(ddof=1))
    return {"media": float(arr.mean()), "desvio": math.sqrt(var), "varianza": var}


def run(*, seeds: list[int], n_shots: int) -> dict:
    gamma, t_max, steps = 0.4, 4.0, 400
    decays = evolve(_excited(), np.zeros((2, 2)), amplitude_damping_jump(gamma), t_max, steps)
    final = qg_readings(decays[-1])
    qg_exact = 1.0 - 2.0 * math.exp(-gamma * t_max)

    phi_gamma = 0.7
    dephased = evolve(_plus(), np.zeros((2, 2)), dephasing_jump(phi_gamma), 3.0, 300)
    phi_final = qg_readings(dephased[-1])

    omega, t_prec = 2.1, 0.37
    precessed = evolve(_plus(), hamiltonian_z(omega), [], t_prec, 200)
    phase_final = qg_readings(precessed[-1])

    p0 = (1.0 + qg_exact) / 2.0
    estimates: list[float] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        ones = int(rng.binomial(n_shots, 1.0 - p0))
        estimates.append(1.0 - 2.0 * ones / n_shots)

    return {
        "experimento": "p7_lindblad_qg_smoke",
        "estado": "simulación física estándar",
        "backend": "numpy-rk4 + numpy-rng (binomial shots)",
        "seeds": seeds,
        "n_shots": n_shots,
        "amplitude_damping": {
            "gamma": gamma,
            "t_max": t_max,
            "qg_z": final["qg_z"],
            "qg_z_exacto": qg_exact,
            "error_abs": abs(final["qg_z"] - qg_exact),
            "qg_s": final["qg_s"],
            "pureza": final["purity"],
            "entropia_von_neumann": final["von_neumann_entropy"],
            "estimacion_shots": _stats(estimates),
            "sigma_shots_teorico": math.sqrt((1.0 - qg_exact**2) / n_shots),
        },
        "dephasing": {
            "gamma_phi": phi_gamma,
            "qg_z_inicial": qg_readings(dephased[0])["qg_z"],
            "qg_z_final": phi_final["qg_z"],
            "transversal_exacto": math.exp(-3.0 * phi_gamma),
            "transversal": phi_final["transverse"],
            "qg_s": phi_final["qg_s"],
        },
        "precesion_z": {
            "omega": omega,
            "t_max": t_prec,
            "azimut_qga": phase_final["azimuth_qga"],
            "qga_exacto": 1000.0 * (omega * t_prec) / (2 * math.pi),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-shots", type=int, default=10000)
    args = ap.parse_args()
    out = run(seeds=args.seeds, n_shots=args.n_shots)
    dest = ROOT / "experiments" / "results" / "p7_lindblad_qg_smoke.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    ad, dp, pr = out["amplitude_damping"], out["dephasing"], out["precesion_z"]
    shots = ad["estimacion_shots"]
    print(
        f"backend={out['backend']} seeds={args.seeds} n_shots={args.n_shots} | "
        f"qg_z={ad['qg_z']:.6f} exacto={ad['qg_z_exacto']:.6f} err={ad['error_abs']:.2e} "
        f"media={shots['media']:.6f} desvio={shots['desvio']:.6f} varianza={shots['varianza']:.2e} "
        f"qg_s={ad['qg_s']:.6f}"
    )
    print(
        f"dephasing: transversal={dp['transversal']:.6f} exacto={dp['transversal_exacto']:.6f} "
        f"qg_z={dp['qg_z_final']:.6f} qg_s={dp['qg_s']:.6f} | "
        f"precesion: azimut_qga={pr['azimut_qga']:.3f} exacto={pr['qga_exacto']:.3f}"
    )
    print(f"resultado: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
