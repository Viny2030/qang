"""P1 química (simulado): Hubbard dimer (2 sitios, 4 spin-orbitales, 2e) como control exacto.

Control exacto (no H2 STO-3G): integrales externas no requeridas.
Energía reportada en UNIDADES DE MODELO (t,U) — NO mHa/Ha.
Lectura qg: qg_Z por qubit, testigo de número en m-qg, filtro de sector N=2.
No se convierte m-qg <-> mHa (requiere pendiente local dE/dqg declarada).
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

from qang import qchem


def _stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    mean = float(arr.mean()) if n else None
    if n < 2:
        return {"n": n, "media": mean, "desvio": None, "varianza": None}
    var = float(arr.var(ddof=1))
    return {"n": n, "media": mean, "desvio": float(math.sqrt(var)), "varianza": var}


def _kron(*ops):
    out = np.array([[1.0 + 0j]])
    for o in ops:
        out = np.kron(out, o)
    return out


I2 = np.eye(2)
Z = np.diag([1.0, -1.0])


def z_expectation(psi: np.ndarray, n_qubits: int) -> list[float]:
    vals = []
    for q in range(n_qubits):
        ops = [I2] * n_qubits
        ops[q] = Z
        zq = _kron(*ops)
        vals.append(float(np.real(np.vdot(psi, zq @ psi))))
    return vals


def sample_qz(psi: np.ndarray, n_qubits: int, shots: int, rng: np.random.Generator) -> tuple[list[float], float]:
    probs = np.abs(psi) ** 2
    probs = probs / probs.sum()
    idx = rng.choice(len(probs), size=shots, p=probs)
    # bitstring: q0 is most significant in qchem convention
    counts = np.zeros((n_qubits,), dtype=float)
    kept = 0
    kept_counts = np.zeros((n_qubits,), dtype=float)
    for i in idx:
        bits = [(i >> (n_qubits - 1 - q)) & 1 for q in range(n_qubits)]
        z = [1.0 - 2.0 * b for b in bits]  # |0> -> +1, |1> occupied -> -1
        counts += np.array(z)
        n_e = sum(bits)
        if n_e == 2:
            kept += 1
            kept_counts += np.array(z)
    qz_raw = (counts / shots).tolist()
    qz_filt = (kept_counts / kept).tolist() if kept > 0 else [float("nan")] * n_qubits
    kept_frac = kept / shots
    return qz_raw, qz_filt, kept_frac


def run(*, seeds: list[int], shots: int, t: float = 1.0, U: float = 2.0, leakage_p: float = 0.05) -> dict:
    H, HZ, Hhop, Nop, Sz = qchem.hubbard_dimer(t=t, U=U)
    E0, psi = qchem.ground_state_sector(H, Nop, n_target=2)
    e_hop = float(np.real(np.vdot(psi, Hhop @ psi)))
    e_z = float(np.real(np.vdot(psi, HZ @ psi)))
    qz_exact = z_expectation(psi, 4)
    witness_exact = qchem.witness_mqg(np.array(qz_exact), N=2)
    ne_exact = qchem.electron_count_from_qz(np.array(qz_exact))

    def run_case(state, label, leak):
        raw_witness = []
        filt_witness = []
        kept_fracs = []
        raw_ne = []
        filt_ne = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            # toy leakage: con prob leak, muestra uniforme (rompe sector N)
            probs = np.abs(state) ** 2
            probs = probs / probs.sum()
            idx = rng.choice(len(probs), size=shots, p=probs)
            # inyectar leakage: reemplazar algunos indices por uniforme
            leak_mask = rng.random(shots) < leak
            idx = np.where(leak_mask, rng.integers(0, len(probs), size=shots), idx)
            counts = np.zeros((4,), dtype=float)
            kept = 0
            kept_counts = np.zeros((4,), dtype=float)
            for i in idx:
                bits = [(int(i) >> (3 - q)) & 1 for q in range(4)]
                z = [1.0 - 2.0 * b for b in bits]
                counts += np.array(z)
                if sum(bits) == 2:
                    kept += 1
                    kept_counts += np.array(z)
            qz_raw = (counts / shots).tolist()
            raw_witness.append(qchem.witness_mqg(np.array(qz_raw), N=2))
            raw_ne.append(qchem.electron_count_from_qz(np.array(qz_raw)))
            kept_fracs.append(kept / shots)
            if kept > 0:
                qz_filt = (kept_counts / kept).tolist()
                filt_witness.append(qchem.witness_mqg(np.array(qz_filt), N=2))
                filt_ne.append(qchem.electron_count_from_qz(np.array(qz_filt)))
        return {
            "caso": label,
            "leakage_p_toy": leak,
            "testigo_mqg_crudo": _stats(raw_witness),
            "testigo_mqg_filtrado_sector_N2": _stats(filt_witness),
            "N_electrones_crudo": _stats(raw_ne),
            "N_electrones_filtrado": _stats(filt_ne),
            "kept_fraction_sector_N2": _stats(kept_fracs),
        }

    cases = [
        run_case(psi, "estado_exact_sector_N2", 0.0),
        run_case(psi, "estado_exact_mas_leakage_toy", leakage_p),
    ]

    return {
        "experimento": "p1_chem_hubbard_dimer_qg_smoke",
        "estado": "simulado",
        "backend": "exact-numpy (estado) + numpy-rng (shots/leakage toy)",
        "modelo": "Hubbard dimer 2 sitios / 4 spin-orbitales / 2 electrones (control exacto; NO H2 STO-3G)",
        "parametros": {"t": t, "U": U, "N_electrones": 2, "n_spin_orbitales": 4, "leakage_p_toy": leakage_p},
        "energia_model_units": {"E0": E0, "E_hop": e_hop, "E_interaccion": e_z, "unidad": "modelo (t,U); NO mHa/Ha"},
        "dE_dqg_local": None,
        "nota_dE_dqg": "No declarada. Sin pendiente dE/dqg no se convierte m-qg a mHa; m-qg es lectura angular-probabilistica.",
        "qg_exact": {
            "qg_Z_por_qubit": qz_exact,
            "qg_Z_media": float(np.mean(qz_exact)),
            "media_qg_Z_ideal": float(qchem.mean_qz_ideal(4, 2)),
            "testigo_mqg": witness_exact,
            "N_electrones": ne_exact,
        },
        "shots": shots,
        "seeds": seeds,
        "n_runs": len(seeds),
        "casos": cases,
        "nota": "m-qg=1000*qg_Z (lectura). Energía en unidades de modelo, separada de m-qg. Leakage es toy declarado.",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--leakage-p", type=float, default=0.05)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/results/p1_chem_hubbard_dimer_qg_smoke.json"))
    args = ap.parse_args()
    seeds = list(range(args.seeds if not args.smoke else 3))
    shots = 512 if args.smoke else args.shots
    res = run(seeds=seeds, shots=shots, leakage_p=args.leakage_p)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    q = res["qg_exact"]
    print(f"E0_model={res['energia_model_units']['E0']:.9f} (modelo t,U; no mHa)")
    print(f"qg_Z_media_exact={q['qg_Z_media']:.9f} ideal={q['media_qg_Z_ideal']:.9f} testigo_mqg_exact={q['testigo_mqg']:.9f}")
    for c in res["casos"]:
        tw = c["testigo_mqg_crudo"]
        tf = c["testigo_mqg_filtrado_sector_N2"]
        print(f"caso={c['caso']} leak={c['leakage_p_toy']} testigo_crudo_media={tw['media']} testigo_crudo_var={tw['varianza']} testigo_filt_media={tf['media']} kept_media={c['kept_fraction_sector_N2']['media']} n={tw['n']}")
    print(f"estado={res['estado']} dE_dqg_local={res['dE_dqg_local']} out={args.out}")


if __name__ == "__main__":
    main()
