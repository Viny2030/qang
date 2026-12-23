"""tools/verify_domain_slam.py - Cierre de la hipotesis pre-registrada `quantum_slam`.

No existe API de SLAM en qang (`domain_api=false`): la hipotesis declara la
asociacion de datos como busqueda en un sector de peso (`book/es/qjax43.qmd:190`,
`apendice_h.qmd:143`). Este script contrasta `sin qang` (linea base clasica sin
estructura) vs. `con qang` (primitivas reales `qang.qrobot` y `qang.qstring`)
sobre un juguete sintetico declarado, seed=175005.

Clasificacion: `modelado teorico exploratorio / unverified` para SLAM; `exact`
solo para identidades algebraicas de las primitivas. Sin SLAM real, sensores,
dataset ni hardware; cero `measured_gain`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang import qrobot, qstring  # noqa: E402
from qang.integrations import jax as qj  # noqa: E402

SEED = 175005
N_QUBITS = 8
MARKED = (1, 2, 3, 4)


def _stats(values):
    a = np.asarray(values, dtype=float)
    return float(np.mean(a)), float(np.std(a)), float(np.var(a))


def verify() -> dict:
    rng = np.random.default_rng(SEED)

    # (a) Inventario: sin API de SLAM en qang.
    slam_modules = [p.stem for p in (ROOT / "qang").glob("*.py") if "slam" in p.stem.lower()]
    assert not slam_modules, f"modulos slam inesperados: {slam_modules}"

    # (b) Juguete de asociacion como busqueda: sin qang vs. con qang.
    N = 2 ** N_QUBITS
    ratios, sin_q, con_q, k_opts = [], [], [], []
    search_gap = 0.0
    for m in MARKED:
        sin_c = qrobot.classical_expected_queries(N, m)
        k = qrobot.grover_optimal_iterations(N, m)
        theta0 = math.asin(math.sqrt(m / N))
        con_sin = math.sin((2 * k + 1) * theta0) ** 2
        con_c = qrobot.grover_success(N, m, k)
        ratio = qrobot.grover_query_ratio(N, m)
        search_gap = max(search_gap, abs(con_sin - con_c),
                         abs(ratio - sin_c / (k + 1)),
                         abs(qrobot.grover_break_even_overhead(N, m) - ratio))
        ratios.append(ratio)
        sin_q.append(sin_c)
        con_q.append(k + 1)
        k_opts.append(k)

    # (c) Sector de peso nivelado: identidades y ceguera exacta.
    distinct = qstring.distinct_partitions(N_QUBITS)
    sector_gap = max(
        abs(qstring.level_sector_size(level, N_QUBITS) - distinct[level])
        for level in range(N_QUBITS + 1)
    )
    p = rng.random(2 ** 4)
    p /= p.sum()
    W = qstring.level_vector(4)
    mu = float(np.sum(p * W))
    var_sin = float(np.sum(p * W * W) - mu * mu)
    var_gap = abs(qstring.level_variance(p, 4) - var_sin)
    blindness = qstring.level_vs_weight_blindness(4)
    level_pres = blindness["level_preserving"]
    weight_pres = blindness["weight_preserving"]
    blindness_ok = (level_pres[0] == level_pres[1] and level_pres[2] != level_pres[3]
                    and weight_pres[2] == weight_pres[3] and weight_pres[0] != weight_pres[1])

    bits = np.array([[(idx >> (3 - j)) & 1 for j in range(4)] for idx in range(16)], dtype=float)
    mask = bits.sum(axis=1) == 2
    filt_sin = 1.0 - 2.0 * (p * mask) @ bits / (p @ mask)
    filt_con, _ = qj.filtered_qg_z(p, 4, 2)
    filter_gap = float(np.max(np.abs(filt_sin - np.asarray(filt_con))))

    total_gap = max(search_gap, sector_gap, var_gap, filter_gap, 0.0 if blindness_ok else 1.0)
    return {
        "slam_api": slam_modules, "n_candidates": N,
        "search_gap": search_gap, "sector_gap": sector_gap,
        "var_gap": var_gap, "filter_gap": filter_gap, "blindness_ok": blindness_ok,
        "blindness": blindness,
        "ratios": (ratios, sin_q, con_q, k_opts),
        "ratio_stats": _stats(ratios),
        "total_gap": total_gap,
    }


def main() -> None:
    r = verify()
    ratios, sin_q, con_q, k_opts = r["ratios"]
    rm, rs, rv = r["ratio_stats"]
    print(f"backend=python-numpy seed={SEED} status=exploratory_unverified (sin qang vs con qang sobre juguete)")
    print(f"total_max_gap={r['total_gap']:.3e} slam_api=false sin_slam_real sin_dataset sin_hardware sin_measured_gain")
    print("busqueda: " + "; ".join(
        f"M={m}:k*={k},clasico={s:.3f},cuantico={q},cociente={rat:.3f}"
        for m, k, s, q, rat in zip(MARKED, k_opts, sin_q, con_q, ratios)
    ))
    print(
        "sector_peso: "
        f"sector_gap={r['sector_gap']:.3e} var_gap={r['var_gap']:.3e} "
        f"filter_gap={r['filter_gap']:.3e} ceguera_exacta={r['blindness_ok']} "
        f"ratio(media={rm:.6f},desvio={rs:.6f},varianza={rv:.6e})"
    )
    print("limite: hipotesis pre-registrada; identidades sobre primitivas, no ventaja en SLAM real")
    assert r["total_gap"] < 1e-12, "las primitivas no coinciden con las formulas declaradas"
    print("verify_domain_slam: OK (exact toy identities; SLAM unverified; no measured gain)")


if __name__ == "__main__":
    main()
