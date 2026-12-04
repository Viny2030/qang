from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qcompile import CompileCandidate, NoiseParams, compare_without_vs_with_qang
from qang.qshots import aer_z_memory, apply_readout_confusion, qg_z_from_bits

THETA_QGA = 80.0
E01 = 0.06
E10 = 0.02
SHOTS_GRID = (256, 1024, 4096, 8192)
N_BOOT = 200
SEED = 177701


def _check(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def corrected_qg_z(bits: np.ndarray, e01: float, e10: float) -> float:
    k = 1.0 - e01 - e10
    raw = qg_z_from_bits(bits)
    return float(np.clip((raw - (e10 - e01)) / k, -1.0, 1.0))


def score(bits: np.ndarray, e01: float, e10: float, corrected: bool, readout_seed: int) -> float:
    obs = apply_readout_confusion(bits, e01=e01, e10=e10, seed=readout_seed)
    return corrected_qg_z(obs, e01, e10) if corrected else qg_z_from_bits(obs)


def bootstrap_scores(bits, e01, e10, corrected, rng, n_boot=N_BOOT):
    n = len(bits)
    out = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(bits, size=n, replace=True)
        out[i] = score(sample, e01, e10, corrected, readout_seed=int(rng.integers(0, 2**31 - 1)))
    return out


def check() -> list[str]:
    errors: list[str] = []
    ideal_qg = float(np.cos(2 * np.pi * THETA_QGA / 1000.0))
    rows = []
    for n in SHOTS_GRID:
        bits = aer_z_memory(THETA_QGA, shots=n, seed=SEED + n)
        raw = bootstrap_scores(bits, E01, E10, False, np.random.default_rng(SEED + 10 + n))
        corr = bootstrap_scores(bits, E01, E10, True, np.random.default_rng(SEED + 20 + n))
        row = {
            "N": n,
            "raw_mean": float(raw.mean()),
            "corr_mean": float(corr.mean()),
            "raw_bias": abs(float(raw.mean()) - ideal_qg),
            "corr_bias": abs(float(corr.mean()) - ideal_qg),
            "raw_std": float(raw.std(ddof=1)),
            "corr_std": float(corr.std(ddof=1)),
            "raw_mse": float(np.mean((raw - ideal_qg) ** 2)),
            "corr_mse": float(np.mean((corr - ideal_qg) ** 2)),
        }
        rows.append(row)

    report = compare_without_vs_with_qang(
        [
            CompileCandidate(
                name="fast_bad_t1",
                qg_z_ideal=ideal_qg,
                duration_s=1e-6,
                noise=NoiseParams(t1_s=5e-6, tphi_s=10e-6, e01=0.01, e10=0.01),
            ),
            CompileCandidate(
                name="slow_good_t1",
                qg_z_ideal=ideal_qg,
                duration_s=2e-6,
                noise=NoiseParams(t1_s=5e-3, tphi_s=10e-3, e01=0.01, e10=0.01),
            ),
        ]
    )

    last = rows[-1]
    _check(last["corr_bias"] < last["raw_bias"], "corrected bias should be smaller than raw bias at largest N", errors)
    _check(last["corr_mse"] < last["raw_mse"], "corrected MSE should be smaller than raw MSE at largest N", errors)
    _check(last["corr_bias"] < 0.02, f"corrected bias too large: {last['corr_bias']}", errors)
    _check(last["raw_bias"] > 0.05, f"raw bias unexpectedly small: {last['raw_bias']}", errors)
    by_name = {r["name"]: r for r in report}
    selected_without = next(r["name"] for r in report if r["selected_without_qang"])
    selected_with = next(r["name"] for r in report if r["selected_with_qang"])
    cost_ratio = by_name["fast_bad_t1"]["cost_total"] / by_name["slow_good_t1"]["cost_total"]
    _check(selected_without == "fast_bad_t1", "naive selection should pick fast_bad_t1", errors)
    _check(selected_with == "slow_good_t1", "qang selection should pick slow_good_t1", errors)
    _check(cost_ratio > 100.0, "qang-aware cost ratio should be large", errors)

    print("cap77 finite-shot QML/encoding audit:")
    print("theta_qga =", THETA_QGA)
    print("ideal_qg_z =", round(ideal_qg, 6))
    print("N | raw_bias | corr_bias | raw_std | corr_std | raw_mse | corr_mse")
    for r in rows:
        print(
            f"{r['N']} | {r['raw_bias']:.6f} | {r['corr_bias']:.6f} | {r['raw_std']:.6f} | "
            f"{r['corr_std']:.6f} | {r['raw_mse']:.6f} | {r['corr_mse']:.6f}"
        )
    print("selection =", selected_without, "->", selected_with)
    print("cost_ratio =", round(cost_ratio, 6))
    print(f"{'PASS' if not errors else 'FAIL'}  ({len(errors)} errors)")
    return errors


if __name__ == "__main__":
    raise SystemExit(1 if check() else 0)
