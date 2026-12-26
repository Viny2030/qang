from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_aer")

from qang.qcompile import CompileCandidate, NoiseParams, compare_without_vs_with_qang
from qang.qshots import aer_z_memory, apply_readout_confusion, qg_z_from_bits

THETA_QGA = 80.0
E01 = 0.06
E10 = 0.02
SEED = 177701


def _corrected_qg_z(bits: np.ndarray, e01: float = E01, e10: float = E10) -> float:
    k = 1.0 - e01 - e10
    raw = qg_z_from_bits(bits)
    return float(np.clip((raw - (e10 - e01)) / k, -1.0, 1.0))


def _score(bits: np.ndarray, corrected: bool, readout_seed: int) -> float:
    obs = apply_readout_confusion(bits, e01=E01, e10=E10, seed=readout_seed)
    return _corrected_qg_z(obs) if corrected else qg_z_from_bits(obs)


def _bootstrap(bits: np.ndarray, corrected: bool, seed: int, n_boot: int = 40) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(bits)
    out = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(bits, size=n, replace=True)
        out[i] = _score(sample, corrected, readout_seed=int(rng.integers(0, 2**31 - 1)))
    return out


def test_cap77_corrected_readout_reduces_bias_and_mse():
    ideal = float(np.cos(2 * np.pi * THETA_QGA / 1000.0))
    rows = []
    for n in (256, 4096):
        bits = aer_z_memory(THETA_QGA, shots=n, seed=SEED + n)
        raw = _bootstrap(bits, corrected=False, seed=SEED + 10 + n)
        corr = _bootstrap(bits, corrected=True, seed=SEED + 20 + n)
        rows.append(
            {
                "n": n,
                "raw_bias": abs(float(raw.mean()) - ideal),
                "corr_bias": abs(float(corr.mean()) - ideal),
                "raw_mse": float(np.mean((raw - ideal) ** 2)),
                "corr_mse": float(np.mean((corr - ideal) ** 2)),
            }
        )

    first, last = rows
    assert first["corr_bias"] < first["raw_bias"]
    assert last["corr_bias"] < last["raw_bias"]
    assert last["corr_mse"] < last["raw_mse"]
    assert last["corr_bias"] < 0.03
    assert last["raw_bias"] > 0.05
    # corrected MSE should improve with more shots (bias already removed).
    assert last["corr_mse"] < first["corr_mse"]


def test_cap77_qcompile_selects_noise_aware_candidate():
    ideal = float(np.cos(2 * np.pi * THETA_QGA / 1000.0))
    report = compare_without_vs_with_qang(
        [
            CompileCandidate(
                name="fast_bad_t1",
                qg_z_ideal=ideal,
                duration_s=1e-6,
                noise=NoiseParams(t1_s=5e-6, tphi_s=10e-6, e01=0.01, e10=0.01),
            ),
            CompileCandidate(
                name="slow_good_t1",
                qg_z_ideal=ideal,
                duration_s=2e-6,
                noise=NoiseParams(t1_s=5e-3, tphi_s=10e-3, e01=0.01, e10=0.01),
            ),
        ]
    )
    by_name = {r["name"]: r for r in report}
    selected_without = next(r["name"] for r in report if r["selected_without_qang"])
    selected_with = next(r["name"] for r in report if r["selected_with_qang"])

    assert selected_without == "fast_bad_t1"
    assert selected_with == "slow_good_t1"
    assert by_name["fast_bad_t1"]["cost_total"] / by_name["slow_good_t1"]["cost_total"] > 100.0
