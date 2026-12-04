from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qcompile import CompileCandidate, NoiseParams, compare_without_vs_with_qang
from qang.qshots import (
    aer_z_memory_thermal,
    apply_readout_confusion,
    bootstrap_theta_qga,
    corrected_qg_z_from_bits,
    corrected_theta_qga_from_bits,
    qg_z_from_bits,
    theta_qga_from_qg_z,
)

IDEAL_QG_Z = -0.7
E01 = 0.01
E10 = 0.01
SHOTS = 40000
N_BOOTSTRAP = 400
SEED = 176601


def _check(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def _candidates() -> list[CompileCandidate]:
    return [
        CompileCandidate(
            "fast_bad_t1",
            qg_z_ideal=IDEAL_QG_Z,
            duration_s=1e-6,
            noise=NoiseParams(t1_s=5e-6, qg_z_ground=1.0, e01=E01, e10=E10),
        ),
        CompileCandidate(
            "slow_good_t1",
            qg_z_ideal=IDEAL_QG_Z,
            duration_s=2e-6,
            noise=NoiseParams(t1_s=5e-3, qg_z_ground=1.0, e01=E01, e10=E10),
        ),
    ]


def _measure(candidate: CompileCandidate, index: int) -> dict[str, float]:
    theta = theta_qga_from_qg_z(IDEAL_QG_Z)
    bits = aer_z_memory_thermal(
        theta,
        shots=SHOTS,
        seed=SEED + index,
        t1_s=float(candidate.noise.t1_s),
        duration_s=candidate.duration_s,
    )
    raw_bits = apply_readout_confusion(bits, E01, E10, seed=SEED + 10 + index)
    boot = bootstrap_theta_qga(
        raw_bits,
        n_bootstrap=N_BOOTSTRAP,
        e01=E01,
        e10=E10,
        seed=SEED + 20 + index,
    )
    return {
        "qg_z_raw": qg_z_from_bits(raw_bits),
        "qg_z_corrected": corrected_qg_z_from_bits(raw_bits, E01, E10),
        "qga_corrected": corrected_theta_qga_from_bits(raw_bits, E01, E10),
        "bootstrap_std_qga": float(np.std(boot, ddof=1)),
    }


def check() -> list[str]:
    errors: list[str] = []
    rows = compare_without_vs_with_qang(_candidates())
    by_name = {row["name"]: row for row in rows}
    naive = next(row for row in rows if row["selected_without_qang"])
    qang = next(row for row in rows if row["selected_with_qang"])
    _check(naive["name"] == "fast_bad_t1", f"naive selection changed: {naive['name']}", errors)
    _check(qang["name"] == "slow_good_t1", f"qang selection changed: {qang['name']}", errors)

    ideal_qga = theta_qga_from_qg_z(IDEAL_QG_Z)
    measured: dict[str, dict[str, float]] = {}
    for index, candidate in enumerate(_candidates()):
        value = _measure(candidate, index)
        measured[candidate.name] = value
        predicted = by_name[candidate.name]
        _check(
            abs(value["qg_z_raw"] - float(predicted["qg_Z_raw"])) < 0.03,
            f"{candidate.name}: raw shot reading misses qcompile prediction",
            errors,
        )
        _check(
            abs(value["qg_z_corrected"] - float(predicted["qg_Z_inv"])) < 0.03,
            f"{candidate.name}: corrected shot reading misses qcompile prediction",
            errors,
        )
        value["bias_qga"] = value["qga_corrected"] - ideal_qga
        value["predicted_qga"] = theta_qga_from_qg_z(float(predicted["qg_Z_inv"]))

    fast = measured["fast_bad_t1"]
    slow = measured["slow_good_t1"]
    _check(abs(fast["bias_qga"]) > 20.0, "fast candidate bias is too small for the test", errors)
    _check(abs(slow["bias_qga"]) < 2.0, "slow candidate bias is too large", errors)
    _check(
        abs(slow["bias_qga"]) < 0.2 * abs(fast["bias_qga"]),
        "qang selection does not cut the angular bias by 5x",
        errors,
    )
    _check(slow["bootstrap_std_qga"] < 3.0, "slow candidate bootstrap std is too large", errors)
    _check(
        float(qang["cost_total"]) < float(naive["cost_total"]),
        "qang cost is not lower than the naive cost",
        errors,
    )

    if not errors:
        print("cap76 shot-based compilation audit:")
        print("candidate | pred_qg_Z | meas_qg_Z_raw | meas_qg_Z_corr | pred_qga | meas_qga | bias_qga | boot_std | sel_without | sel_with")
        for name in ("fast_bad_t1", "slow_good_t1"):
            pred = by_name[name]
            value = measured[name]
            print(
                f"{name} | {float(pred['qg_Z_inv']):+.6f} | {value['qg_z_raw']:+.6f} | "
                f"{value['qg_z_corrected']:+.6f} | {value['predicted_qga']:.3f} | "
                f"{value['qga_corrected']:.3f} | {value['bias_qga']:+.3f} | "
                f"{value['bootstrap_std_qga']:.3f} | "
                f"{'yes' if pred['selected_without_qang'] else 'no'} | "
                f"{'yes' if pred['selected_with_qang'] else 'no'}"
            )
        print(f"ideal_qga = {ideal_qga:.6f}")
        print(f"selection = {naive['name']} -> {qang['name']}")
        print(f"cost_ratio_fast_over_slow = {float(naive['cost_total']) / float(qang['cost_total']):.6f}")
    return errors


def main() -> int:
    errors = check()
    if errors:
        print("cap76: FAIL")
        for error in errors:
            print(" -", error)
        return 1
    print("cap76: OK (qang-aware compilation validated with Aer thermal shots)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
