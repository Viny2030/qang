from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qang.qcompile import (
    CompileCandidate,
    CrosstalkZZParams,
    NoiseParams,
    RydbergParams,
    TrappedIonParams,
    apply_decay_dephasing,
    compare_without_vs_with_qang,
    crosstalk_zz_penalty,
    format_comparison_table,
    invert_readout_mqg,
    qga_from_qg_z,
    qg_z_to_mqg,
    rank_candidates,
    readout_affine_mqg,
)


def _check(cond: bool, msg: str, errors: list[str]) -> None:
    if not cond:
        errors.append(msg)


def _decay_case():
    # Naive picks shorter duration; qang should prefer longer but much better T1.
    return [
        CompileCandidate(
            "fast_bad_t1",
            qg_z_ideal=1.0,
            duration_s=1e-6,
            noise=NoiseParams(t1_s=5e-6, e01=0.01, e10=0.01),
        ),
        CompileCandidate(
            "slow_good_t1",
            qg_z_ideal=1.0,
            duration_s=2e-6,
            noise=NoiseParams(t1_s=5e-3, e01=0.01, e10=0.01),
        ),
    ]


def _crosstalk_case():
    return [
        CompileCandidate(
            "short_high_zz",
            qg_z_ideal=0.8,
            duration_s=1e-6,
            noise=NoiseParams(e01=0.01, e10=0.01),
            crosstalk=CrosstalkZZParams(nu_hz_matrix=[[0, 5e5], [5e5, 0]], duration_s=1e-6),
        ),
        CompileCandidate(
            "long_low_zz",
            qg_z_ideal=0.8,
            duration_s=2e-6,
            noise=NoiseParams(e01=0.01, e10=0.01),
            crosstalk=CrosstalkZZParams(nu_hz_matrix=[[0, 1e3], [1e3, 0]], duration_s=2e-6),
        ),
    ]


def _rydberg_case():
    return [
        CompileCandidate(
            "blocked_fast",
            qg_z_ideal=1.0,
            duration_s=1e-6,
            noise=NoiseParams(e01=0.005, e10=0.005),
            rydberg=RydbergParams(blockade_radius=6.0, min_pair_distance=5.0, e_gr=0.01, e_rg=0.02, p_loss_per_s=0.1),
        ),
        CompileCandidate(
            "safe_slow",
            qg_z_ideal=1.0,
            duration_s=2e-6,
            noise=NoiseParams(e01=0.005, e10=0.005),
            rydberg=RydbergParams(blockade_radius=6.0, min_pair_distance=8.0, e_gr=0.01, e_rg=0.02, p_loss_per_s=0.1),
        ),
    ]


def _ion_case():
    return [
        CompileCandidate(
            "ion_fast_asym",
            qg_z_ideal=0.7,
            duration_s=1e-6,
            noise=NoiseParams(e01=0.0, e10=0.0),
            ion=TrappedIonParams(e_bright_dark=0.08, e_dark_bright=0.01, crosstalk_matrix=[[0, 0.2], [0.2, 0]], heating_rate=0.0),
        ),
        CompileCandidate(
            "ion_slow_balanced",
            qg_z_ideal=0.7,
            duration_s=2e-6,
            noise=NoiseParams(e01=0.0, e10=0.0),
            ion=TrappedIonParams(e_bright_dark=0.01, e_dark_bright=0.01, crosstalk_matrix=[[0, 0.01], [0.01, 0]], heating_rate=0.0),
        ),
    ]


def check() -> list[str]:
    errors: list[str] = []

    mqg = qg_z_to_mqg(0.5)
    raw = readout_affine_mqg(mqg, 0.1, 0.02)
    inv = invert_readout_mqg(raw, 0.1, 0.02)
    _check(abs(raw - 360.0) < 1e-9, f"affine mismatch: {raw}", errors)
    _check(inv is not None and abs(inv - mqg) < 1e-9, f"inversion mismatch: {inv}", errors)

    dec0 = apply_decay_dephasing(1.0, 0.0, NoiseParams(t1_s=1e-3))
    dec1 = apply_decay_dephasing(1.0, 1.0, NoiseParams(t1_s=1e-3, qg_z_ground=-1.0))
    _check(abs(dec0["qg_z"] - 1.0) < 1e-12, "decay t=0 identity failed", errors)
    _check(dec1["qg_z"] < -0.9, f"decay long t failed: {dec1['qg_z']}", errors)

    zz = crosstalk_zz_penalty(CrosstalkZZParams(nu_hz_matrix=[[0, 2e5], [2e5, 0]], duration_s=1e-6))
    _check(zz > 0.0, "crosstalk ZZ penalty should be > 0", errors)

    decay_rows = compare_without_vs_with_qang(_decay_case())
    cx_rows = compare_without_vs_with_qang(_crosstalk_case())
    ryd_rows = compare_without_vs_with_qang(_rydberg_case())
    ion_rows = compare_without_vs_with_qang(_ion_case())

    for name, rows in [("decay", decay_rows), ("crosstalk", cx_rows), ("rydberg", ryd_rows), ("ion", ion_rows)]:
        _check(any(r["selected_without_qang"] for r in rows), f"{name}: missing naive selection", errors)
        _check(any(r["selected_with_qang"] for r in rows), f"{name}: missing qang selection", errors)
        for key in ["qg_Z_raw", "mqg_raw", "qga_raw", "cost_total"]:
            _check(all(key in r for r in rows), f"{name}: missing {key}", errors)

    _check(any(r["selected_with_qang"] and r["name"] == "slow_good_t1" for r in decay_rows), "decay should prefer slow_good_t1", errors)
    _check(any(r["selected_with_qang"] and r["name"] == "long_low_zz" for r in cx_rows), "crosstalk should prefer long_low_zz", errors)
    blocked = next(r for r in ryd_rows if r["name"] == "blocked_fast")
    _check(blocked["rationale"] == "blocked:Rydberg", f"rydberg blockade rationale wrong: {blocked['rationale']}", errors)
    _check(any(r["selected_with_qang"] and r["name"] == "safe_slow" for r in ryd_rows), "rydberg should prefer safe_slow", errors)
    _check(any(r["selected_with_qang"] and r["name"] == "ion_slow_balanced" for r in ion_rows), "ion should prefer balanced readout", errors)

    # qga sanity
    qga = qga_from_qg_z(1.0)
    _check(abs(qga) < 1e-9, f"qga(qg_Z=1) expected 0, got {qga}", errors)

    table = format_comparison_table(decay_rows)
    _check("qg_Z_raw" in table and "delta_selection" in table, "table missing required columns", errors)

    if not errors:
        print("cap73 table (decay case):")
        print(table)
    return errors


def main() -> int:
    errors = check()
    if errors:
        print("cap73: FAIL")
        for e in errors:
            print(" -", e)
        return 1
    print("cap73: OK (qcompile decay/crosstalk/rydberg/ion, sin qang vs con qang)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
