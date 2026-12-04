from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qfalsify import canonical, decide, register
from qang.qshots import aer_z_memory, apply_readout_confusion, qg_z_from_bits

THETA_QGA = 80.0
E01 = 0.06
E10 = 0.02
SHOTS = 4096
ALPHA = 0.05
DELTA_QG = 0.05
SEED = 177801


def _check(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def corrected_qg_z(bits: np.ndarray, e01: float, e10: float) -> float:
    k = 1.0 - e01 - e10
    raw = qg_z_from_bits(bits)
    return float(np.clip((raw - (e10 - e01)) / k, -1.0, 1.0))


def build_payload() -> dict:
    return {
        "cap": 78,
        "id": "qang-cap78-iqm-garnet-readout-hook-v1",
        "qang_version_target": "0.23.0",
        "backend": {
            "name": "iqm-garnet",
            "mode": "fake",
            "url": "[PARÁMETRO A VERIFICAR EN BACKEND]",
            "calibration_set_id": "[PARÁMETRO A VERIFICAR EN BACKEND]",
        },
        "hypothesis": "Affine readout correction reduces |bias_qg_z| by >= 0.05 on the 80 qga calibration circuit.",
        "theta_qga": THETA_QGA,
        "shots_per_circuit": SHOTS,
        "alpha": ALPHA,
        "delta_qg": DELTA_QG,
        "e01": E01,
        "e10": E10,
        "baselines": ["raw_counts", "readout_corrected", "ideal_sim"],
        "exclusions": ["job_failed", "incomplete_counts", "e01+e10>=1", "calibration_missing", "layout_mismatch"],
        "decision_rule": "confirmada if corrected |bias| <= raw |bias| - delta and inversion is valid; no concluyente otherwise",
    }


def run_fake(payload: dict) -> dict:
    e01 = float(payload["e01"])
    e10 = float(payload["e10"])
    shots = int(payload["shots_per_circuit"])
    theta = float(payload["theta_qga"])
    digest = register(payload)
    ideal = float(np.cos(2 * np.pi * theta / 1000.0))

    # Fake backend path: Aer memory acts as local device stand-in; no IQM credits/hardware.
    bits = aer_z_memory(theta, shots=shots, seed=SEED)
    obs = apply_readout_confusion(bits, e01=e01, e10=e10, seed=SEED + 1)
    raw = qg_z_from_bits(obs)
    corr = corrected_qg_z(obs, e01, e10)
    raw_bias = abs(raw - ideal)
    corr_bias = abs(corr - ideal)

    # Preregistered threshold decision (deterministic given fixed seed/data).
    passed = corr_bias <= raw_bias - float(payload["delta_qg"])
    verdict = "confirmada" if passed else "no concluyente"
    return {
        "digest": digest,
        "mode": "fake",
        "ideal_qg_z": ideal,
        "raw_qg_z": raw,
        "corrected_qg_z": corr,
        "raw_bias": raw_bias,
        "corrected_bias": corr_bias,
        "delta_observed": raw_bias - corr_bias,
        "decision": verdict,
        "passed": passed,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-payload", action="store_true")
    ap.add_argument("--real", action="store_true")
    args = ap.parse_args()

    payload = build_payload()
    if args.emit_payload:
        print(canonical(payload))
        return 0
    if args.real:
        print("Real IQM execution is disabled in this verifier. Provide IQM_URL/IQM_TOKEN and a verified backend adapter, then run the preregistered hook.")
        print("Required backend params: URL, calibration_set_id, physical_qubits/layout, queue/availability [PARÁMETRO A VERIFICAR EN BACKEND].")
        return 2

    out = run_fake(payload)
    errors: list[str] = []
    _check(len(out["digest"]) == 64, "digest must be sha256 hex", errors)
    _check(out["raw_bias"] > out["corrected_bias"], "corrected bias should be lower than raw bias", errors)
    _check(out["delta_observed"] >= float(payload["delta_qg"]), "observed delta should meet prereg threshold", errors)
    _check(out["corrected_bias"] < 0.02, f"corrected bias too large: {out['corrected_bias']}", errors)
    _check(out["decision"] in {"confirmada", "refutada", "no concluyente"}, "invalid decision label", errors)

    print("cap78 preregistration/IQM hook audit (fake):")
    print("digest =", out["digest"])
    print("ideal_qg_z =", round(out["ideal_qg_z"], 6))
    print("raw_qg_z =", round(out["raw_qg_z"], 6))
    print("corrected_qg_z =", round(out["corrected_qg_z"], 6))
    print("raw_bias =", round(out["raw_bias"], 6))
    print("corrected_bias =", round(out["corrected_bias"], 6))
    print("delta_observed =", round(out["delta_observed"], 6))
    print("decision =", out["decision"])
    print("backend mode = fake (IQM real requires [PARÁMETRO A VERIFICAR EN BACKEND])")
    print(f"{'PASS' if not errors else 'FAIL'}  ({len(errors)} errors)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
