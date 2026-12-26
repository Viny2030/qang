from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qfalsify import canonical, decide, holm, register, shots_for_power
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
    power_n = shots_for_power(p0=0.5, p1=0.55, alpha=ALPHA, target=0.8, n_max=5000)
    return {
        "cap": 78,
        "id": "qang-cap78-iqm-garnet-readout-hook-v1",
        "version": "2026-12-04",
        "qang_version_target": "0.23.0",
        "backend": {
            "name": "iqm-garnet",
            "mode": "fake",
            "url": "[PARAMETRO A VERIFICAR EN BACKEND]",
            "calibration_set_id": "[PARAMETRO A VERIFICAR EN BACKEND]",
            "physical_qubits": "[PARAMETRO A VERIFICAR EN BACKEND]",
        },
        "hypothesis": "Affine readout correction reduces |bias_qg_z| by >= 0.05 on the 80 qga calibration circuit.",
        "theta_qga": THETA_QGA,
        "shots_per_circuit": SHOTS,
        "alpha": ALPHA,
        "delta_qg": DELTA_QG,
        "e01": E01,
        "e10": E10,
        "power_reference": {
            "test": "binomial_one_sided",
            "p0": 0.5,
            "p1": 0.55,
            "target_power": 0.8,
            "min_shots": power_n,
        },
        "multiple_testing": {
            "rule": "holm",
            "family": ["readout_bias_reduction"],
            "alpha_family": ALPHA,
            "applied": False,
            "note": "single hypothesis; Holm applies only when the family grows beyond one.",
        },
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
    family = payload["multiple_testing"]["family"]
    rejected = list(holm([0.0] * len(family), alpha=float(payload["alpha"]))) if len(family) > 1 else None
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
        "holm_applied": len(family) > 1,
        "holm_reject": rejected,
    }


def run_real(payload: dict, *, shots: int | None = None, yes: bool = False) -> dict:
    if not yes:
        raise SystemExit("Real IQM execution spends credits. Re-run with --real --yes-i-accept-qpu-cost.")
    url = os.environ.get("IQM_URL", "https://resonance.iqm.tech/")
    token = os.environ.get("IQM_TOKEN")
    cal = os.environ.get("IQM_CALIBRATION_SET_ID")
    qubit = int(os.environ.get("IQM_QUBIT", "0"))
    if not token:
        raise SystemExit("IQM_TOKEN is not set. Export it in this terminal only; never write it to the repo.")
    try:
        from iqm.qiskit_iqm import IQMProvider
        from qiskit import transpile
        from qang import iqm as iqm_qang
    except Exception as exc:
        raise SystemExit(f"Real IQM path requires qiskit + iqm-client[qiskit]: {exc}") from exc

    provider = IQMProvider(url, quantum_computer=os.environ.get("IQM_QC", "garnet"))
    backend = provider.get_backend()
    nshots = int(shots or payload["shots_per_circuit"])
    theta = float(payload["theta_qga"])
    digest = register(payload)

    pole0, pole1 = iqm_qang.pole_circuits(1)
    pole0 = transpile(pole0, backend, initial_layout=[qubit], optimization_level=0)
    pole1 = transpile(pole1, backend, initial_layout=[qubit], optimization_level=0)
    from qiskit import QuantumCircuit
    from qang.qga import radians_from_qga
    task = QuantumCircuit(1, 1)
    task.ry(radians_from_qga(theta), 0)
    task.measure(0, 0)
    weight = iqm_qang.check_weight(task)
    task_t = transpile(task, backend, initial_layout=[qubit], optimization_level=3, seed_transpiler=137)

    job_p0 = backend.run(pole0, shots=nshots)
    job_p1 = backend.run(pole1, shots=nshots)
    job_t = backend.run(task_t, shots=nshots)
    c0 = job_p0.result().get_counts()
    c1 = job_p1.result().get_counts()
    ct = job_t.result().get_counts()
    errs = iqm_qang.readout_from_poles(c0, c1)
    report = iqm_qang.iqm_qg(ct, task_t, errors=errs)

    ideal = float(np.cos(2 * np.pi * theta / 1000.0))
    raw = float(report["raw"][0][0])
    corr = float(report["readout"][0][0])
    raw_bias = abs(raw - ideal)
    corr_bias = abs(corr - ideal)
    passed = corr_bias <= raw_bias - float(payload["delta_qg"])
    verdict = "confirmada" if passed else "no concluyente"
    return {
        "digest": digest,
        "mode": "real",
        "backend": {"url": url, "qc": os.environ.get("IQM_QC", "garnet"), "calibration_set_id": cal or "[MISSING]", "physical_qubit": qubit},
        "jobs": {"pole0": str(job_p0.job_id()), "pole1": str(job_p1.job_id()), "task": str(job_t.job_id())},
        "ideal_qg_z": ideal,
        "raw_qg_z": raw,
        "corrected_qg_z": corr,
        "raw_bias": raw_bias,
        "corrected_bias": corr_bias,
        "delta_observed": raw_bias - corr_bias,
        "decision": verdict,
        "passed": passed,
        "readout_errors": errs,
        "check_weight": weight,
        "report": report,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-payload", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--yes-i-accept-qpu-cost", action="store_true")
    ap.add_argument("--shots", type=int, default=None)
    args = ap.parse_args()

    payload = build_payload()
    if args.emit_payload:
        print(canonical(payload))
        return 0
    if args.real:
        out = run_real(payload, shots=args.shots, yes=args.yes_i_accept_qpu_cost)
        print(json.dumps(out, indent=2, default=str))
        return 0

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
    print("holm_applied =", out["holm_applied"], "holm_reject =", out["holm_reject"])
    print("power_reference_min_shots =", payload["power_reference"]["min_shots"])
    print("backend mode = fake (real requires IQM_URL/IQM_TOKEN/IQM_QC/IQM_CALIBRATION_SET_ID and --yes-i-accept-qpu-cost)")
    print(f"{'PASS' if not errors else 'FAIL'}  ({len(errors)} errors)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
