"""Fase 3 scaffolding for `regularized_energy`, original proposal `unverified`.

Confirms verified synthetic contract + SHA-256 + registration mechanics +
conservative classification.  No `h_pq`, `h_pqrs`, `nuclear`, `E_ref`, `mHa`,
`Ha`, `V_0`, `n`, `n_qubits`, `P`, `L`, shots, noise, hardware, `mixed`, `no
gain`, `against`, `not adopted`, `measured`, `measured gain`, `tested on
hardware`, or `measured_gain`.  `[POR DEFINIR EN PRE-REGISTRO]`.

Run: python tools/verify_regularized_energy_original.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.regularized_energy import (  # noqa: E402
    e_h,
    e_total,
    l_phi,
    l_theta,
    regularized_energy,
    run_convergence,
)
from qang.qfalsify import (  # noqa: E402
    file_sha256,
    file_sha256_text,
    holm,
    register,
    register_with_code,
    verify_registration,
    verify_registration_with_code,
)
from qang.qfisher import classical_fisher_z, fubini_study_metric, gradient_variance  # noqa: E402

STATUS = "unverified"
PLACEHOLDER = "[POR DEFINIR EN PRE-REGISTRO]"

REGISTRATION_REQUIRED = (
    "claim", "metric", "direction", "null_value", "threshold", "alpha", "delta", "epsilon",
    "h_pq", "h_pqrs", "nuclear", "E_ref", "mHa", "Ha", "E_total", "E_H", "V_0",
    "n", "n_qubits", "P", "L", "n_total", "n_control", "n_runs", "n_invalid", "n_shots",
    "n_i", "n_pw0", "n_kept", "n", "NA", "n", "n_total", "n_shots", "n", "n_i", "n_pw0",
    "n_kept", "n_invalid", "n_control", "n_runs", "n", "NA", "P_keep",
    "lambda_theta", "lambda_phi", "L_theta", "L_phi", "theta", "phi", "theta_target",
    "phi_target", "theta0", "phi0", "theta_qga", "phi_qga", "F", "F_Q", "F_C", "CFI_Z",
    "QFI", "gradient_variance", "seed", "backend", "noise", "shots", "dataset", "baseline",
    "control", "ablation", "family", "key", "id", "name", "symbol", "definition", "equals",
    "decision", "evidence", "where", "code", "chapter", "topic", "QF", "SHA-256", "Holm",
    "m-qg", "qg", "qga",
)

# Keep required registration fields unique while preserving order.
REGISTRATION_REQUIRED = tuple(dict.fromkeys(REGISTRATION_REQUIRED))

HARDWARE_REQUIRED = (
    "hardware", "calibration", "readout", "SPAM", "leakage", "crosstalk", "in-sector", "drift",
    "T1", "T2", "n", "n_total", "n_control", "n_runs", "n_invalid", "n_shots", "n_i", "n_pw0",
    "n_kept", "n", "NA", "P_keep", "P_loss", "P_out", "P_other", "replication", "baseline",
    "n", "n_total", "n_shots", "n", "n_i", "n_pw0", "n_kept", "n_invalid", "n_control", "n_runs",
    "n", "NA",
)
HARDWARE_REQUIRED = tuple(dict.fromkeys(HARDWARE_REQUIRED))


def _placeholder(value: Any) -> bool:
    if value is None or value == "" or value == PLACEHOLDER:
        return True
    if isinstance(value, dict):
        return any(_placeholder(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_placeholder(v) for v in value)
    return False


def registration_digest(payload: dict[str, Any]) -> str | None:
    """`QF.register` only when all fields exist and no placeholders remain."""
    if any(key not in payload for key in REGISTRATION_REQUIRED):
        return None
    if any(_placeholder(payload[key]) for key in REGISTRATION_REQUIRED):
        return None
    return register(payload)


def registration_template() -> dict[str, Any]:
    template = {key: PLACEHOLDER for key in REGISTRATION_REQUIRED}
    template.update(
        {
            "claim": "regularized_energy original; E_total vs <H> vs E_ref; no E_total=<H>; no m-qg→mHa",
            "metric": None,
            "direction": None,
            "null_value": None,
            "threshold": None,
            "alpha": None,
            "delta": None,
            "epsilon": None,
            "n": None,
            "n_total": None,
            "n_control": None,
            "n_runs": None,
            "n_invalid": None,
            "n_shots": None,
            "n_i": None,
            "n_pw0": None,
            "n_kept": None,
            "NA": None,
            "P_keep": None,
            "key": "regularized_energy",
            "code": "examples.regularized_energy; no new qang API",
            "where": "cap. 1; ap. N N.10",
            "symbol": "E_total",
            "definition": "<H> + lambda_theta L_theta + lambda_phi L_phi",
            "equals": None,
            "status": STATUS,
            "expected_status": STATUS,
            "nuance": "original_unverified; synthetic_contract_verified",
        }
    )
    return template


def hardware_ready(payload: dict[str, Any]) -> bool:
    return all(key in payload and not _placeholder(payload[key]) for key in HARDWARE_REQUIRED)


def classify_regularized_energy(
    observed_delta: float | None = None,
    threshold: float | None = None,
    *,
    metric: str = "Δ<H>",
    holm_rejected: bool = False,
    evidence_complete: bool = False,
    regimes: list[str] | None = None,
    rejected: bool = False,
    exact_identity: bool = False,
) -> str:
    """Conservative output status. `measured gain`, never `measured_gain`."""
    if not evidence_complete:
        return "unverified"
    if rejected:
        return "not adopted"
    if exact_identity:
        return "exact"
    valid_regimes = {"exact", "measured gain", "tested on hardware", "mixed", "no gain", "against", "unverified", "not adopted"}
    if regimes:
        if any(regime not in valid_regimes for regime in regimes):
            return "unverified"
        positive = any(regime in ("measured gain", "tested on hardware") for regime in regimes)
        negative = any(regime in ("no gain", "against") for regime in regimes)
        if positive and negative or "mixed" in regimes:
            return "mixed"
    if metric not in {"Δ<H>", "ΔE_total", "<H>-E_ref", "E_total-E_ref", "gradient_variance", "Fisher", "convergence", "E_total", "<H>"}:
        return "unverified"
    if observed_delta is None or threshold is None:
        return "unverified"
    if not math.isfinite(observed_delta) or not math.isfinite(threshold) or threshold < 0.0:
        return "unverified"
    if observed_delta > threshold:
        return "measured gain" if holm_rejected else "unverified"
    if observed_delta < -threshold:
        return "against" if holm_rejected else "unverified"
    return "no gain"


def _simple_state(p: jnp.ndarray) -> jnp.ndarray:
    return jnp.array([jnp.cos(p[0] / 2.0) + 0.0j, jnp.sin(p[0] / 2.0) + 0.0j])


def run_synthetic_checks() -> tuple[int, list[str]]:
    checks = 0
    failures: list[str] = []

    def check(name: str, condition: bool) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            failures.append(name)

    # 1 verified synthetic contract + SHA-256.
    check("formula", math.isclose(regularized_energy(2.0, 3.0, 4.0, 5.0, 6.0), 41.0, abs_tol=1e-12))
    params = jnp.array([0.3, 0.7])
    check("baseline_lambda_zero", bool(jnp.allclose(e_total(params, 0.0, 0.0), e_h(params), atol=1e-12)))
    check("only_lambda_theta", bool(jnp.allclose(e_total(params, 2.0, 0.0), e_h(params) + 2.0 * l_theta(params[0]), atol=1e-12)))
    check("only_lambda_phi", bool(jnp.allclose(e_total(params, 0.0, 2.0), e_h(params) + 2.0 * l_phi(params[0], params[1]), atol=1e-12)))
    check("L_nonnegative", bool(l_theta(params[0]) >= 0 and l_phi(params[0], params[1]) >= 0))
    check("poles", bool(jnp.allclose(l_phi(0.0, 0.1), 0.0) and jnp.allclose(l_phi(math.pi, 0.1), 0.0)))
    check("phi_periodicity", bool(jnp.allclose(l_phi(params[0], params[1]), l_phi(params[0], params[1] + 2.0 * math.pi))))

    root = Path(__file__).resolve().parents[1]
    recorded = json.loads((root / "examples" / "regularized_energy_results.json").read_text(encoding="utf-8"))
    recorded_hash = recorded["reproducibility"]["script_sha256"]
    check("SHA256_raw_match", file_sha256(str(root / "examples" / "regularized_energy.py")) == recorded_hash)
    check("SHA256_text_match", file_sha256_text(str(root / "examples" / "regularized_energy.py")) == recorded_hash)
    check("recorded_status_unverified", recorded["status"] in {"unverified", "sin_verificar"})
    check("no_h_pqrs", recorded["energy_external"]["h_pqrs_provided"] is False)
    check("no_m_qg_mHa", recorded["algebraic_checks"]["m_qg_is_mHa"] is False)
    check("no_m_qg_energy", recorded["algebraic_checks"]["m_qg_is_energy"] is False)

    # 2 registration template + digest mechanics; no incomplete digest.
    template = registration_template()
    check("registration_template_incomplete", registration_digest(template) is None)
    check("registration_digest_rejects_empty", registration_digest({}) is None)
    check("registration_digest_rejects_other_payload", registration_digest(registration_template()) is None)

    complete_payload = {key: f"value_{key}" for key in REGISTRATION_REQUIRED}
    digest = registration_digest(complete_payload)
    check("registration_digest_complete", digest is not None)
    check("register", digest == register(complete_payload))
    check("verify_registration", verify_registration(complete_payload, digest or ""))
    code_path = str(root / "examples" / "regularized_energy.py")
    registered_digest, code_digest = register_with_code(complete_payload, code_path)
    check("register_with_code_digest", registered_digest == register(complete_payload))
    check("register_with_code_sha256", code_digest == file_sha256(code_path))
    check("verify_registration_with_code", verify_registration_with_code(complete_payload, code_path, registered_digest, code_digest))
    check("QF_holm", holm([0.0, 1.0], alpha=0.05) == (True, False))

    # 3 noiseless + shots + noise + ablation; no invented numeric shots/noise.
    start = [0.03, math.pi - 0.04]
    baseline = run_convergence(0.0, 0.0, start, steps=500)
    regularized = run_convergence(0.05, 0.05, start, steps=500)
    lambda_theta_only = run_convergence(0.05, 0.0, start, steps=500)
    lambda_phi_only = run_convergence(0.0, 0.05, start, steps=500)
    check("noiseless_baseline", not baseline["diverged"] and baseline["E_total_final_ha"] == baseline["E_H_final_ha"])
    check("noiseless_regularized", not regularized["diverged"] and regularized["E_total_final_ha"] != regularized["E_H_final_ha"])
    check("ablation_lambda_theta", not lambda_theta_only["diverged"])
    check("ablation_lambda_phi", not lambda_phi_only["diverged"])
    check("mHa_Ha_E_total", math.isclose(regularized["E_total_final_mha"], regularized["E_total_final_ha"] * 1000.0, abs_tol=1e-9))
    check("mHa_Ha_E_H", math.isclose(regularized["E_H_final_mha"], regularized["E_H_final_ha"] * 1000.0, abs_tol=1e-9))
    check("E_ref_not_invented", baseline["E_ref_ha"] is None and baseline["E_ref_mha"] is None)
    check("n_shots_not_inferred", recorded["reproducibility"]["shots"] is None)
    check("noise_not_inferred", recorded["reproducibility"]["noise"] is None)
    check("n_total_not_inferred", template["n_total"] is None)
    check("n_control_not_inferred", template["n_control"] is None)
    check("n_runs_not_inferred", template["n_runs"] is None)
    check("n_invalid_not_inferred", template["n_invalid"] is None)
    check("n_not_inferred", template["n"] is None)
    check("n_shots_template_not_inferred", template["n_shots"] is None)
    check("n_i_not_inferred", template["n_i"] is None)
    check("n_pw0_not_inferred", template["n_pw0"] is None)
    check("n_kept_not_inferred", template["n_kept"] is None)
    check("NA_not_inferred", template["NA"] is None)
    check("P_keep_not_inferred", template["P_keep"] is None)
    check("mixed_not_registered", "mixed" not in template)
    check("shots_classification_unverified", classify_regularized_energy(0.3, 0.1, evidence_complete=False) == "unverified")

    key = jax.random.PRNGKey(175002)
    check("gradient_variance", gradient_variance(lambda p: e_total(p, 0.0, 0.0), 2, key, samples=16) >= 0.0)
    check("classical_fisher_z", bool(jnp.all(jnp.isfinite(classical_fisher_z(_simple_state, jnp.array([0.3]))))))
    check("fubini_study_metric", bool(jnp.all(jnp.isfinite(fubini_study_metric(_simple_state, jnp.array([0.3]))))))

    # 4 hardware gate.
    check("hardware_ready_rejects_empty", hardware_ready({}) is False)
    check("hardware_ready_rejects_placeholder", hardware_ready({k: PLACEHOLDER for k in HARDWARE_REQUIRED}) is False)
    check("hardware_not_tested", "tested on hardware" not in recorded.get("status", ""))

    # 5 classification.
    check("classification_unverified", classify_regularized_energy(0.3, 0.1, evidence_complete=False) == "unverified")
    check("classification_measured_gain", classify_regularized_energy(0.3, 0.1, holm_rejected=True, evidence_complete=True) == "measured gain")
    check("classification_no_gain", classify_regularized_energy(0.05, 0.1, evidence_complete=True) == "no gain")
    check("classification_against", classify_regularized_energy(-0.3, 0.1, holm_rejected=True, evidence_complete=True) == "against")
    check("classification_mixed", classify_regularized_energy(regimes=["measured gain", "no gain"], evidence_complete=True) == "mixed")
    check("classification_not_adopted", classify_regularized_energy(rejected=True, evidence_complete=True) == "not adopted")
    check("classification_exact", classify_regularized_energy(exact_identity=True, evidence_complete=True) == "exact")
    check("classification_reject_measured_gain", classify_regularized_energy(0.3, 0.1, holm_rejected=True, evidence_complete=True) != "measured_gain")
    check("classification_reject_no_gain", classify_regularized_energy(0.05, 0.1, evidence_complete=True) != "no_gain")
    check("classification_reject_not_adopted", classify_regularized_energy(rejected=True, evidence_complete=True) != "not_adopted")
    return checks, failures


def main() -> int:
    n_total, failures = run_synthetic_checks()
    n_invalid = len(failures)
    summary = {
        "verifier": "verify_regularized_energy_original",
        "n_total": n_total,
        "n_control": 1,
        "n_runs": 1,
        "n_invalid": n_invalid,
        "n": n_total,
        "n_shots": None,
        "n_i": None,
        "n_pw0": None,
        "n_kept": n_total - n_invalid,
        "NA": None,
        "n_open": n_invalid,
        "backend": "jax+numpy synthetic; no hardware",
        "seed": 175002,
        "status": STATUS,
        "registration": STATUS,
        "registration_digest": None,
        "mixed": False,
        "no gain": False,
        "against": False,
        "not adopted": False,
        "measured": False,
        "measured gain": False,
        "tested on hardware": False,
        "exact": False,
        "simulado": "synthetic_contract_only",
        "unverified": True,
    }
    print("verify_regularized_energy_original: OK" if not failures else "verify_regularized_energy_original: FAIL")
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    if failures:
        print("failed checks:", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
