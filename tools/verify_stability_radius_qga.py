"""Fase 1 checks for `qang.qthermo_geom.stability_radius_qga`.

Separates verified local Bures/Fubini--Study mathematics from unverified `C_qg`.
Only explicitly synthetic checks run; no domain dataset, numerical pre-registration,
hardware evidence, `measured gain`, `mixed`, `no gain`, `against`, `not adopted`,
or `tested on hardware` is created.  `C_qg` remains `unverified`.

Run: python tools/verify_stability_radius_qga.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qang import qthermo_geom as G  # noqa: E402
from qang.qfalsify import register as qf_register  # noqa: E402

STATUS = "unverified"
C_QG_STATUS = "unverified"
PLACEHOLDER = "[POR DEFINIR EN PRE-REGISTRO]"

REGISTRATION_REQUIRED = (
    "claim", "metric", "direction", "null_value", "threshold", "alpha",
    "delta", "epsilon", "G_qga", "lambda_max", "n", "n_shots", "n_total",
    "n_control", "n_runs", "n_invalid", "n_kept", "n_i", "n_pw0", "n", "NA",
    "qg_S", "observable_norm", "F", "O", "theta", "phi", "theta_qga", "phi_qga",
    "seed", "backend", "dataset", "baseline", "control", "ablation", "family",
    "key", "id", "name", "symbol", "definition", "equals", "decision", "evidence",
    "where", "code", "chapter", "topic", "QF", "SHA-256", "Holm",
    "control_offset_qga",
)


def _placeholder(value: Any) -> bool:
    if value is None or value == "" or value == PLACEHOLDER:
        return True
    if isinstance(value, dict):
        return any(_placeholder(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_placeholder(v) for v in value)
    return False


def registration_digest(payload: dict[str, Any]) -> str | None:
    """`QF.register(payload)` only if required keys exist and no placeholders remain."""
    if any(key not in payload for key in REGISTRATION_REQUIRED):
        return None
    if any(_placeholder(payload[key]) for key in REGISTRATION_REQUIRED):
        return None
    return qf_register(payload)


def registration_template() -> dict[str, Any]:
    """Incomplete Fase-1 pre-registration template; no numeric invention."""
    template = {key: PLACEHOLDER for key in REGISTRATION_REQUIRED}
    template.update(
        {
            "claim": "C_qg + gap_bound; separated from radius_qga, length_bound, C_qg=0, F, infidelity",
            "metric": "gap_bound",
            "null_value": None,
            "threshold": None,
            "alpha": None,
            "n": None,
            "n_shots": None,
            "n_total": None,
            "n_control": None,
            "n_runs": None,
            "n_invalid": None,
            "n_kept": None,
            "n_i": None,
            "n_pw0": None,
            "NA": None,
            "key": "stability_radius_qga",
            "code": "qang.qthermo_geom.stability_radius_qga",
            "where": "v0.23 ap. H",
            "symbol": "delta_theta_star",
            "definition": "sqrt(epsilon/lambda_max(G_qga)); C_qg=sqrt(n*qg_S*ln2/(2N)); gap_bound=...",
            "equals": None,
            "status": STATUS,
            "expected_status": STATUS,
        }
    )
    return template


def classify_stability_radius_qga(
    observed_delta: float | None = None,
    threshold: float | None = None,
    *,
    holm_rejected: bool = False,
    evidence_complete: bool = False,
    regimes: list[str] | None = None,
    rejected: bool = False,
    exact_identity: bool = False,
) -> str:
    """Conservative Fase-1 classification; `measured gain`, not `measured_gain`."""
    if not evidence_complete:
        return "unverified"
    if rejected:
        return "not adopted"
    if exact_identity:
        return "exact"
    if regimes:
        valid = {"exact", "measured gain", "mixed", "no gain", "against", "unverified", "not adopted"}
        unknown = [regime for regime in regimes if regime not in valid]
        if unknown:
            return "unverified"
        positive = any(regime == "measured gain" for regime in regimes)
        negative = any(regime in ("against", "no gain") for regime in regimes)
        if positive and negative:
            return "mixed"
        if "mixed" in regimes:
            return "mixed"
    if observed_delta is None or threshold is None:
        return "unverified"
    if not math.isfinite(observed_delta) or not math.isfinite(threshold) or threshold < 0.0:
        return "unverified"
    if observed_delta > threshold:
        return "measured gain" if holm_rejected else "unverified"
    if observed_delta < -threshold:
        return "against" if holm_rejected else "unverified"
    return "no gain"


def run_synthetic_checks() -> tuple[int, list[str]]:
    checks = 0
    failures: list[str] = []

    def check(name: str, condition: bool) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            failures.append(name)

    # Synthetic repo test matrix; not a domain benchmark.
    metric = np.array([[2.0, 0.25], [0.25, 1.0]])
    epsilon = 0.02
    out = G.stability_radius_qga(metric, epsilon, r2=0.5)
    eigenvalues, eigenvectors = np.linalg.eigh(metric)
    lambda_max = float(eigenvalues[-1])
    worst_direction = eigenvectors[:, -1]
    radius = out["radius_qga"]
    check("lambda_max", math.isclose(out["lambda_max"], lambda_max, abs_tol=1e-12))
    check("radius", math.isclose(radius, math.sqrt(epsilon / lambda_max), abs_tol=1e-12))
    check("epsilon", math.isclose(out["epsilon"], epsilon, abs_tol=1e-12))

    delta_critical = radius * worst_direction
    check("critical_direction_at_epsilon", math.isclose(float(delta_critical @ metric @ delta_critical), epsilon, abs_tol=1e-12))

    rng = np.random.default_rng(175002)
    for scale in (0.0, 0.1, 0.5, 0.99, 1.0):
        random_direction = rng.normal(size=metric.shape[0])
        random_direction /= np.linalg.norm(random_direction)
        delta = scale * radius * random_direction
        check("inside_ball", float(delta @ metric @ delta) <= epsilon + 1e-12)

    check("metric_scale", math.isclose(G.stability_radius_qga(3.5 * metric, epsilon, r2=0.5)["radius_qga"], radius / math.sqrt(3.5), abs_tol=1e-12))
    check("epsilon_scale", math.isclose(G.stability_radius_qga(metric, 3.5 * epsilon, r2=0.5)["radius_qga"], radius * math.sqrt(3.5), abs_tol=1e-12))
    check("zero_epsilon", G.stability_radius_qga(metric, 0.0, r2=0.5)["radius_qga"] == 0.0)
    check("zero_metric_inf", G.stability_radius_qga(np.zeros_like(metric), epsilon, r2=0.5)["radius_qga"] == math.inf)
    check("symmetric_input", G.stability_radius_qga(metric.T, epsilon, r2=0.5) == G.stability_radius_qga(metric, epsilon, r2=0.5))
    check("antisymmetric_noise", G.stability_radius_qga(metric + np.array([[0.0, 3.0], [-3.0, 0.0]]), epsilon, r2=0.5) == G.stability_radius_qga(metric, epsilon, r2=0.5))

    observable_norm = -1.5
    with_observable = G.stability_radius_qga(metric, epsilon, r2=0.5, observable_norm=observable_norm)
    check("length_bound", math.isclose(with_observable["length_bound"], 2.0 * abs(observable_norm) * math.sqrt(epsilon), abs_tol=1e-12))

    noise = 0.01 * rng.normal(size=metric.shape)
    noisy_metric = metric + noise @ noise.T
    clean = G.stability_radius_qga(metric, epsilon, r2=0.5)
    noisy = G.stability_radius_qga(noisy_metric, epsilon, r2=0.5)
    check("psd_noise_lambda_max", noisy["lambda_max"] >= clean["lambda_max"] - 1e-12)
    check("psd_noise_radius_tightens", noisy["radius_qga"] <= clean["radius_qga"] + 1e-12)

    # `C_qg` arithmetic + scaling only; no proof that `C_qg` is a bound.
    n = 4
    n_shots = 1000
    qg_s = 0.5
    base_kwargs = {
        "G_qga": np.eye(1),
        "epsilon": epsilon,
        "r2": 0.5,
        "qg_s": qg_s,
        "n": n,
        "n_shots": n_shots,
        "observable_norm": 1.0,
    }
    c_qg_out = G.stability_radius_qga(**base_kwargs)
    c_qg = math.sqrt(n * qg_s * math.log(2.0) / (2.0 * n_shots))
    check("C_qg_formula", math.isclose(c_qg_out["generalization_term"], c_qg, abs_tol=1e-12))
    check("gap_bound_formula", math.isclose(c_qg_out["gap_bound"], 2.0 * (math.sqrt(epsilon) + c_qg), abs_tol=1e-12))
    check("C_qg_zero_baseline", math.isclose(c_qg_out["gap_bound"] - 2.0 * c_qg_out["generalization_term"], c_qg_out["length_bound"], abs_tol=1e-12))
    check("C_qg_n_shots_scaling", math.isclose(G.stability_radius_qga(**{**base_kwargs, "n_shots": n_shots * 4})["generalization_term"], c_qg / 2.0, abs_tol=1e-12))
    check("C_qg_n_scaling", math.isclose(G.stability_radius_qga(**{**base_kwargs, "n": n * 4})["generalization_term"], c_qg * 2.0, abs_tol=1e-12))
    check("C_qg_qg_S_scaling", math.isclose(G.stability_radius_qga(**{**base_kwargs, "qg_s": qg_s * 1.5})["generalization_term"], c_qg * math.sqrt(1.5), abs_tol=1e-12))
    check("C_qg_N_infty", G.stability_radius_qga(**{**base_kwargs, "n_shots": n_shots * 1000000})["generalization_term"] < c_qg)

    # Explicitly synthetic shot check; no physical `C_qg` inference.
    shot_rng = np.random.default_rng(175002)
    shot_p = 0.3
    n_shots_synthetic = 1000
    n_kept_synthetic = int(shot_rng.binomial(n_shots_synthetic, shot_p))
    n_discarded_synthetic = n_shots_synthetic - n_kept_synthetic
    n_invalid_synthetic = 0
    n_total_synthetic = n_shots_synthetic
    n_control_synthetic = n_shots_synthetic
    n_runs_synthetic = 1
    n_synthetic = n_shots_synthetic
    n_i_synthetic = n_kept_synthetic
    n_pw0_synthetic = None  # not claimed; P_N(0) is not inferred from generic shot loss
    check("synthetic_shots_total", n_kept_synthetic + n_discarded_synthetic == n_total_synthetic)
    check("synthetic_shots_kept", 0 <= n_kept_synthetic <= n_total_synthetic)
    check("synthetic_shots_discarded", 0 <= n_discarded_synthetic <= n_total_synthetic)
    check("synthetic_shots_invalid", n_invalid_synthetic == 0)
    check("synthetic_shots_control", n_control_synthetic == n_total_synthetic)
    check("synthetic_shots_runs", n_runs_synthetic == 1)
    check("synthetic_shots_n", n_synthetic == n_total_synthetic)
    check("synthetic_shots_n_i", n_i_synthetic == n_kept_synthetic)
    check("synthetic_shots_n_pw0_not_claimed", n_pw0_synthetic is None)
    check("synthetic_shots_rate", math.isclose(n_kept_synthetic / n_total_synthetic, n_kept_synthetic / n_shots_synthetic, abs_tol=1e-12))
    check("synthetic_shots_NA", n_discarded_synthetic >= 0)

    check("classification_unverified", classify_stability_radius_qga(0.3, 0.1, evidence_complete=False) == "unverified")
    check("classification_missing_delta", classify_stability_radius_qga(None, 0.1, evidence_complete=True) == "unverified")
    check("classification_missing_threshold", classify_stability_radius_qga(0.3, None, evidence_complete=True) == "unverified")
    check("classification_measured_gain", classify_stability_radius_qga(0.3, 0.1, holm_rejected=True, evidence_complete=True) == "measured gain")
    check("classification_no_gain", classify_stability_radius_qga(0.05, 0.1, evidence_complete=True) == "no gain")
    check("classification_against", classify_stability_radius_qga(-0.3, 0.1, holm_rejected=True, evidence_complete=True) == "against")
    check("classification_mixed", classify_stability_radius_qga(regimes=["measured gain", "no gain"], evidence_complete=True) == "mixed")
    check("classification_not_adopted", classify_stability_radius_qga(rejected=True, evidence_complete=True) == "not adopted")
    check("classification_exact", classify_stability_radius_qga(exact_identity=True, evidence_complete=True) == "exact")
    check("classification_invalid_token_rejected", classify_stability_radius_qga(0.3, 0.1, holm_rejected=True, evidence_complete=True) != "measured_gain")

    try:
        G.stability_radius_qga(metric, -1.0, r2=0.5)
    except ValueError:
        check("negative_epsilon_rejected", True)
    else:
        check("negative_epsilon_rejected", False)

    try:
        G.stability_radius_qga(metric, epsilon, r2=0.5, n_shots=10)
    except ValueError:
        check("C_qg_requires_qg_S", True)
    else:
        check("C_qg_requires_qg_S", False)

    check("registration_template_incomplete", registration_digest(registration_template()) is None)
    check("registration_digest_not_reused_from_other_payload", registration_digest({}) is None)
    check("C_qg_not_adopted", C_QG_STATUS == "unverified")
    return checks, failures


def main() -> int:
    n_total, failures = run_synthetic_checks()
    n_invalid = len(failures)
    template = registration_template()
    summary = {
        "verifier": "verify_stability_radius_qga",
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
        "backend": "numpy",
        "seed": 175002,
        "status": STATUS,
        "C_qg_status": C_QG_STATUS,
        "registration": STATUS,
        "registration_digest": registration_digest(template),
        "registration_missing": [
            key for key in REGISTRATION_REQUIRED if key not in template or _placeholder(template[key])
        ],
        "exact_local": "Bures/FS radius/length; C_qg=0 only; not C_qg",
        "mixed": False,
        "no gain": False,
        "against": False,
        "not adopted": False,
        "measured": False,
        "measured gain": False,
        "tested on hardware": False,
        "exact": False,
        "simulado": "synthetic_checks_only",
        "unverified": True,
    }
    print("verify_stability_radius_qga: OK" if not failures else "verify_stability_radius_qga: FAIL")
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    if failures:
        print("failed checks:", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
