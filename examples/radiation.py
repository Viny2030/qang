"""Reproducible checks for the external `radiation` proposal.

Checks only the algebra of

    R(theta, phi) = N * (p1 + alpha * cos(phi)),
    p1 = sin(theta / 2)**2,

and a conditional reduction to the verified `qang.polarization.malus_intensity`.
No Rayleigh/Mie source, emission model, polarization-resolved physical contrast,
astronomy/NV/paleomagnetism claim, hardware, or normalization default is invented.

Chosen numerical contract for checks only: N=1, alpha=1/2, theta/phi in rad,
R per solid angle; output scale and emission model remain external.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

from qang.polarization import malus_intensity
from qang.qfalsify import file_sha256

SEED = 175003
BACKEND = "NumPy/exact grid + qang.polarization; no hardware; no Rayleigh/Mie"
RAD_PER_QGA = 2.0 * math.pi / 1000.0


def p1_excited(theta: float) -> float:
    """Excited population p1=sin^2(theta/2); p0=1-p1; p1 in [0,1]."""
    return math.sin(theta / 2.0) ** 2


def radiation(theta: float, phi: float, N: float, alpha: float, p1: float | None = None) -> float:
    """R(theta,phi)=N[p1 + alpha cos(phi)]; N output scale; alpha dimensionless."""
    p1_value = p1_excited(theta) if p1 is None else p1
    return N * (p1_value + alpha * math.cos(phi))


def conditional_malus_reduction(samples: int = 128) -> Dict[str, Any]:
    """At p1=1/2, N=I0, alpha=1/2, phi=2*theta_pol, match verified Malus.

    Requires chosen restricted mapping; it is not a general identity for R.
    """
    qg_horizontal = {"Z": 1.0, "X": 0.0, "Y": 0.0}
    diffs: List[float] = []
    for phi in [2.0 * math.pi * k / samples for k in range(samples)]:
        r_value = radiation(math.pi / 2.0, phi, N=1.0, alpha=0.5, p1=0.5)
        malus_value = malus_intensity(qg_horizontal, phi / 2.0, intensity=1.0)
        diffs.append(abs(r_value - malus_value))
    return {
        "conditions": "p1=1/2; N=I0; alpha=1/2; theta=pi/2; phi=2*theta_pol; horizontal qg_Z=1; qg_X=qg_Y=0",
        "max_abs_diff": max(diffs),
        "conditional_match": max(diffs) < 1e-12,
        "general_match": False,
        "verified_model": "qang.polarization.malus_intensity",
    }


def normalization_check(samples_theta: int = 400, samples_phi: int = 800) -> Dict[str, Any]:
    """Numeric spherical total for chosen per-solid-angle R; N=1/(2*pi) for R_total=1."""
    N = 1.0 / (2.0 * math.pi)
    alpha = 0.25  # numerical check; pointwise nonnegativity is checked separately
    theta_grid = [math.pi * (i + 0.5) / samples_theta for i in range(samples_theta)]
    phi_grid = [2.0 * math.pi * j / samples_phi for j in range(samples_phi)]
    total = 0.0
    min_value = math.inf
    for theta in theta_grid:
        for phi in phi_grid:
            value = radiation(theta, phi, N=N, alpha=alpha)
            min_value = min(min_value, value)
            total += value * math.sin(theta)
    total *= (math.pi / samples_theta) * (2.0 * math.pi / samples_phi)
    analytic_total_for_N = 2.0 * math.pi * N
    return {
        "chosen_normalization": "R per solid angle; R_total=integral_sphere R dOmega=1",
        "N_for_R_total_1_if_shape_total_2pi": N,
        "alpha": alpha,
        "R_total_numeric": total,
        "R_total_analytic_without_alpha_dependence": analytic_total_for_N,
        "R_total_residual_numeric": total - 1.0,
        "R_total_residual_analytic": analytic_total_for_N - 1.0,
        "pointwise_min_sampled": min_value,
        "pointwise_nonnegative_sampled": min_value >= 0.0,
        "note": "normalization does not imply pointwise nonnegativity; alpha restrictions are separate",
    }


def nonnegativity_conditions() -> Dict[str, Any]:
    """Return conditions for R>=0; test a counterexample at poles/equator."""
    counterexamples = {
        "north_pole_alpha_positive_phi_pi": radiation(0.0, math.pi, N=1.0, alpha=0.5),
        "north_pole_alpha_negative_phi_0": radiation(0.0, 0.0, N=1.0, alpha=-0.5),
        "south_pole_alpha_gt1_phi_pi": radiation(math.pi, math.pi, N=1.0, alpha=1.5),
    }
    return {
        "pointwise_condition": "p1 + alpha*cos(phi) >= 0 for all included theta,phi, if R per output scale N>0",
        "global_full_sphere_alpha0_condition": "alpha=0 if theta=0,pi and phi full period, because p1=0 at pole; otherwise restrict theta/domain or allow N/R signed",
        "weaker_condition": "|alpha| <= min_theta p1 only if |alpha*cos(phi)| bound must hold; full sphere p1=0 at poles forces alpha=0",
        "note": "|alpha|<=1 alone does not guarantee R>=0",
        "counterexamples_with_N1": counterexamples,
    }


def run_checks() -> Dict[str, Any]:
    theta_samples = [0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0, math.pi]
    phi_samples = [0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0, 2.0 * math.pi]
    samples = [
        {"theta": theta, "phi": phi, "R": radiation(theta, phi, N=1.0, alpha=0.5)}
        for theta in theta_samples
        for phi in phi_samples
    ]
    pole_checks = {
        "theta0_p1": p1_excited(0.0),
        "theta_pi_p1": p1_excited(math.pi),
        "theta_half_pi_p1": p1_excited(math.pi / 2.0),
        "theta0_qg_z": math.cos(0.0),
        "theta_pi_qg_z": math.cos(math.pi),
        "theta0_m_qg": 1000.0 * math.cos(0.0),
        "theta_pi_m_qg": 1000.0 * math.cos(math.pi),
        "theta0_R_phi_dependence": radiation(0.0, 0.0, 1.0, 0.5) != radiation(0.0, math.pi, 1.0, 0.5),
        "theta_pi_R_phi_dependence": radiation(math.pi, 0.0, 1.0, 0.5) != radiation(math.pi, math.pi, 1.0, 0.5),
        "note": "Bloch pole phi_B undefined; radiation azimuth phi in R is separate unless contract identifies them",
    }
    results = {
        "name": "radiation",
        "status": "sin_verificar",
        "formula": "R(theta,phi)=N[p1 + alpha cos(phi)]; p1=sin(theta/2)^2; p1+alpha cos(phi) conditional",
        "contract_type": "chosen algebraic + verified-polarization contrast; original proposal unverified",
        "N": "fixed output scale/normalization; not number shots N, N_eff, n, K, k, P_N, P_K, W, m-qg, mHa, V_0, B, rho, P, T, qga, qg; output unit + R_total required",
        "p1": "excited population p1=sin^2(theta/2); p1 in [0,1]; p0=1-p1; qg_Z=1-2p1=cos(theta); m-qg=1000qg_Z; not P(X), P_N, kept, N_eff, m-qg, mHa, V_0",
        "alpha": "dimensionless angular contrast; not m-qg, mHa, B, nT, Tesla, qg_Z, qg_P, qg_ZZ, V_0, N, alpha in qfalsify, lambda, h_pqrs; original alpha value not repo default",
        "theta": "theta in [0,pi]; theta_qga=1000theta/(2pi); p1=sin^2(theta/2); poles theta=0,pi; equator theta=pi/2; no silent identification with radiation azimuth",
        "phi": "radiation azimuth phi in [0,2pi); periodic phi~phi+2pi; separate Bloch phi_B; Bloch phi undefined at Bloch poles only if phi=phi_B; R phi not same as polarization analyser angle unless contract says so",
        "emission_model": "not provided; must specify emitter, excitation p1, angular emission pattern, wavelength/frequency, radiative lifetime, spectral intensity, dipole orientation, geometry, absorption/re-emission; no Rayleigh/Mie invented",
        "polarization": "not determined by p1 alone; must specify incident/emitted polarization, analyser, Stokes S0,S1,S2,S3, qg_X,qg_Y,qg_Z, P=sqrt(qg_X^2+qg_Y^2+qg_Z^2), linear/circular, Mueller/Jones; conditional contrast uses horizontal qg_Z=1",
        "normalization": "R unit per solid angle or per angle must be declared; R_total=integral R dOmega or integral R dphi...; R_total, R_mean=R_total/(4pi); choose N; if R_total=1 per solid angle and full sphere, N=1/(2pi); alpha does not affect total if phi full period; pointwise R>=0 separate",
        "scaling": "R->aR if N->aN; a=1000 only external unit scaling not m-qg; not m-qg->mHa; no qg/m-qg/qga conversion to intensity; angle qga phi_qga=1000phi/(2pi), theta_qga=1000theta/(2pi); trig uses radians",
        "objective": "no VQE/E_total/regularized_energy objective added; if external J=J0+lambda_R * F(R), define F, lambda_R units, normalization, weights; lambda_R not lambda_theta/lambda_phi/lambda/natural_step/P(X)",
        "external_contrast": {
            "required": "Rayleigh or Mie with verified package/source, incident polarization, particle size, refractive indices, wavelength, geometry, normalization, independent measured or reference angular profile",
            "Rayleigh": "not verified in repo; no invented phase function; any separate standard formula must match convention",
            "Mie": "not verified in repo; miepython/PyMieScatt not installed; no invented Mie series",
            "verified_physical_model_checked": "qang.polarization Malus/Stokes/Mueller, tests/test_polarization.py",
            "conditional_malus_reduction": conditional_malus_reduction(),
        },
        "nonnegativity": nonnegativity_conditions(),
        "normalization_check": normalization_check(),
        "poles": pole_checks,
        "samples": samples,
        "disallowed_inferences": [
            "qang rescala observables; no emission proof",
            "no paleomagnetismo", "no paleo", "no astronomía", "no astronomy", "no NV",
            "m-qg no es mHa", "m-qg not mHa", "m-qg=mHa", "m-qg=B", "m-qg=ρ", "m-qg=V_0",
            "m-qg not B", "m-qg not B_r", "m-qg not M", "m-qg not M_r", "m-qg not M_s",
            "m-qg not nT", "m-qg not Tesla", "m-qg not muT", "m-qg not B_rho",
            "not m-qg=P", "not m-qg=T", "not m-qg=V_0", "not m-qg=mHa",
        ],
        "qfalsify": "P(X>=k), P(X<=k), Holm, shots_for_power, SHA-256 separate; no validation of radiation/Rayleigh/Mie; no shots_for_power for N/alpha/R/V_0/B/nT/Tesla/m-qg/mHa",
        "reproducibility": {
            "seed": SEED,
            "backend": BACKEND,
            "script": str(Path(__file__).resolve()),
            "script_sha256": file_sha256(str(Path(__file__).resolve())),
            "results_json": "examples/radiation_results.json",
            "shots": None,
            "hardware": False,
        },
    }
    return results


def main() -> None:
    results = run_checks()
    output = Path(__file__).resolve().parent / "radiation_results.json"
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "name": results["name"],
        "status": results["status"],
        "conditional_malus_match": results["external_contrast"]["conditional_malus_reduction"]["conditional_match"],
        "normalization_residual": results["normalization_check"]["R_total_residual_numeric"],
        "pointwise_nonnegative_sampled": results["normalization_check"]["pointwise_nonnegative_sampled"],
        "Rayleigh_Mie_checked": False,
        "m_qg_is_mHa": False,
        "m_qg_is_B": False,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
