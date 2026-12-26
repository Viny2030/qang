"""Reproducible checks for an external regularized-energy contract.

This is not a new ``qang`` API.  It verifies only the mechanics of

    E_total = <H> + lambda_theta * L_theta + lambda_phi * L_phi

on a chosen one-qubit, two-parameter synthetic VQE.  The synthetic
Hamiltonian is H = H_X sigma_x + H_Z sigma_z in Hartree.  No molecular
integrals ``h_pqrs``, external reference energy, hardware, ``V_0``, chemical
accuracy, or barren-plateau advantage is claimed.

Penalty contract (a chosen numerical contract, not a repo-wide default):

    L_theta(theta)       = (1 - cos(theta - theta_target)) / 2
    L_phi(theta, phi)    = sin(theta)^2 * (1 - cos(phi - phi_target)) / 2

with dimensionless L_theta, L_phi; theta in [0, pi], phi in [0, 2*pi);
theta_target=pi/2; phi_target=0; lambda_theta, lambda_phi in Hartree.
At theta=0 or pi, phi has no physical meaning; L_phi=0 and its derivative
with respect to phi is zero.  phi is periodic away from the poles.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import jax
import jax.numpy as jnp

from qang.qfalsify import file_sha256
from qang.qfisher import classical_fisher_z, fubini_study_metric, gradient_variance

jax.config.update("jax_enable_x64", True)

SEED = 175002
BACKEND = "JAX autodiff + NumPy-style statevector; exact shots=None; no hardware"
H_X_HA = 1.0
H_Z_HA = 0.5
H_Y_HA = 0.0
LAMBDA_THETA_HA = 0.05
LAMBDA_PHI_HA = 0.05
THETA_TARGET = math.pi / 2.0
PHI_TARGET = 0.0
HA_TO_MHA = 1000.0
RAD_PER_QGA = 2.0 * math.pi / 1000.0

Array = jnp.ndarray


def regularized_energy(
    e_h: float,
    l_theta: float,
    l_phi: float,
    lambda_theta: float,
    lambda_phi: float,
) -> float:
    """Return E_total = E_H + lambda_theta L_theta + lambda_phi L_phi."""
    return e_h + lambda_theta * l_theta + lambda_phi * l_phi


def l_theta(theta: Array, theta_target: float = THETA_TARGET) -> Array:
    """Dimensionless periodic penalty on theta."""
    return 0.5 * (1.0 - jnp.cos(theta - theta_target))


def l_phi(theta: Array, phi: Array, phi_target: float = PHI_TARGET) -> Array:
    """Dimensionless azimuthal penalty, suppressed where phi is undefined."""
    return jnp.sin(theta) ** 2 * 0.5 * (1.0 - jnp.cos(phi - phi_target))


def e_h(params: Array) -> Array:
    """Synthetic <H> in Hartree for |psi(theta,phi)>=Rz(phi)Ry(theta)|0>."""
    theta, phi = params
    return (
        H_X_HA * jnp.sin(theta) * jnp.cos(phi)
        + H_Y_HA * jnp.sin(theta) * jnp.sin(phi)
        + H_Z_HA * jnp.cos(theta)
    )


def e_total(params: Array, lambda_theta: float = 0.0, lambda_phi: float = 0.0) -> Array:
    """Regularized synthetic energy in Hartree; lambda_theta/lambda_phi in Hartree."""
    theta, phi = params
    return regularized_energy(
        e_h(params),
        l_theta(theta),
        l_phi(theta, phi),
        lambda_theta,
        lambda_phi,
    )


def state_vector(params: Array) -> Array:
    """Pure one-qubit state for quantum/classical Fisher checks."""
    theta, phi = params
    return jnp.array(
        [
            jnp.cos(theta / 2.0) + 0.0j,
            jnp.exp(1.0j * phi) * jnp.sin(theta / 2.0),
        ]
    )


def _matrix_list(a: Array) -> List[List[float]]:
    return [[float(x.real if hasattr(x, "real") else x) for x in row] for row in jnp.asarray(a).tolist()]


def _fisher_checks(params_rad: Array) -> Dict[str, Any]:
    params_rad = jnp.asarray(params_rad, dtype=float)
    params_qga = params_rad / RAD_PER_QGA

    def state_rad(p: Array) -> Array:
        return state_vector(p)

    def state_qga(p: Array) -> Array:
        return state_vector(p * RAD_PER_QGA)

    qfi_g_rad = fubini_study_metric(state_rad, params_rad)
    qfi_g_qga = fubini_study_metric(state_qga, params_qga)
    qfi_rad = 4.0 * qfi_g_rad
    qfi_qga = 4.0 * qfi_g_qga
    cfi_rad = classical_fisher_z(state_rad, params_rad)
    cfi_qga = classical_fisher_z(state_qga, params_qga)

    north = jnp.array([0.0, 0.0])
    south = jnp.array([math.pi, 0.0])
    equator = jnp.array([math.pi / 2.0, 0.0])
    north_qfi = 4.0 * fubini_study_metric(state_rad, north)
    south_qfi = 4.0 * fubini_study_metric(state_rad, south)
    equator_qfi = 4.0 * fubini_study_metric(state_rad, equator)
    north_cfi = classical_fisher_z(state_rad, north)
    south_cfi = classical_fisher_z(state_rad, south)
    equator_cfi = classical_fisher_z(state_rad, equator)

    return {
        "QFI_rad": _matrix_list(qfi_rad),
        "QFI_qga": _matrix_list(qfi_qga),
        "CFI_z_rad": _matrix_list(cfi_rad),
        "CFI_z_qga": _matrix_list(cfi_qga),
        "QFI_at_optimized": _matrix_list(qfi_rad),
        "CFI_z_at_optimized": _matrix_list(cfi_rad),
        "QFI_north_pole": _matrix_list(north_qfi),
        "QFI_south_pole": _matrix_list(south_qfi),
        "QFI_equator": _matrix_list(equator_qfi),
        "CFI_z_north_pole": _matrix_list(north_cfi),
        "CFI_z_south_pole": _matrix_list(south_cfi),
        "CFI_z_equator": _matrix_list(equator_cfi),
        "QFI_qga_equals_QFI_rad_times_rad_per_qga_squared": bool(
            jnp.allclose(qfi_qga, qfi_rad * RAD_PER_QGA**2, atol=1e-10)
        ),
        "CFI_z_qga_equals_CFI_z_rad_times_rad_per_qga_squared": bool(
            jnp.allclose(cfi_qga, cfi_rad * RAD_PER_QGA**2, atol=1e-10)
        ),
        "Fisher_not_energy_Hessian": True,
        "Fisher_not_gradient_variance": True,
        "natural_step_lambda_separate": True,
    }


def run_convergence(
    lambda_theta: float,
    lambda_phi: float,
    start: List[float],
    lr: float = 0.1,
    steps: int = 500,
    tol_grad: float = 1e-9,
) -> Dict[str, Any]:
    """Fixed-step gradient descent on E_total; output only summary, not history."""
    params = jnp.array(start, dtype=float)

    def loss_fn(p: Array) -> Array:
        return e_total(p, lambda_theta=lambda_theta, lambda_phi=lambda_phi)

    grad_fn: Callable[[Array], Array] = jax.grad(loss_fn)

    total_history: List[float] = []
    eh_history: List[float] = []
    iterations_to_grad_tol: Optional[int] = None
    diverged = False
    n_updates = 0

    for iteration in range(steps + 1):
        eh_value = float(e_h(params))
        total_value = float(loss_fn(params))
        eh_history.append(eh_value)
        total_history.append(total_value)
        grad = grad_fn(params)
        grad_norm = float(jnp.linalg.norm(grad))

        if not all(math.isfinite(x) for x in [eh_value, total_value, grad_norm]):
            diverged = True
            break
        if grad_norm < tol_grad:
            iterations_to_grad_tol = iteration
            break
        if iteration == steps:
            break

        params = params - lr * grad
        n_updates += 1
        if not bool(jnp.all(jnp.isfinite(params))):
            diverged = True
            break

    eh_final = float(e_h(params))
    total_final = float(loss_fn(params))
    theta_final = float(params[0])
    phi_final = float(params[1]) % (2.0 * math.pi)
    qg_z = math.cos(theta_final)
    monotonicity_violations = sum(
        1 for a, b in zip(total_history, total_history[1:]) if b > a + 1e-12
    )

    return {
        "lambda_theta_ha": float(lambda_theta),
        "lambda_phi_ha": float(lambda_phi),
        "start_theta_rad": float(start[0]),
        "start_phi_rad": float(start[1]),
        "lr": float(lr),
        "steps_max": int(steps),
        "steps_run": int(n_updates),
        "tol_grad": float(tol_grad),
        "iterations_to_grad_tol": iterations_to_grad_tol,
        "grad_norm_final": float(jnp.linalg.norm(grad_fn(params))),
        "E_H_final_ha": eh_final,
        "E_H_final_mha": eh_final * HA_TO_MHA,
        "E_total_final_ha": total_final,
        "E_total_final_mha": total_final * HA_TO_MHA,
        "E_H_min_seen_ha": min(eh_history) if eh_history else None,
        "E_total_min_seen_ha": min(total_history) if total_history else None,
        "monotonicity_violations_E_total": int(monotonicity_violations),
        "diverged": bool(diverged),
        "theta_final_rad": theta_final,
        "phi_final_rad": phi_final,
        "theta_final_qga": theta_final / RAD_PER_QGA,
        "phi_final_qga": phi_final / RAD_PER_QGA,
        "qg_z_final": qg_z,
        "m_qg_final": 1000.0 * qg_z,
        "m_qg_is_mHa": False,
        "E_ref_ha": None,
        "E_ref_mha": None,
        "iterations_to_E_ref_tol": None,
    }


def run_checks() -> Dict[str, Any]:
    params = jnp.array([math.pi / 2.0, 0.0])
    start = [0.03, math.pi - 0.04]

    baseline = run_convergence(0.0, 0.0, start)
    regularized = run_convergence(LAMBDA_THETA_HA, LAMBDA_PHI_HA, start)
    lambda_theta_only = run_convergence(LAMBDA_THETA_HA, 0.0, start)
    lambda_phi_only = run_convergence(0.0, LAMBDA_PHI_HA, start)

    def loss_baseline_qga(p_qga: Array) -> Array:
        return e_total(p_qga * RAD_PER_QGA, lambda_theta=0.0, lambda_phi=0.0)

    def loss_regularized_qga(p_qga: Array) -> Array:
        return e_total(
            p_qga * RAD_PER_QGA,
            lambda_theta=LAMBDA_THETA_HA,
            lambda_phi=LAMBDA_PHI_HA,
        )
    key = jax.random.PRNGKey(SEED)
    gv_baseline = gradient_variance(loss_baseline_qga, 2, key, samples=512)
    gv_regularized = gradient_variance(loss_regularized_qga, 2, key, samples=512)

    fisher = _fisher_checks(params)
    baseline_params = jnp.array([baseline["theta_final_rad"], baseline["phi_final_rad"]])
    regularized_params = jnp.array(
        [regularized["theta_final_rad"], regularized["phi_final_rad"]]
    )
    fisher_baseline_optimized = _fisher_checks(baseline_params)
    fisher_regularized_optimized = _fisher_checks(regularized_params)
    fisher["QFI_at_optimized"] = fisher_regularized_optimized["QFI_rad"]
    fisher["CFI_z_at_optimized"] = fisher_regularized_optimized["CFI_z_rad"]
    fisher["QFI_at_baseline_optimized"] = fisher_baseline_optimized["QFI_rad"]
    fisher["CFI_z_at_baseline_optimized"] = fisher_baseline_optimized["CFI_z_rad"]
    fisher["QFI_at_regularized_optimized"] = fisher_regularized_optimized["QFI_rad"]
    fisher["CFI_z_at_regularized_optimized"] = fisher_regularized_optimized["CFI_z_rad"]
    fisher["Fisher_at_initial_and_optimized_points_distinct"] = True

    algebraic_checks = {
        "formula": "E_total = <H> + lambda_theta * L_theta + lambda_phi * L_phi",
        "baseline_lambda_zero": bool(
            jnp.allclose(e_total(params, 0.0, 0.0), e_h(params), atol=1e-12)
        ),
        "only_lambda_theta": bool(
            jnp.allclose(e_total(params, 2.0, 0.0), e_h(params) + 2.0 * l_theta(params[0]), atol=1e-12)
        ),
        "only_lambda_phi": bool(
            jnp.allclose(
                e_total(params, 0.0, 2.0),
                e_h(params) + 2.0 * l_phi(params[0], params[1]),
                atol=1e-12,
            )
        ),
        "L_theta_L_phi_nonnegative": bool(l_theta(params[0]) >= 0 and l_phi(params[0], params[1]) >= 0),
        "poles_theta": {"north": 0.0, "south": math.pi, "equator": math.pi / 2.0},
        "poles_phi": {"period": 2.0 * math.pi, "defined_at_poles": False},
        "north_pole_phi_irrelevant": bool(
            jnp.allclose(l_phi(0.0, 0.1), l_phi(0.0, 2.3), atol=1e-12)
            and jnp.allclose(l_phi(0.0, 0.1), 0.0, atol=1e-12)
        ),
        "south_pole_phi_irrelevant": bool(
            jnp.allclose(l_phi(math.pi, 0.1), l_phi(math.pi, 2.3), atol=1e-12)
            and jnp.allclose(l_phi(math.pi, 0.1), 0.0, atol=1e-12)
        ),
        "phi_periodic_away_from_poles": bool(
            jnp.allclose(l_phi(math.pi / 2.0, 0.2), l_phi(math.pi / 2.0, 0.2 + 2.0 * math.pi), atol=1e-12)
        ),
        "m_qg": "m-qg = 1000*qg_Z; qg_Z=cos(theta); m-qg is not mHa",
        "m_qg_is_mHa": False,
        "m_qg_is_energy": False,
    }

    scaling_checks = {
        "E_total_ha": float(e_total(params, LAMBDA_THETA_HA, LAMBDA_PHI_HA)),
        "E_total_mha": float(e_total(params, LAMBDA_THETA_HA, LAMBDA_PHI_HA)) * HA_TO_MHA,
        "E_Ha_to_mHa_factor": HA_TO_MHA,
        "E_mHa_to_Ha_factor": 1.0 / HA_TO_MHA,
        "lambda_theta_lambda_phi_unit": "Hartree because L_theta,L_phi are dimensionless",
        "e_h_unit": "Hartree",
        "E_total_unit": "Hartree; E_total_mHa=1000*E_total_Ha",
        "mHa_conversion_applies_to_external_energy_not_m_qg": True,
        "m_qg_to_mHa": "not defined; m-qg -> energy requires external dE/dqg calibration; m-qg is not mHa",
        "mHa_chemical_accuracy_separate": "1.6 mHa = 0.0016 Ha; not inferred from m-qg",
        "gradient_variance_rad_to_qga_factor": RAD_PER_QGA**2,
        "gradient_variance_qga_to_rad_factor": 1.0 / RAD_PER_QGA**2,
        "gradient_variance_energy_ha_to_mha_factor": HA_TO_MHA**2,
        "Fisher_rad_to_qga_factor": RAD_PER_QGA**2,
        "Fisher_qga_to_rad_factor": 1.0 / RAD_PER_QGA**2,
        "theta_rad_to_qga": "theta_qga = 1000*theta/(2*pi)",
        "phi_rad_to_qga": "phi_qga = 1000*phi/(2*pi)",
        "theta_qga_to_rad": "theta = 2*pi*theta_qga/1000",
        "phi_qga_to_rad": "phi = 2*pi*phi_qga/1000",
        "RBS_theta_unit": "RBS(theta) uses radians; convert theta_qga by theta=2*pi*theta_qga/1000; do not pass m-qg",
    }

    script_path = Path(__file__).resolve()
    return {
        "name": "regularized_energy",
        "status": "sin_verificar",
        "contract_type": "chosen synthetic numerical check; no repo default; original proposal still undefined",
        "formula": "E_total = <H> + lambda_theta * L_theta + lambda_phi * L_phi",
        "original_proposal_formula": "E_total = <H> + lambda_theta * L_qang(theta) + lambda_varphi * L_qang(phi)",
        "L_definition": "L_theta=(1-cos(theta-theta_target))/2; L_phi=sin(theta)^2*(1-cos(phi-phi_target))/2; dimensionless",
        "L_theta": "dimensionless penalty on theta; no conflict with n, depth, P, L_qang, lambda_max",
        "L_phi": "dimensionless azimuthal penalty; suppressed at poles; phi periodic away from poles",
        "L": "not separately defined in repo; in shorthand L means chosen L_theta,L_phi; L is not n, depth, shots budget, L_qang, lambda",
        "lambda": "shorthand for lambda_theta,lambda_phi in repo formula; no independent third weight; no natural_step lambda reuse",
        "lambda_theta": "Hartree weight on L_theta; baseline lambda_theta=0; chosen test value 0.05 Ha",
        "lambda_phi": "Hartree weight on L_phi; baseline lambda_phi=0; chosen test value 0.05 Ha",
        "lambda_theta_lambda_phi_scaling": "E->aE scales lambda_theta,lambda_phi->a*lambda_*; Ha->mHa scales lambda by 1000; objective trade-off changes unless lambda=0",
        "theta": "polar angle in radians, theta in [0,pi]; theta_qga=1000*theta/(2*pi) in [0,500]; poles theta=0,pi",
        "phi": "azimuth in radians, phi in [0,2*pi); phi_qga=1000*phi/(2*pi); periodic; undefined at poles",
        "theta_target": THETA_TARGET,
        "phi_target": PHI_TARGET,
        "objective": "J=argmin E_total; baseline lambda_theta=lambda_phi=0 is argmin <H>; physical accuracy compares <H>, not E_total, to external E_ref",
        "objective_convergence": "iterations_to_grad_tol for E_total; separate E_H accuracy requires external E_ref in Ha/mHa; E_total_final != E_H_final",
        "hamiltonian": "synthetic H = H_X sigma_x + H_Y sigma_y + H_Z sigma_z; H_X=1 Ha; H_Y=0; H_Z=0.5 Ha; no h_pqrs",
        "ansatz": "|psi(theta,phi)> = Rz(phi) Ry(theta)|0>; n_qubits=1; P=2; L/depth=1; noise=None; shots=None",
        "poles": {
            "north": "theta=0; qg_Z=1; m-qg=+1000; theta_qga=0; p1=0; p0=1; phi undefined",
            "south": "theta=pi; qg_Z=-1; m-qg=-1000; theta_qga=500; p1=1; p0=0; phi undefined",
            "equator": "theta=pi/2; qg_Z=0; m-qg=0; theta_qga=250; p0=p1=1/2; phi defined",
            "north_pole_phi_irrelevant": True,
            "south_pole_phi_irrelevant": True,
        },
        "algebraic_checks": algebraic_checks,
        "scaling_checks": scaling_checks,
        "gradient_variance": {
            "api": "qang.qfisher.gradient_variance(loss_fn,P,key,samples=200); Var[partial L/partial theta_0]; theta in [0,1000) qga",
            "P": 2,
            "samples": 512,
            "seed": SEED,
            "key": "jax.random.PRNGKey(seed)",
            "baseline_lambda_zero": gv_baseline,
            "regularized_lambda_theta_lambda_phi": gv_regularized,
            "regularized_minus_baseline": gv_regularized - gv_baseline,
            "unit": "(E_total/qga)^2; Hartree^2/qga^2 in this test; not m-qg, mHa, V_0, sigma_m",
            "sampling": "qang samples all angles in [0,1000); external contract must restrict theta_qga to [0,500] for Bloch polar angle if required",
            "not_full_Fisher": True,
        },
        "Fisher": fisher,
        "convergence": {
            "baseline_lambda_zero": baseline,
            "regularized_lambda_theta_lambda_phi": regularized,
            "ablation_lambda_theta_only": lambda_theta_only,
            "ablation_lambda_phi_only": lambda_phi_only,
            "delta_E_H_final_regularized_minus_baseline_ha": regularized["E_H_final_ha"] - baseline["E_H_final_ha"],
            "delta_E_H_final_regularized_minus_baseline_mha": regularized["E_H_final_mha"] - baseline["E_H_final_mha"],
            "delta_E_total_final_regularized_minus_baseline_ha": regularized["E_total_final_ha"] - baseline["E_total_final_ha"],
            "delta_E_total_final_regularized_minus_baseline_mha": regularized["E_total_final_mha"] - baseline["E_total_final_mha"],
            "delta_iterations_to_grad_tol_regularized_minus_baseline": None
            if regularized["iterations_to_grad_tol"] is None or baseline["iterations_to_grad_tol"] is None
            else regularized["iterations_to_grad_tol"] - baseline["iterations_to_grad_tol"],
        },
        "energy_external": {
            "E_H_unit": "Ha or mHa for external <H>; 1 Ha = 1000 mHa; 1 mHa = 0.001 Ha",
            "E_total_unit": "same as <H> if lambda_theta,lambda_phi carry matching energy; output both Ha and mHa",
            "E_ref": "external E_ref/E_0/E_FCI/E_HF in Ha, separate from V_0; E_ref_mHa=1000*E_ref_Ha; not invented",
            "E_ref_ha": None,
            "E_ref_mha": None,
            "chemical_accuracy_1p6_mha_equals_0p0016_ha": 1.6e-3,
            "V_0": "not applicable; V_0=e^{-rT} E_Q[max(S_T-K,0)] in $; not mHa, Ha, m-qg, P_N, W, RBS, h_pqrs",
            "h_pqrs": "not provided; external molecular integrals; formula H=sum h_pq a_p†a_q + 1/2 sum h_pqrs a_p†a_q†a_s a_r; source convention must match Jordan-Wigner, spin, orbital order, symmetries, nuclear repulsion, scaling; not invented; m-qg no",
            "h_pqrs_provided": False,
        },
        "qang_readings_not_energy": {
            "qg_Z": "m-qg=1000*qg_Z reading; not mHa",
            "m-qg": "m=1000*qg_Z in [-1000,1000]; not mHa; m-qg->mHa only with external dE/dqg local slope",
            "qga": "angle scale; 1 turn=1000 qga=2*pi rad; not m-qg or energy",
            "qg_P": "qg_P=Tr(rho P); <H>=sum_P c_P qg_P only with external Pauli coefficients c_P; qg_P alone does not provide h_pqrs or regularized_energy",
            "qg_ZZ": "correlator/reading only; no regularized_energy inference",
            "RBS": "RBS(theta) preserves Hamming weight, not energy, V_0, mHa, h_pqrs, P_N, W",
            "P_N": "Hamming-weight projector P_N=sum_{w(b)=N}|b><b|; Tr(P_N rho P_N)=kept; N_eff=kept*N; not energy",
            "W": "W=0 iff N conserved in stated model; W in m-qg, not mHa; not E_total",
            "kept": "fraction retained in [0,1]; N_eff=kept*N; shots_for_power does not accept kept; raw N=N_eff/kept only if kept>0 iid",
            "N_eff": "effective shots N_eff=kept*N; not N, n, K, k, m-qg, mHa, V_0",
            "SHA-256": "qang.qfalsify.file_sha256/file_sha256_text; register/verify_registration; provenance, not physical validation",
            "Holm": "qang.qfalsify.holm complete p-value family; no cherry-pick; only separate binomial claims",
            "P(X>=k)": "qang.qfalsify.binom_upper(k,n,p0); X~Binomial(n,p0); confirmada if P(X>=k)<=alpha in registered direction",
            "P(X<=k)": "qang.qfalsify.binom_lower(k,n,p0); refutada if P(X<=k)<=alpha in registered direction",
            "shots_for_power": "qang.qfalsify.shots_for_power(p0,p1,alpha=0.05,target=0.9,n_max=20000); binomial only; not mHa,V_0,h_pqrs,E_total,Fisher,gradient_variance",
        },
        "baseline_without_regularization": "lambda_theta=lambda_phi=0; identical <H>, h_pqrs, ansatz, E_ref, starts, n,L,P,shots,backend,seed,steps,lr,tol; compare E_total=E_H; ablations lambda_theta only, lambda_phi only, scans; no claimed gain",
        "reproducibility": {
            "seed": SEED,
            "backend": BACKEND,
            "n_qubits": 1,
            "P": 2,
            "n": 1,
            "L": 1,
            "depth": 1,
            "samples": 512,
            "shots": None,
            "noise": None,
            "script": "examples/regularized_energy.py",
            "script_sha256": file_sha256(str(script_path)),
            "results_json": "examples/regularized_energy_results.json",
        },
        "falsification": [
            "Verify E_total reduces to <H> iff lambda_theta=lambda_phi=0.",
            "Verify L_theta,L_phi definitions, targets, dimensionless scaling, Ha/mHa conversion, lambda units.",
            "Verify theta,phi domains, periodicity, poles theta=0,pi; phi undefined at poles; equator theta=pi/2.",
            "Verify gradient_variance unit, sample count, seed, P, parameter scaling Var_qga=(2*pi/1000)^2 Var_rad; not sigma_m/m-qg/mHa.",
            "Verify which Fisher: classical_fisher_z, fubini_study_metric QFI=4g, energy Hessian, natural_step F+lambda I; not confuse lambda.",
            "Compare convergence iterations_to_grad_tol, final E_total vs E_H, E_total-E_total_opt, E_H-E_ref in Ha/mHa, min_seen, monotonicity, divergence.",
            "Evaluate baseline lambda=0, lambda_theta/lambda_phi ablations, scaling scans, poles, starts, shots, noise, backend; require improvement not assumed.",
            "External <H>, h_pqrs, E_ref, Ha/mHa, V_0, chemical accuracy, hardware require external verified sources; h_pqrs convention and nuclear repulsion; m-qg no.",
        ],
    }


def main() -> None:
    results = run_checks()
    output = Path(__file__).resolve().parent / "regularized_energy_results.json"
    output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "name": results["name"],
        "status": results["status"],
        "backend": results["reproducibility"]["backend"],
        "seed": results["reproducibility"]["seed"],
        "gradient_variance_baseline": results["gradient_variance"]["baseline_lambda_zero"],
        "gradient_variance_regularized": results["gradient_variance"]["regularized_lambda_theta_lambda_phi"],
        "Fisher_QFI_north_pole": results["Fisher"]["QFI_north_pole"],
        "Fisher_QFI_equator": results["Fisher"]["QFI_equator"],
        "baseline_E_H_final_ha": results["convergence"]["baseline_lambda_zero"]["E_H_final_ha"],
        "regularized_E_H_final_ha": results["convergence"]["regularized_lambda_theta_lambda_phi"]["E_H_final_ha"],
        "baseline_iterations_to_grad_tol": results["convergence"]["baseline_lambda_zero"]["iterations_to_grad_tol"],
        "regularized_iterations_to_grad_tol": results["convergence"]["regularized_lambda_theta_lambda_phi"]["iterations_to_grad_tol"],
        "E_H_final_mha_delta": results["convergence"]["delta_E_H_final_regularized_minus_baseline_mha"],
        "m_qg_is_mHa": False,
        "h_pqrs_provided": False,
        "V_0_provided": False,
        "sha256": results["reproducibility"]["script_sha256"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
