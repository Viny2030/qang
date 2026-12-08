"""Reproducible raw-angle vs. qg_Z parametrization benchmark for a QNN.

Statevector backend; loss L = (<Z_0> - target)^2; hardware-efficient RY+CX ansatz.
No shot noise. Results are written as raw JSON; only summary metrics are printed.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from qiskit.quantum_info import Statevector

from qang.ansatze import hardware_efficient_ansatz, hardware_efficient_ansatz_qg

BACKEND = "qiskit-statevector"
PARAM_SHIFT = math.pi / 2.0
BOUNDARY_EPS = 1e-8


@dataclass(frozen=True)
class Arm:
    name: str
    parametrization: str  # "raw" or "qg"
    initialization: str


ARMS: Tuple[Arm, ...] = (
    Arm("raw_uniform_2pi", "raw", "uniform_2pi"),
    Arm("raw_uniform_pi", "raw", "uniform_pi"),
    Arm("qg_uniform", "qg", "uniform_q"),
    Arm("qg_cos_uniform_pi", "qg", "cos_uniform_pi"),
)


@dataclass(frozen=True)
class BenchmarkConfig:
    n_qubits: int = 4
    depths: Tuple[int, ...] = (1, 2, 4)  # qang `reps`; rotation layers = reps + 1
    seeds: Tuple[int, ...] = (0, 1, 2, 3)
    n_steps: int = 60
    learning_rate: float = 0.05
    target: float = 0.0
    grad_epsilon: float = 1e-3
    threshold: float = 1e-3
    arms: Tuple[Arm, ...] = field(default_factory=lambda: ARMS)

    def __post_init__(self) -> None:
        if self.n_qubits < 1:
            raise ValueError("n_qubits must be >= 1")
        if not self.depths or min(self.depths) < 0:
            raise ValueError("depths must contain non-negative integers")
        if not self.seeds:
            raise ValueError("at least one seed is required")
        if self.n_steps < 0:
            raise ValueError("n_steps must be >= 0")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")


def n_parameters(n_qubits: int, reps: int) -> int:
    return n_qubits * (reps + 1)


def expectation_z0_raw(theta: np.ndarray, n_qubits: int, reps: int) -> float:
    """Expectation <Z_0> for raw RY angles in [0, 2*pi]-compatible radians."""
    circuit = hardware_efficient_ansatz(n_qubits, reps, np.asarray(theta, dtype=float).tolist())
    state = Statevector.from_instruction(circuit)
    p0, p1 = state.probabilities(qargs=[0])
    return float(p0 - p1)


def expectation_z0_qg(qg_z: np.ndarray, n_qubits: int, reps: int) -> float:
    """Expectation <Z_0> for qg_Z values in [-1, 1]."""
    circuit = hardware_efficient_ansatz_qg(n_qubits, reps, np.asarray(qg_z, dtype=float).tolist())
    state = Statevector.from_instruction(circuit)
    p0, p1 = state.probabilities(qargs=[0])
    return float(p0 - p1)


def expectation_z0(params: np.ndarray, arm: Arm, n_qubits: int, reps: int) -> float:
    if arm.parametrization == "raw":
        return expectation_z0_raw(params, n_qubits, reps)
    if arm.parametrization == "qg":
        return expectation_z0_qg(params, n_qubits, reps)
    raise ValueError(f"unknown parametrization: {arm.parametrization}")


def loss_only(params: np.ndarray, arm: Arm, n_qubits: int, reps: int, target: float) -> float:
    observed = expectation_z0(params, arm, n_qubits, reps)
    return float((observed - target) ** 2)


def loss_and_grad(
    params: np.ndarray, arm: Arm, n_qubits: int, reps: int, target: float
) -> Tuple[float, np.ndarray, int]:
    """Loss, parameter-shift gradient in native coordinates, and evaluation count.

    raw: params are theta; qg: params are q=qg_Z=cos(theta).
    F_theta' is evaluated by shifting theta +/- pi/2. For qg,
    theta=arccos(q), hence dtheta/dq=-1/sqrt(1-q^2), and
    dL/dq=(dL/dtheta)(dtheta/dq). The returned gradient is dL/dtheta or dL/dq
    according to `arm.parametrization`, never silently converted.
    """
    params = np.asarray(params, dtype=float)
    n_params = len(params)
    evaluations = 0

    if arm.parametrization == "raw":
        theta = params.copy()
    elif arm.parametrization == "qg":
        if np.any(np.abs(params) >= 1.0):
            raise ValueError("QG gradient requires |qg_Z| < 1; derivative is singular at qg_Z=±1")
        theta = np.arccos(params)
    else:
        raise ValueError(f"unknown parametrization: {arm.parametrization}")

    observed = expectation_z0(params, arm, n_qubits, reps)
    evaluations += 1
    loss_value = float((observed - target) ** 2)

    f_theta_prime = np.zeros(n_params, dtype=float)
    for i in range(n_params):
        theta_plus = theta.copy()
        theta_minus = theta.copy()
        theta_plus[i] += PARAM_SHIFT
        theta_minus[i] -= PARAM_SHIFT
        f_plus = expectation_z0_raw(theta_plus, n_qubits, reps)
        f_minus = expectation_z0_raw(theta_minus, n_qubits, reps)
        evaluations += 2
        f_theta_prime[i] = (f_plus - f_minus) / 2.0

    if arm.parametrization == "raw":
        f_param_prime = f_theta_prime
    else:
        dtheta_dq = -1.0 / np.sqrt(1.0 - params**2)
        f_param_prime = f_theta_prime * dtheta_dq

    loss_grad = 2.0 * (observed - target) * f_param_prime
    return loss_value, loss_grad, evaluations


def initial_params(arm: Arm, n_params: int, rng: np.random.Generator) -> np.ndarray:
    if arm.parametrization == "raw":
        if arm.initialization == "uniform_2pi":
            return rng.uniform(0.0, 2.0 * math.pi, n_params)
        if arm.initialization == "uniform_pi":
            return rng.uniform(0.0, math.pi, n_params)
    elif arm.parametrization == "qg":
        if arm.initialization == "uniform_q":
            return rng.uniform(-1.0 + BOUNDARY_EPS, 1.0 - BOUNDARY_EPS, n_params)
        if arm.initialization == "cos_uniform_pi":
            u = rng.uniform(BOUNDARY_EPS, math.pi - BOUNDARY_EPS, n_params)
            return np.cos(u)
    raise ValueError(f"unknown initialization for {arm.name}: {arm.initialization}")


def _adam_step(
    params: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    iteration: int,
    learning_rate: float,
    arm: Arm,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    m_new = beta1 * m + (1.0 - beta1) * grad
    v_new = beta2 * v + (1.0 - beta2) * (grad**2)
    m_hat = m_new / (1.0 - beta1**iteration)
    v_hat = v_new / (1.0 - beta2**iteration)
    updated = params - learning_rate * m_hat / (np.sqrt(v_hat) + eps)
    if arm.parametrization == "raw":
        # Raw RY angles are periodic; no projection required.
        pass
    else:
        updated = np.clip(updated, -1.0 + BOUNDARY_EPS, 1.0 - BOUNDARY_EPS)
    return updated, m_new, v_new


def _first_at_or_below(values: Sequence[float], threshold: float) -> Optional[int]:
    for i, value in enumerate(values):
        if value <= threshold:
            return i
    return None


def train_run(arm: Arm, n_qubits: int, reps: int, seed: int, config: BenchmarkConfig) -> Dict[str, object]:
    n_params = n_parameters(n_qubits, reps)
    rng = np.random.default_rng(seed)
    params = initial_params(arm, n_params, rng)
    initial_params_snapshot = params.copy()

    m = np.zeros(n_params, dtype=float)
    v = np.zeros(n_params, dtype=float)
    history: List[Dict[str, Union[float, int]]] = []
    evaluations = 0

    current_loss, current_grad, used = loss_and_grad(params, arm, n_qubits, reps, config.target)
    initial_grad = current_grad.copy()
    initial_loss = current_loss
    evaluations += used
    history.append({"iteration": 0, "evaluations": evaluations, "loss": current_loss})

    for iteration in range(1, config.n_steps + 1):
        params, m, v = _adam_step(params, current_grad, m, v, iteration, config.learning_rate, arm)
        current_loss, current_grad, used = loss_and_grad(params, arm, n_qubits, reps, config.target)
        evaluations += used
        history.append({"iteration": iteration, "evaluations": evaluations, "loss": current_loss})

    final_loss = current_loss
    losses = [float(item["loss"]) for item in history]
    threshold_step = _first_at_or_below(losses, config.threshold)
    return {
        "arm": arm.name,
        "parametrization": arm.parametrization,
        "initialization": arm.initialization,
        "qg": arm.parametrization == "qg",
        "backend": BACKEND,
        "seed": seed,
        "n_qubits": n_qubits,
        "reps": reps,
        "n_params": n_params,
        "initial_params": initial_params_snapshot.tolist(),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "initial_grad": initial_grad.tolist(),
        "loss_curve": history,
        "steps_to_threshold": threshold_step,
        "evaluations_to_threshold": history[threshold_step]["evaluations"] if threshold_step is not None else None,
        "loss_area": float(sum((a + b) / 2.0 for a, b in zip(losses, losses[1:]))) if len(losses) > 1 else losses[0],
        "final_params": params.tolist(),
    }


def _var(values: np.ndarray, axis: Optional[int] = None) -> Union[np.ndarray, float]:
    if values.shape[0] < 2:
        return np.zeros(values.shape[1:]) if axis == 0 else 0.0
    return np.var(values, axis=axis, ddof=1)


def summarize_runs(runs: Sequence[Dict[str, object]], config: BenchmarkConfig) -> List[Dict[str, object]]:
    summaries: List[Dict[str, object]] = []
    keys = sorted({(str(run["arm"]), int(run["n_qubits"]), int(run["reps"])) for run in runs})
    arm_by_name = {arm.name: arm for arm in config.arms}
    for arm_name, n_qubits, reps in keys:
        selected = [run for run in runs if run["arm"] == arm_name and run["n_qubits"] == n_qubits and run["reps"] == reps]
        arm = arm_by_name[arm_name]
        final_losses = np.array([float(run["final_loss"]) for run in selected], dtype=float)
        initial_losses = np.array([float(run["initial_loss"]) for run in selected], dtype=float)
        initial_grads = np.array([run["initial_grad"] for run in selected], dtype=float)
        initial_grad_variance_per_param = _var(initial_grads, axis=0)
        assert isinstance(initial_grad_variance_per_param, np.ndarray)
        n_layers = reps + 1
        per_layer = initial_grads.reshape(len(selected), n_layers, n_qubits) if len(selected) > 0 else np.zeros((1, n_layers, n_qubits))
        per_layer_variance = _var(per_layer, axis=0)
        assert isinstance(per_layer_variance, np.ndarray)
        per_layer_variance_mean = per_layer_variance.mean(axis=1) if per_layer_variance.ndim == 2 else per_layer_variance
        grad_norms = np.linalg.norm(initial_grads, axis=1) if len(selected) else np.array([0.0])
        grad_flat = initial_grads.ravel() if len(selected) else np.array([0.0])
        has_replicates = len(selected) > 1
        variance_ddof = 1 if has_replicates else 0
        summaries.append(
            {
                "arm": arm_name,
                "parametrization": arm.parametrization,
                "initialization": arm.initialization,
                "qg": arm.parametrization == "qg",
                "backend": BACKEND,
                "seeds": [int(run["seed"]) for run in selected],
                "n_qubits": n_qubits,
                "reps": reps,
                "n_params": n_parameters(n_qubits, reps),
                "n_runs": len(selected),
                # Convergence of final loss across paired seeds.
                "mean": float(final_losses.mean()),
                "std": float(final_losses.std(ddof=variance_ddof)) if has_replicates else None,
                "variance": float(final_losses.var(ddof=variance_ddof)) if has_replicates else None,
                "initial_loss_mean": float(initial_losses.mean()),
                "initial_loss_std": float(initial_losses.std(ddof=variance_ddof)) if has_replicates else None,
                "final_loss_mean": float(final_losses.mean()),
                "final_loss_std": float(final_losses.std(ddof=variance_ddof)) if has_replicates else None,
                "steps_to_threshold_mean": _mean_optional(run["steps_to_threshold"] for run in selected),
                "loss_area_mean": _mean_float(run["loss_area"] for run in selected),
                # Early barren-plateau / saturation diagnostics at random init.
                # Variance across independent initializations requires n_runs >= 2.
                "grad_var_mean": float(np.mean(initial_grad_variance_per_param)) if has_replicates else None,
                "grad_var_overall": float(np.mean(initial_grad_variance_per_param)) if has_replicates else None,
                "grad_var_per_param": initial_grad_variance_per_param.tolist() if has_replicates else None,
                "grad_var_per_layer": per_layer_variance_mean.tolist() if has_replicates else None,
                "grad_norm_mean": float(grad_norms.mean()),
                "grad_norm_std": float(grad_norms.std(ddof=variance_ddof)) if has_replicates else None,
                "grad_zero_fraction": float(np.mean(np.abs(grad_flat) < config.grad_epsilon)),
                "n_steps": config.n_steps,
                "learning_rate": config.learning_rate,
                "target": config.target,
                "threshold": config.threshold,
            }
        )
    return summaries


def _mean_float(values: object) -> Optional[float]:
    vals = [float(value) for value in values if value is not None]  # type: ignore[union-attr]
    return float(np.mean(vals)) if vals else None


def _mean_optional(values: object) -> Optional[float]:
    vals = [float(value) for value in values if value is not None]  # type: ignore[union-attr]
    return float(np.mean(vals)) if vals else None


def run_benchmark(config: BenchmarkConfig) -> Dict[str, object]:
    runs: List[Dict[str, object]] = []
    for arm in config.arms:
        for reps in config.depths:
            for seed in config.seeds:
                runs.append(train_run(arm, config.n_qubits, reps, seed, config))
    summaries = summarize_runs(runs, config)
    return {"config": _json_config(config), "backend": BACKEND, "runs": runs, "summaries": summaries}


def _json_config(config: BenchmarkConfig) -> Dict[str, object]:
    data = asdict(config)
    data["arms"] = [asdict(arm) for arm in config.arms]
    data["depths"] = list(config.depths)
    data["seeds"] = list(config.seeds)
    return data


def _fmt_metric(value: object) -> str:
    return "NA" if value is None else f"{float(value):.6g}"


def smoke_config() -> BenchmarkConfig:
    return BenchmarkConfig(
        n_qubits=2,
        depths=(0, 1),
        seeds=(0,),
        n_steps=3,
        learning_rate=0.03,
        arms=(
            Arm("raw_uniform_2pi", "raw", "uniform_2pi"),
            Arm("qg_uniform", "qg", "uniform_q"),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run 2-qubit smoke test instead of default benchmark")
    parser.add_argument("--output", type=Path, default=Path("experiments/results/qg_qnn_benchmark.json"))
    parser.add_argument("--n-steps", type=int, default=None)
    args = parser.parse_args()

    config = smoke_config() if args.smoke else BenchmarkConfig()
    if args.n_steps is not None:
        config = replace(config, n_steps=args.n_steps)
    result = run_benchmark(config)
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")

    for summary in result["summaries"]:  # type: ignore[union-attr]
        s = summary
        print(
            f"arm={s['arm']} reps={s['reps']} mean={_fmt_metric(s['mean'])} "
            f"std={_fmt_metric(s['std'])} variance={_fmt_metric(s['variance'])} "
            f"grad_var_mean={_fmt_metric(s['grad_var_mean'])} qg={s['qg']} "
            f"backend={s['backend']} seed={s['seeds']}"
        )


if __name__ == "__main__":
    main()
