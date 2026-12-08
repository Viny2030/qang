from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("qiskit.quantum_info")

from experiments.qg_qnn_benchmark import (  # noqa: E402
    ARMS,
    Arm,
    BenchmarkConfig,
    expectation_z0_qg,
    expectation_z0_raw,
    initial_params,
    loss_and_grad,
    loss_only,
    n_parameters,
    summarize_runs,
)


def _arm(parametrization: str) -> Arm:
    if parametrization == "raw":
        return Arm("raw_test", "raw", "uniform_pi")
    return Arm("qg_test", "qg", "uniform_q")


def test_qg_ansatz_matches_raw_arccos() -> None:
    rng = np.random.default_rng(7)
    n_qubits = 3
    reps = 2
    n_params = n_parameters(n_qubits, reps)
    q = rng.uniform(-0.9, 0.9, n_params)
    theta = np.arccos(q)

    raw_value = expectation_z0_raw(theta, n_qubits, reps)
    qg_value = expectation_z0_qg(q, n_qubits, reps)

    assert raw_value == pytest.approx(qg_value, abs=1e-10)


@pytest.mark.parametrize("parametrization", ["raw", "qg"])
def test_parameter_shift_gradient_matches_finite_difference(parametrization: str) -> None:
    arm = _arm(parametrization)
    n_qubits = 2
    reps = 1
    n_params = n_parameters(n_qubits, reps)
    target = 0.3
    if parametrization == "raw":
        params = np.linspace(0.05, 0.25, n_params)
    else:
        params = np.linspace(-0.4, 0.4, n_params)

    _, analytic_grad, _ = loss_and_grad(params, arm, n_qubits, reps, target)
    eps = 1e-5
    numeric_grad = np.zeros(n_params, dtype=float)
    for i in range(n_params):
        plus = params.copy()
        minus = params.copy()
        plus[i] += eps
        minus[i] -= eps
        numeric_grad[i] = (loss_only(plus, arm, n_qubits, reps, target) - loss_only(minus, arm, n_qubits, reps, target)) / (2.0 * eps)

    np.testing.assert_allclose(analytic_grad, numeric_grad, rtol=1e-4, atol=1e-5)


def test_qg_jacobian_is_not_optional() -> None:
    arm = _arm("qg")
    params = np.array([0.1, -0.2])
    n_qubits = 2
    reps = 0
    target = 0.0
    _, analytic_grad, _ = loss_and_grad(params, arm, n_qubits, reps, target)

    eps = 1e-5
    i = 0
    plus = params.copy()
    minus = params.copy()
    plus[i] += eps
    minus[i] -= eps
    numeric = (loss_only(plus, arm, n_qubits, reps, target) - loss_only(minus, arm, n_qubits, reps, target)) / (2.0 * eps)
    missing_jacobian = analytic_grad[i] * np.sqrt(1.0 - params[i] ** 2)

    assert analytic_grad[i] == pytest.approx(numeric, rel=1e-4, abs=1e-5)
    assert missing_jacobian != pytest.approx(numeric, rel=1e-3, abs=1e-5)


def test_qg_boundary_gradient_is_rejected() -> None:
    arm = _arm("qg")
    params = np.zeros(n_parameters(1, 0))
    params[0] = 1.0
    with pytest.raises(ValueError, match="singular at qg_Z=±1"):
        loss_and_grad(params, arm, 1, 0, 0.0)


def test_initialization_bounds_and_reproducibility() -> None:
    n_params = 16
    for arm in ARMS:
        rng_a = np.random.default_rng(123)
        rng_b = np.random.default_rng(123)
        a = initial_params(arm, n_params, rng_a)
        b = initial_params(arm, n_params, rng_b)
        np.testing.assert_array_equal(a, b)
        if arm.parametrization == "raw":
            lower = 0.0
            upper = 2.0 * np.pi if arm.initialization == "uniform_2pi" else np.pi
            assert np.all(a >= lower)
            assert np.all(a < upper)
        else:
            assert np.all(a > -1.0)
            assert np.all(a < 1.0)


def test_variance_diagnostic_distinguishes_constant_and_varying_gradients() -> None:
    constant = np.zeros((8, 4))
    varying = np.arange(32, dtype=float).reshape(8, 4) / 32.0
    assert np.var(constant, ddof=1) == 0.0
    assert np.var(varying, ddof=1) > 0.0


def test_zero_variance_is_distinct_from_insufficient_replication() -> None:
    arm = _arm("raw")

    def run(seed: int) -> dict[str, object]:
        return {
            "arm": arm.name,
            "n_qubits": 1,
            "reps": 0,
            "final_loss": 0.2,
            "initial_loss": 0.3,
            "initial_grad": [0.4],
            "seed": seed,
            "steps_to_threshold": None,
            "loss_area": 0.25,
        }

    def config(seeds: tuple[int, ...]) -> BenchmarkConfig:
        return BenchmarkConfig(n_qubits=1, depths=(0,), seeds=seeds, arms=(arm,))

    one = summarize_runs([run(0)], config((0,)))[0]
    two = summarize_runs([run(0), run(1)], config((0, 1)))[0]

    for key in ("std", "variance", "grad_var_mean"):
        assert one[key] is None
        assert two[key] == 0.0
    assert one["grad_var_per_param"] is None
    assert one["grad_var_per_layer"] is None
    assert two["grad_var_per_param"] == [0.0]
    assert two["grad_var_per_layer"] == [0.0]
    assert one["grad_zero_fraction"] == 0.0
    assert two["grad_zero_fraction"] == 0.0
