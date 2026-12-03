from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qmitigation_alloc import optimal_allocation, uniform_allocation, zne_weights
from qang.qshots import (
    aer_z_memory,
    bootstrap_qg_z,
    bootstrap_zne_qg_z,
    qg_z_from_bits,
    theta_qga_from_qg_z,
    zne_qg_z,
)

THETA_QGA = 80.0
GAMMA = 0.05
ORDERS = (1.0, 2.0, 3.0)
TOTAL_SHOTS = 60000
N_BOOTSTRAP = 400
SEED = 176501


def _theta_array(qg_values) -> np.ndarray:
    return np.asarray([theta_qga_from_qg_z(value) for value in qg_values], dtype=float)


def _stats(qg_values) -> dict:
    angles = _theta_array(qg_values)
    return {
        "bias_qga": float(np.mean(angles) - THETA_QGA),
        "std_qga": float(np.std(angles, ddof=1)),
        "mse_qga2": float(np.mean((angles - THETA_QGA) ** 2)),
    }


def _check(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def check() -> list[str]:
    errors: list[str] = []
    memories = [
        aer_z_memory(THETA_QGA, shots=TOTAL_SHOTS, seed=SEED + index, noise_p=GAMMA * order)
        for index, order in enumerate(ORDERS)
    ]
    weights = zne_weights(ORDERS)
    _check(np.allclose(weights, [3.0, -3.0, 1.0]), f"unexpected ZNE weights: {weights}", errors)

    qg_by_order = [qg_z_from_bits(memory) for memory in memories]
    _check(
        qg_by_order[0] > qg_by_order[1] > qg_by_order[2],
        f"noise did not shrink qg_Z monotonically: {qg_by_order}",
        errors,
    )

    naive_qg = bootstrap_qg_z(memories[0], TOTAL_SHOTS, N_BOOTSTRAP, seed=SEED + 20)
    uniform_alloc = uniform_allocation(TOTAL_SHOTS, 3)
    variances = [float(weight * weight * (1.0 + GAMMA * order)) for weight, order in zip(weights, ORDERS)]
    optimal_alloc = optimal_allocation(TOTAL_SHOTS, variances, [1.0, 1.0, 1.0])
    uniform_qg = bootstrap_zne_qg_z(memories, uniform_alloc, N_BOOTSTRAP, seed=SEED + 21)
    optimal_qg = bootstrap_zne_qg_z(memories, optimal_alloc, N_BOOTSTRAP, seed=SEED + 22)

    naive = _stats(naive_qg)
    uniform = _stats(uniform_qg)
    optimal = _stats(optimal_qg)
    variance_ratio = float(np.var(uniform_qg, ddof=1) / np.var(optimal_qg, ddof=1))

    _check(sum(optimal_alloc) == TOTAL_SHOTS, "optimal allocation does not sum to the budget", errors)
    _check(all(shots > 0 for shots in optimal_alloc), "optimal allocation has a non-positive group", errors)
    _check(abs(naive["bias_qga"]) > 5.0, "naive baseline bias is too small for the test", errors)
    _check(abs(optimal["bias_qga"]) < 2.0, "ZNE residual bias is too large", errors)
    _check(optimal["std_qga"] < uniform["std_qga"], "optimal allocation did not reduce the bootstrap std", errors)
    _check(variance_ratio > 1.05, f"variance ratio too small: {variance_ratio}", errors)
    _check(
        optimal["mse_qga2"] < 0.5 * naive["mse_qga2"],
        "ZNE MSE is not at least half of the naive MSE",
        errors,
    )

    naive_point = theta_qga_from_qg_z(qg_by_order[0])
    zne_point = theta_qga_from_qg_z(zne_qg_z(memories, ORDERS))
    _check(abs(zne_point - THETA_QGA) < 2.0, f"ZNE point estimate off: {zne_point}", errors)

    if not errors:
        print("cap75 finite-shot ZNE audit:")
        print("noise_order | qg_Z")
        for order, qg_z in zip(ORDERS, qg_by_order):
            print(f"{order:.0f} | {qg_z:+.6f}")
        print(f"weights = {np.array2string(weights, precision=3)}")
        print(f"naive_point_qga = {naive_point:.6f}")
        print(f"zne_point_qga = {zne_point:.6f}")
        print(f"uniform_allocation = {uniform_alloc}")
        print(f"optimal_allocation = {optimal_alloc}")
        print("estimator | bias_qga | std_qga | mse_qga2")
        for name, row in (("naive", naive), ("zne_uniform", uniform), ("zne_optimal", optimal)):
            print(
                f"{name} | {row['bias_qga']:+.6f} | {row['std_qga']:.6f} | {row['mse_qga2']:.6f}"
            )
        print(f"variance_ratio_uniform_over_optimal = {variance_ratio:.6f}")
    return errors


def main() -> int:
    errors = check()
    if errors:
        print("cap75: FAIL")
        for error in errors:
            print(" -", error)
        return 1
    print("cap75: OK (Aer depolarizing shots, ZNE, uniform vs optimal allocation)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
