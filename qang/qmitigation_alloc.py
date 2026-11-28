from __future__ import annotations

import numpy as np


def zne_weights(orders, target: int = 0) -> np.ndarray:
    values = np.asarray(orders, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("orders must be a one-dimensional sequence of at least two values")
    if len(set(values.tolist())) != values.size:
        raise ValueError("orders must be distinct")
    if not 0 <= target < values.size:
        raise ValueError("target index out of range")
    design = np.vander(values, values.size, increasing=True)
    impulse = np.zeros(values.size)
    impulse[target] = 1.0
    return np.linalg.solve(design.T, impulse)


def zne_variance(base_variance: float, gamma: float, orders) -> float:
    values = np.asarray(orders, dtype=float)
    weights = zne_weights(values)
    factors = 1.0 + gamma * values
    if np.any(factors < 0.0):
        raise ValueError("noise factors must be non-negative")
    return float(base_variance * np.sum(weights ** 2 * factors))


def uniform_allocation(total_shots: int, groups: int) -> list:
    if total_shots < 0:
        raise ValueError("total_shots must be non-negative")
    if groups <= 0:
        raise ValueError("groups must be positive")
    base, remainder = divmod(total_shots, groups)
    return [base + (1 if index < remainder else 0) for index in range(groups)]


def optimal_allocation(total_shots: int, variances, costs) -> list:
    if total_shots < 0:
        raise ValueError("total_shots must be non-negative")
    var = np.asarray(variances, dtype=float)
    cost = np.asarray(costs, dtype=float)
    if var.shape != cost.shape or var.size == 0:
        raise ValueError("variances and costs must have the same non-empty shape")
    if np.any(var < 0.0) or np.any(cost <= 0.0):
        raise ValueError("variances must be non-negative and costs positive")
    weights = np.sqrt(var / cost)
    total_weight = float(np.sum(weights))
    if total_weight <= 0.0:
        return uniform_allocation(total_shots, var.size)
    exact = total_shots * weights / total_weight
    allocation = np.floor(exact).astype(int)
    remaining = total_shots - int(np.sum(allocation))
    if remaining > 0:
        order = np.argsort(-(exact - allocation))[:remaining]
        allocation[order] += 1
    return allocation.tolist()


def mse_mqg(variance: float, bias: float) -> float:
    if variance < 0.0:
        raise ValueError("variance must be non-negative")
    return float(variance + bias ** 2)
