from __future__ import annotations

import math

import numpy as np


def curvature_from_three(theta, readings) -> float:
    angles = np.asarray(theta, dtype=float)
    values = np.asarray(readings, dtype=float)
    if angles.shape != (3,) or values.shape != (3,):
        raise ValueError("theta and readings must contain exactly three values")
    first = (values[1] - values[0]) / (angles[1] - angles[0])
    second = (values[2] - values[1]) / (angles[2] - angles[1])
    return float(2.0 * (second - first) / (angles[2] - angles[0]))


def pulse_curvature_mqg(theta1: float, theta2: float, theta3: float, m1: float, m2: float, m3: float) -> float:
    return curvature_from_three([theta1, theta2, theta3], [m1, m2, m3])


def branch_sign_step(q: float, sign: int, delta_q: float) -> tuple:
    if sign not in (-1, 1):
        raise ValueError("sign must be -1 or 1")
    value = float(q) + float(delta_q)
    if value > 1.0:
        value = 2.0 - value
        sign = -sign
    elif value < -1.0:
        value = -2.0 - value
        sign = -sign
    return float(max(-1.0, min(1.0, value))), sign


def condition_number(fisher) -> float:
    matrix = np.atleast_2d(np.asarray(fisher, dtype=float))
    eigenvalues = np.linalg.eigvalsh(matrix)
    if eigenvalues[0] <= 0.0:
        return math.inf
    return float(eigenvalues[-1] / eigenvalues[0])


def select_pair_min_curvature(thetas, readings) -> int:
    angles = np.asarray(thetas, dtype=float)
    values = np.asarray(readings, dtype=float)
    if angles.ndim != 1 or values.shape != angles.shape or angles.size < 3:
        raise ValueError("thetas and readings must be equal-length sequences of at least three values")
    curvatures = [
        abs(curvature_from_three(angles[i : i + 3], values[i : i + 3]))
        for i in range(angles.size - 2)
    ]
    return int(np.argmin(curvatures))
