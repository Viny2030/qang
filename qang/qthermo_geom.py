"""qang.qthermo_geom -- thermodynamic length and stability radii in qga.

The Bures/Fubini-Study metric of one qubit at fixed Bloch radius r is

    ds^2 = (pi^2 r^2 / 10^6) (d theta_qga^2 + sin^2(theta) d phi_qga^2),

with theta = 2*pi*theta_qga/1000.  The functions here integrate that metric
and turn the local infidelity bound 1 - F <= delta^T G delta into a qga
radius.  The finite-sample term used by ``stability_radius_qga`` is marked
sin_verificar; the Bures/Fubini-Study inequalities are exact.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

__all__ = [
    "thermodynamic_length_qga",
    "stability_radius_qga",
]


def _path_angles(path) -> tuple:
    points = np.asarray(path, dtype=float)
    if points.ndim == 1:
        if points.size < 2:
            raise ValueError("path must contain at least two points.")
        return points, np.zeros_like(points)
    if points.ndim == 2 and points.shape[1] == 2:
        if points.shape[0] < 2:
            raise ValueError("path must contain at least two points.")
        return points[:, 0], points[:, 1]
    raise ValueError("path must be a sequence of theta_qga values or (theta_qga, phi_qga) pairs.")


def thermodynamic_length_qga(path, r: float) -> dict:
    """Fubini-Study length of a path at fixed Bloch radius r.

    ``path`` is either a sequence of polar angles in qga or a sequence of
    ``(theta_qga, phi_qga)`` pairs.  The path is integrated segment by
    segment with the midpoint value of sin(theta).  Returns the angular
    length in qga and the corresponding lengths in qga and radians:

        angular_length_qga = integral sqrt(d theta_qga^2
                                           + sin^2(theta) d phi_qga^2),
        length_qga = r * angular_length_qga,
        length_rad = (pi r / 1000) * angular_length_qga.

    For a polar path this reduces to length_qga = r |Delta theta_qga| and
    for a fixed-latitude loop to length_qga = pi r sin(theta_rad).
    """
    r = float(r)
    if not 0.0 <= r <= 1.0:
        raise ValueError(f"r must lie in [0, 1], got {r}.")
    theta_qga, phi_qga = _path_angles(path)
    d_theta = np.diff(theta_qga)
    d_phi = np.diff(phi_qga)
    theta_mid_rad = math.pi * (theta_qga[1:] + theta_qga[:-1]) / 1000.0
    segments = np.sqrt(d_theta**2 + np.sin(theta_mid_rad) ** 2 * d_phi**2)
    angular_length_qga = float(np.sum(segments))
    return {
        "angular_length_qga": angular_length_qga,
        "length_qga": r * angular_length_qga,
        "length_rad": math.pi * r * angular_length_qga / 1000.0,
    }


def stability_radius_qga(
    G_qga,
    epsilon: float,
    r2: float,
    qg_s: Optional[float] = None,
    *,
    n: int = 1,
    n_shots: Optional[int] = None,
    observable_norm: Optional[float] = None,
) -> dict:
    """Largest qga perturbation whose infidelity is at most epsilon.

    The local Bures bound is 1 - F <= delta^T G delta.  The worst Euclidean
    direction uses the largest eigenvalue of G, so

        radius_qga = sqrt(epsilon / lambda_max(G)).

    For the polar metric G_theta,theta = pi^2 r^2 / 10^6 this is
    1000/(pi r) sqrt(epsilon).  If ``observable_norm`` is given, the length
    bound is 2 ||O||_inf sqrt(epsilon).

    The optional finite-sample term is an unverified generalization
    estimate, not an exact identity:

        C_qg = sqrt(n qg_S ln 2 / (2 N)),
        gap_bound = 2 ||O||_inf (sqrt(epsilon) + C_qg).

    ``qg_s`` is in bits and is required when ``n_shots`` is given.
    """
    epsilon = float(epsilon)
    if epsilon < 0.0:
        raise ValueError(f"epsilon must be non-negative, got {epsilon}.")
    r2 = float(r2)
    if not 0.0 <= r2 <= 1.0 + 1e-12:
        raise ValueError(f"r2 must lie in [0, 1], got {r2}.")
    matrix = np.atleast_2d(np.asarray(G_qga, dtype=float))
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("G_qga must be a square matrix.")
    matrix = 0.5 * (matrix + matrix.T)
    eigenvalues = np.linalg.eigvalsh(matrix)
    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    if float(eigenvalues[0]) < -1e-12 * scale:
        raise ValueError("G_qga must be positive semidefinite.")
    lambda_max = max(float(eigenvalues[-1]), 0.0)
    radius_qga = math.inf if lambda_max <= 0.0 else math.sqrt(epsilon / lambda_max)

    length_bound = None
    if observable_norm is not None:
        length_bound = 2.0 * abs(float(observable_norm)) * math.sqrt(epsilon)

    generalization_term = None
    gap_bound = None
    if n_shots is not None:
        if n_shots <= 0:
            raise ValueError(f"n_shots must be positive, got {n_shots}.")
        if qg_s is None:
            raise ValueError("qg_s is required when n_shots is given.")
        if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n <= 0:
            raise ValueError(f"n must be a positive integer, got {n}.")
        qg_s = float(qg_s)
        if not 0.0 <= qg_s <= 1.0:
            raise ValueError(f"qg_s must lie in [0, 1], got {qg_s}.")
        generalization_term = math.sqrt(n * qg_s * math.log(2.0) / (2.0 * n_shots))
        if observable_norm is not None:
            gap_bound = 2.0 * abs(float(observable_norm)) * (
                math.sqrt(epsilon) + generalization_term
            )

    return {
        "radius_qga": radius_qga,
        "lambda_max": lambda_max,
        "epsilon": epsilon,
        "length_bound": length_bound,
        "generalization_term": generalization_term,
        "gap_bound": gap_bound,
    }
