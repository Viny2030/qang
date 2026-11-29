from __future__ import annotations

import math

from .qestim_nonlinear import binary_entropy


def layer_coefficients(tau: float, omega0: float, depolarization: float = 0.0):
    if tau < 0.0:
        raise ValueError("tau must be non-negative")
    if not 0.0 <= omega0 <= 1.0 or not 0.0 <= depolarization <= 1.0:
        raise ValueError("omega0 and depolarization must lie in [0, 1]")
    absorption = math.exp(-tau * (1.0 - omega0))
    scattered = (1.0 - absorption) * omega0 * (1.0 - depolarization)
    return absorption + 0.5 * scattered, 0.5 * scattered


def two_stream_scalar(up: float, down: float, tau: float, omega0: float, depolarization: float = 0.0):
    a, b = layer_coefficients(tau, omega0, depolarization)
    return a * up + b * down, b * up + a * down


def affine_bloch_channel(tau: float, omega0: float, depolarization: float = 0.0):
    a, b = layer_coefficients(tau, omega0, depolarization)
    return ((a + b, 0.0), (0.0, a - b)), (0.0, 0.0)


def apply_affine(channel, total: float, polarization: float):
    matrix, offset = channel
    return (
        matrix[0][0] * total + matrix[0][1] * polarization + offset[0],
        matrix[1][0] * total + matrix[1][1] * polarization + offset[1],
    )


def qg_z_from_intensities(up: float, down: float) -> float:
    total = up + down
    if total <= 0.0:
        raise ValueError("total intensity must be positive")
    return (up - down) / total


def entropy_reduction(up: float, down: float, tau: float, omega0: float, depolarization: float = 0.0) -> float:
    before = binary_entropy(0.5 * (1.0 + qg_z_from_intensities(up, down)))
    after_up, after_down = two_stream_scalar(up, down, tau, omega0, depolarization)
    after = binary_entropy(0.5 * (1.0 + qg_z_from_intensities(after_up, after_down)))
    return before - after


def affine_gap(up: float, down: float, tau: float, omega0: float, depolarization: float = 0.0) -> float:
    scalar_up, scalar_down = two_stream_scalar(up, down, tau, omega0, depolarization)
    channel = affine_bloch_channel(tau, omega0, depolarization)
    affine_up, affine_down = apply_affine(channel, up + down, up - down)
    reconstructed_up = 0.5 * (affine_up + affine_down)
    reconstructed_down = 0.5 * (affine_up - affine_down)
    return max(
        abs(scalar_up - reconstructed_up),
        abs(scalar_down - reconstructed_down),
        abs(
            entropy_reduction(up, down, tau, omega0, depolarization)
            - (
                binary_entropy(0.5 * (1.0 + qg_z_from_intensities(up, down)))
                - binary_entropy(0.5 * (1.0 + qg_z_from_intensities(reconstructed_up, reconstructed_down)))
            )
        ),
    )
