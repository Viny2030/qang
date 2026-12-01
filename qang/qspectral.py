from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .formulation import qft_matrix


def walsh_matrix(n: int) -> np.ndarray:
    if n < 1:
        raise ValueError("n must be positive")
    size = 2**n
    index = np.arange(size, dtype=np.int64)
    bits = ((index[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.int8)
    parity = np.bitwise_xor.reduce(bits[:, None, :] & bits[None, :, :], axis=2)
    return np.where(parity == 0, 1.0, -1.0)


def walsh_moments(p: Sequence[float], n: int) -> np.ndarray:
    probabilities = np.asarray(p, dtype=float)
    if probabilities.shape != (2**n,):
        raise ValueError("p must have length 2**n")
    return walsh_matrix(n) @ probabilities


def truncate_k_local(p: Sequence[float], n: int, k: int) -> np.ndarray:
    probabilities = np.asarray(p, dtype=float)
    if probabilities.shape != (2**n,):
        raise ValueError("p must have length 2**n")
    if k < 0 or k > n:
        raise ValueError("k must satisfy 0 <= k <= n")
    moments = walsh_moments(probabilities, n)
    index = np.arange(2**n, dtype=np.int64)
    weight = np.array([int(bin(i).count("1")) for i in index], dtype=int)
    moments[weight > k] = 0.0
    return walsh_matrix(n).T @ moments / 2**n


def spectral_mask(n: int, keep: int) -> np.ndarray:
    size = 2**n
    if keep < 1 or keep > size:
        raise ValueError("keep must satisfy 1 <= keep <= 2**n")
    mask = np.zeros(size, dtype=float)
    mask[:keep] = 1.0
    return mask


def mask_spectrum(amplitudes: Sequence[complex], n: int, keep: int) -> np.ndarray:
    values = np.asarray(amplitudes, dtype=complex)
    if values.shape != (2**n,):
        raise ValueError("amplitudes must have length 2**n")
    matrix = qft_matrix(n)
    coefficients = matrix @ values
    coefficients *= spectral_mask(n, keep)
    return matrix.conj().T @ coefficients


def tv_distance(p: Sequence[float], q: Sequence[float]) -> float:
    first = np.asarray(p, dtype=float)
    second = np.asarray(q, dtype=float)
    if first.shape != second.shape:
        raise ValueError("distributions must have the same shape")
    return float(0.5 * np.abs(first - second).sum())


def retained_count(n: int, k: int) -> int:
    if k < 0 or k > n:
        raise ValueError("k must satisfy 0 <= k <= n")
    return sum(math.comb(n, w) for w in range(k + 1))


def fourier_cosine_features(x: Sequence[float], cutoff: int) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    columns = [np.ones_like(values)]
    for order in range(1, cutoff + 1):
        columns.append(np.cos(order * np.pi * values))
    return np.column_stack(columns)


def chebyshev_features(x: Sequence[float], degree: int) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    if degree < 0:
        raise ValueError("degree must be non-negative")
    return np.polynomial.chebyshev.chebvander(values, degree)


def fit_linear(features: np.ndarray, target: Sequence[float]) -> tuple[np.ndarray, float]:
    matrix = np.asarray(features, dtype=float)
    response = np.asarray(target, dtype=float)
    coefficients, _, _, _ = np.linalg.lstsq(matrix, response, rcond=None)
    residuals = response - matrix @ coefficients
    return coefficients, float(np.mean(residuals**2))


def readout_matrix(e01: float, e10: float) -> np.ndarray:
    if not 0.0 <= e01 < 1.0 or not 0.0 <= e10 < 1.0:
        raise ValueError("readout errors must lie in [0, 1)")
    return np.array([[1.0 - e01, e10], [e01, 1.0 - e10]], dtype=float)


def tensor_readout_matrix(n: int, e01: float, e10: float) -> np.ndarray:
    single = readout_matrix(e01, e10)
    matrix = np.array([[1.0]], dtype=float)
    for _ in range(n):
        matrix = np.kron(matrix, single)
    return matrix


def bandlimited_distribution(n: int, seed: int) -> np.ndarray:
    size = 2**n
    generator = np.random.default_rng(seed)
    spectrum = np.zeros(size, dtype=complex)
    for index in range(min(4, size)):
        phase = generator.uniform(0.0, 2.0 * np.pi)
        spectrum[index] = np.exp(-index / 4.0 + 1j * phase)
    amplitudes = qft_matrix(n).conj().T @ spectrum
    amplitudes /= np.linalg.norm(amplitudes)
    probabilities = np.abs(amplitudes) ** 2
    return probabilities / probabilities.sum()
