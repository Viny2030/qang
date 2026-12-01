from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from . import qprereg_v023, qspectral
from .qconcentration import moment_ratio, tail_exponent
from .qecho import mse_raw_vs_inverted


def _decision(value: float, threshold: float) -> str:
    return "confirmada" if value > threshold else "refutada"


def _f01() -> Dict:
    payload = qprereg_v023.prediction("F01")
    n = 4
    k = 1
    keep = qspectral.retained_count(n, k)
    gains = []
    with_values = []
    without_values = []
    for offset in range(int(payload["n_total"])):
        p = qspectral.bandlimited_distribution(n, int(payload["seed"]) + offset)
        truncated = qspectral.truncate_k_local(p, n, k)
        amplitudes = qspectral.mask_spectrum(np.sqrt(p), n, keep)
        masked = np.abs(amplitudes) ** 2
        masked /= masked.sum()
        sin_tv = qspectral.tv_distance(truncated, p)
        con_tv = qspectral.tv_distance(masked, p)
        gains.append(sin_tv - con_tv)
        with_values.append(con_tv)
        without_values.append(sin_tv)
    value = float(np.mean(gains))
    standard_error = float(np.std(gains, ddof=1) / np.sqrt(len(gains)))
    control_n = 2
    control_keep = qspectral.retained_count(control_n, 1)
    control_gains = []
    for offset in range(int(payload["n_total"])):
        p = qspectral.bandlimited_distribution(control_n, int(payload["seed"]) + offset)
        truncated = qspectral.truncate_k_local(p, control_n, 1)
        amplitudes = qspectral.mask_spectrum(np.sqrt(p), control_n, control_keep)
        masked = np.abs(amplitudes) ** 2
        masked /= masked.sum()
        control_gains.append(
            qspectral.tv_distance(truncated, p) - qspectral.tv_distance(masked, p)
        )
    return {
        "topic": "F01",
        "with_qang": float(np.mean(with_values)),
        "without_qang": float(np.mean(without_values)),
        "value": value,
        "delta": float(value - payload["null"]),
        "null": float(payload["null"]),
        "threshold": float(payload["threshold"]),
        "decision": _decision(value, float(payload["threshold"])),
        "standard_error": standard_error,
        "retained": keep,
        "ablation": {
            "coordinate_qg": float(np.mean(without_values)),
            "cost_filter": value,
            "model": float(np.mean(control_gains)),
        },
    }


def _encoding_gain(omega: int, count: int) -> tuple[float, np.ndarray, np.ndarray]:
    x = np.linspace(-1.0, 1.0, count)
    target = np.cos(omega * np.pi * x)
    fourier = qspectral.fourier_cosine_features(x, 8)
    qang = qspectral.chebyshev_features(x, 8)
    fourier_coefficients, mse_fourier = qspectral.fit_linear(fourier, target)
    qang_coefficients, mse_qg = qspectral.fit_linear(qang, target)
    return float(mse_qg - mse_fourier), qang_coefficients, np.asarray(x)


def _f02() -> Dict:
    payload = qprereg_v023.prediction("F02")
    count = int(payload["n_total"])
    value, coefficients, x = _encoding_gain(8, count)
    generator = np.random.default_rng(int(payload["seed"]))
    bootstrap = []
    for _ in range(400):
        sample = generator.integers(0, count, count)
        xs = x[sample]
        target = np.cos(8 * np.pi * xs)
        fourier = qspectral.fourier_cosine_features(xs, 8)
        qang = qspectral.chebyshev_features(xs, 8)
        _, mse_fourier = qspectral.fit_linear(fourier, target)
        _, mse_qg = qspectral.fit_linear(qang, target)
        bootstrap.append(mse_qg - mse_fourier)
    standard_error = float(np.std(bootstrap, ddof=1))
    control, _, _ = _encoding_gain(2, count)
    return {
        "topic": "F02",
        "with_qang": float(value + qspectral.fit_linear(
            qspectral.fourier_cosine_features(x, 8), np.cos(8 * np.pi * x)
        )[1]),
        "without_qang": float(qspectral.fit_linear(
            qspectral.fourier_cosine_features(x, 8), np.cos(8 * np.pi * x)
        )[1]),
        "value": value,
        "delta": float(value - payload["null"]),
        "null": float(payload["null"]),
        "threshold": float(payload["threshold"]),
        "decision": _decision(value, float(payload["threshold"])),
        "standard_error": standard_error,
        "crossover_low": float(control),
        "ablation": {
            "coordinate_qg": float(moment_ratio(coefficients, 4.0)),
            "cost_filter": float(tail_exponent(coefficients, 0.1)),
            "model": float(control),
        },
    }


def _f03() -> Dict:
    payload = qprereg_v023.prediction("F03")
    n = 4
    k = 1
    marginals = np.array([0.2, 0.55, 0.5, 0.5], dtype=float)
    fields = np.log(marginals / (1.0 - marginals))
    logits = np.empty(2**n, dtype=float)
    for index in range(2**n):
        bits = np.array([(index >> (n - 1 - qubit)) & 1 for qubit in range(n)], dtype=float)
        logits[index] = fields @ bits
    target = np.exp(logits)
    target /= target.sum()
    matrix = qspectral.tensor_readout_matrix(n, 0.03, 0.01)
    observed = matrix @ target
    inverted = np.linalg.solve(matrix, observed)
    raw_reconstructed = qspectral.truncate_k_local(observed, n, k)
    inverted_reconstructed = qspectral.truncate_k_local(inverted, n, k)
    tv_raw = qspectral.tv_distance(raw_reconstructed, target)
    tv_inverted = qspectral.tv_distance(inverted_reconstructed, target)
    p0 = float(target[: 2 ** (n - 1)].sum())
    m = 1000.0 * (2.0 * p0 - 1.0)
    mse_raw, mse_inverted, bias, sigma = mse_raw_vs_inverted(m, 0.03, 0.01, 4096, 65536)
    value = float(mse_raw - mse_inverted)
    symmetric = mse_raw_vs_inverted(m, 0.03, 0.03, 4096, 65536)
    symmetric_value = float(symmetric[0] - symmetric[1])
    return {
        "topic": "F03",
        "with_qang": float(mse_inverted),
        "without_qang": float(mse_raw),
        "value": value,
        "delta": float(value - payload["null"]),
        "null": float(payload["null"]),
        "threshold": float(payload["threshold"]),
        "decision": _decision(value, float(payload["threshold"])),
        "standard_error": float(np.sqrt(mse_inverted)),
        "tv_gain": float(tv_raw - tv_inverted),
        "bias": float(bias),
        "sigma": float(sigma),
        "ablation": {
            "coordinate_qg": float(m),
            "cost_filter": float(tv_raw - tv_inverted),
            "model": symmetric_value,
        },
    }


FRONT_FUNCS: Dict[str, Callable[[], Dict]] = {
    "F01": _f01,
    "F02": _f02,
    "F03": _f03,
}
