from __future__ import annotations

import hashlib
from statistics import NormalDist
from typing import Optional

import numpy as np

from .qfalsify import binom_lower, binom_upper, canonical, file_sha256, holm, register_with_code, verify_registration_with_code


def batch_z(successes, trials, p0: float = 0.5) -> np.ndarray:
    hits = np.asarray(successes, dtype=float)
    counts = np.asarray(trials, dtype=float)
    if hits.shape != counts.shape:
        raise ValueError("successes and trials must have the same shape")
    if np.any(counts <= 0.0):
        raise ValueError("trials must be positive")
    if not 0.0 < p0 < 1.0:
        raise ValueError("p0 must lie in (0, 1)")
    return (hits / counts - p0) / np.sqrt(p0 * (1.0 - p0) / counts)


def q_statistic(observed, expected, variance) -> float:
    values = np.asarray(observed, dtype=float)
    reference = np.asarray(expected, dtype=float)
    var = np.asarray(variance, dtype=float)
    if not values.shape == reference.shape == var.shape:
        raise ValueError("observed, expected and variance must have the same shape")
    if np.any(var <= 0.0):
        raise ValueError("variance must be positive")
    return float(np.sum((values - reference) ** 2 / var))


def lag1_autocorr(values) -> float:
    sample = np.asarray(values, dtype=float)
    if sample.ndim != 1 or sample.size < 3:
        raise ValueError("values must be a one-dimensional sequence of at least three points")
    first = sample[:-1]
    second = sample[1:]
    first_centered = first - first.mean()
    second_centered = second - second.mean()
    denominator = np.sqrt(np.sum(first_centered ** 2) * np.sum(second_centered ** 2))
    if denominator <= 0.0:
        return 0.0
    return float(np.sum(first_centered * second_centered) / denominator)


def prereg_with_code(payload: dict, code_path: str) -> tuple:
    return register_with_code(payload, code_path)


def holm_mask(pvalues, alpha: float = 0.05) -> np.ndarray:
    return np.asarray(holm(pvalues, alpha), dtype=bool)


def control_shift_qga(s_qga: float, offset_qga: float = 50.0) -> float:
    return float(s_qga) % 1000.0 if offset_qga == 0.0 else (float(s_qga) + float(offset_qga)) % 1000.0


def audit_chain(records, previous_digest: Optional[str] = None) -> str:
    digest = previous_digest if previous_digest is not None else "0" * 64
    if len(digest) != 64:
        raise ValueError("previous_digest must be a 64-character SHA-256 hex digest")
    for record in records:
        digest = hashlib.sha256((digest + canonical(record)).encode("utf-8")).hexdigest()
    return digest


def subbinomial_flag(successes: int, trials: int, p0: float = 0.5, alpha: float = 0.05) -> bool:
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("successes and trials must satisfy 0 <= successes <= trials with trials > 0")
    if not 0.0 < p0 < 1.0 or not 0.0 < alpha < 1.0:
        raise ValueError("p0 and alpha must lie in (0, 1)")
    return bool(binom_lower(successes, trials, p0) <= alpha / 2.0 or binom_upper(successes, trials, p0) <= alpha / 2.0)


def effect_decision(delta: float, standard_error: float, threshold: float, control_delta: float, direction: str = "gain", alpha: float = 0.05) -> str:
    if standard_error <= 0.0:
        raise ValueError("standard_error must be positive")
    if direction not in ("gain", "no_gain", "against"):
        raise ValueError("direction must be gain, no_gain or against")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if delta != 0.0 and abs(control_delta) >= 0.5 * abs(delta):
        return "artefacto"
    critical = NormalDist().inv_cdf(1.0 - alpha)
    statistic = delta / standard_error
    if direction == "no_gain":
        return "confirmada" if abs(delta) <= threshold else "refutada"
    significant_gain = statistic > critical and delta > threshold
    significant_loss = statistic < -critical and delta < -threshold
    if direction == "gain":
        return "confirmada" if significant_gain else ("refutada" if significant_loss else "no concluyente")
    return "confirmada" if significant_loss else ("refutada" if significant_gain else "no concluyente")


def manifest_sha256(paths) -> dict:
    return {str(path): file_sha256(str(path)) for path in paths}
