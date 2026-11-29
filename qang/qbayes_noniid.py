from __future__ import annotations

import math
from statistics import NormalDist


def ar1_effective_n(rho: float, n: int) -> float:
    if n <= 0:
        raise ValueError("n must be positive")
    if not -1.0 < rho < 1.0:
        raise ValueError("rho must lie in (-1, 1)")
    correlation_sum = sum((1.0 - k / n) * rho ** k for k in range(1, n))
    factor = 1.0 + 2.0 * correlation_sum
    if factor <= 0.0:
        raise ValueError("the AR(1) variance factor must be positive")
    return n / factor


def drift_bias_mqg(drift_per_batch: float, batches: int) -> float:
    if batches <= 0:
        raise ValueError("batches must be positive")
    return float(drift_per_batch) * (batches - 1) / 2.0


def coverage_halfwidth_mqg(sigma_mqg: float, n: int, alpha: float = 0.05) -> float:
    if sigma_mqg < 0.0:
        raise ValueError("sigma_mqg must be non-negative")
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    return float(z * sigma_mqg / math.sqrt(n))


def drift_interval_mqg(
    sigma_mqg: float,
    rho: float,
    n: int,
    drift_per_batch: float,
    batches: int,
    alpha: float = 0.05,
) -> float:
    n_eff = ar1_effective_n(rho, n)
    return coverage_halfwidth_mqg(sigma_mqg, int(round(n_eff)), alpha) + abs(
        drift_bias_mqg(drift_per_batch, batches)
    )


def hierarchical_filter(
    observations,
    drift_mqg: float,
    switch_rate: float,
    process_sigma_mqg: float,
    observation_sigma_mqg: float,
    initial_mean_mqg: float = 0.0,
    initial_variance: float = 1.0,
):
    if switch_rate < 0.0:
        raise ValueError("switch_rate must be non-negative")
    if process_sigma_mqg < 0.0 or observation_sigma_mqg <= 0.0:
        raise ValueError("process sigma must be non-negative and observation sigma positive")
    if initial_variance <= 0.0:
        raise ValueError("initial_variance must be positive")
    states = (-1.0, 1.0)
    p_same = math.exp(-switch_rate)
    means = {state: float(initial_mean_mqg) for state in states}
    variances = {state: float(initial_variance) for state in states}
    weights = {state: 0.5 for state in states}
    filtered_means = []
    filtered_variances = []
    state_probabilities = []
    for value in observations:
        y = float(value)
        log_weights = {}
        predicted_means = {}
        predicted_variances = {}
        noise_variances = {}
        priors = {state: weights[state] * p_same + weights[-state] * (1.0 - p_same) for state in states}
        for state in states:
            prior = priors[state]
            predicted_means[state] = means[state] + drift_mqg * state
            predicted_variances[state] = variances[state] + process_sigma_mqg ** 2
            noise_variances[state] = predicted_variances[state] + observation_sigma_mqg ** 2
            loglik = -0.5 * ((y - predicted_means[state]) ** 2 / noise_variances[state]) - 0.5 * math.log(
                2.0 * math.pi * noise_variances[state]
            )
            log_weights[state] = math.log(prior) + loglik
        peak = max(log_weights.values())
        norms = {state: math.exp(log_weights[state] - peak) for state in states}
        total = sum(norms.values())
        if total <= 0.0:
            raise ValueError("degenerate observation likelihood")
        for state in states:
            gain = predicted_variances[state] / noise_variances[state]
            weight = norms[state] / total
            means[state] = predicted_means[state] + gain * (y - predicted_means[state])
            variances[state] = predicted_variances[state] * (1.0 - gain)
            weights[state] = weight
        mean = sum(weights[state] * means[state] for state in states)
        variance = sum(
            weights[state] * (variances[state] + (means[state] - mean) ** 2) for state in states
        )
        filtered_means.append(mean)
        filtered_variances.append(variance)
        state_probabilities.append(weights[1.0])
    return filtered_means, filtered_variances, state_probabilities


def posterior_interval_mqg(mean_mqg: float, variance_mqg2: float, alpha: float = 0.05) -> float:
    if variance_mqg2 < 0.0:
        raise ValueError("variance_mqg2 must be non-negative")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    return float(z * math.sqrt(variance_mqg2))


def coverage_rate(estimates, halfwidths, truths) -> float:
    if not len(estimates) == len(halfwidths) == len(truths):
        raise ValueError("estimates, halfwidths and truths must have the same length")
    if not estimates:
        raise ValueError("at least one observation is required")
    hits = sum(
        1 for estimate, halfwidth, truth in zip(estimates, halfwidths, truths) if abs(estimate - truth) <= halfwidth
    )
    return hits / len(estimates)
