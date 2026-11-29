from __future__ import annotations
import math, numpy as np
from .qbayes_noniid import drift_interval_mqg
from .qdualrail import apply_loss, dual_rail_state, readout_sector_filtered, readout_unfiltered
from .polarization import qg_from_counts
from .qestim_nonlinear import entropy_bias_bits
from .statistics import qg_estimate
from .qfalsify import binom_lower, binom_upper

_RAD_PER_QGA = 2.0 * math.pi / 1000.0

def _binom_counts(p: float, n: int, rng: np.random.Generator) -> int:
    return int(rng.binomial(n, np.clip(p, 0.0, 1.0)))

def t01_ramsey_polar_angle_bias(theta_qga: float = 80.0, c: float = 0.85, n_shots: int = 4096, trials: int = 800, seed: int = 173001) -> float:
    rng = np.random.default_rng(seed)
    theta = theta_qga * _RAD_PER_QGA
    p1 = (1.0 - c * math.cos(theta)) / 2.0
    naive_err, aware_err = [], []
    for _ in range(trials):
        k1 = _binom_counts(p1, n_shots, rng)
        qg_naive = float(np.clip(1.0 - 2.0 * k1 / n_shots, -1.0, 1.0))
        qg_aware = float(np.clip(qg_naive / max(c, 1e-9), -1.0, 1.0))
        naive_err.append(abs(math.acos(qg_naive) / _RAD_PER_QGA - theta_qga))
        aware_err.append(abs(math.acos(qg_aware) / _RAD_PER_QGA - theta_qga))
    return float(np.mean(naive_err) - np.mean(aware_err))

def t02_ramsey_polar_angle_mse(theta_qga: float = 80.0, c: float = 0.85, n_shots: int = 4096, trials: int = 800, seed: int = 173002) -> float:
    rng = np.random.default_rng(seed)
    theta = theta_qga * _RAD_PER_QGA
    p1 = (1.0 - c * math.cos(theta)) / 2.0
    naive_err, aware_err = [], []
    for _ in range(trials):
        k1 = _binom_counts(p1, n_shots, rng)
        qg_naive = float(np.clip(1.0 - 2.0 * k1 / n_shots, -1.0, 1.0))
        qg_aware = float(np.clip(qg_naive / max(c, 1e-9), -1.0, 1.0))
        naive_err.append((math.acos(qg_naive) / _RAD_PER_QGA - theta_qga) ** 2)
        aware_err.append((math.acos(qg_aware) / _RAD_PER_QGA - theta_qga) ** 2)
    return float(np.mean(naive_err) / max(np.mean(aware_err), 1e-15))

def t03_noniid_coverage_gain(rho: float = 0.4, n: int = 512, batches: int = 8, drift_per_batch: float = 1.5, sigma_mqg: float = 30.0, trials: int = 400, seed: int = 173003) -> float:
    rng = np.random.default_rng(seed)
    truth = 0.0
    naive_hits, robust_hits = 0, 0
    for _ in range(trials):
        obs = []
        x = rng.normal(0.0, sigma_mqg)
        for b in range(batches):
            for _ in range(n // batches):
                x = rho * x + math.sqrt(max(1 - rho * rho, 0.0)) * rng.normal(0.0, sigma_mqg)
                obs.append(x + b * drift_per_batch)
        mean = float(np.mean(obs))
        naive_hw = 1.96 * sigma_mqg / math.sqrt(n)
        robust_hw = drift_interval_mqg(sigma_mqg, rho, n, drift_per_batch, batches)
        naive_hits += abs(mean - truth) <= naive_hw
        robust_hits += abs(mean - truth) <= robust_hw
    return float(robust_hits / trials - naive_hits / trials)

def t04_nonlinear_entropy_bias_reduction_pp(qg_z: float = 0.7, n_shots: int = 64, trials: int = 800, seed: int = 173004) -> float:
    rng = np.random.default_rng(seed)
    p0 = (1.0 + qg_z) / 2.0
    def H(q):
        pp = (1.0 + np.clip(q, -1, 1)) / 2.0
        pp = np.clip(pp, 1e-12, 1 - 1e-12)
        return float(-(pp * np.log2(pp) + (1 - pp) * np.log2(1 - pp)))
    true_h = H(qg_z)
    raw_biases, cor_biases = [], []
    for _ in range(trials):
        k0 = _binom_counts(p0, n_shots, rng)
        q_hat = 2.0 * k0 / n_shots - 1.0
        raw = H(q_hat)
        corrected = raw - entropy_bias_bits(q_hat, n_shots, acceptance=1.0)
        raw_biases.append(abs(raw - true_h))
        cor_biases.append(abs(corrected - true_h))
    return float(100.0 * (np.mean(raw_biases) - np.mean(cor_biases)))

def t05_audit_fpr_calibration(alpha: float = 0.05, n_shots: int = 4096, trials: int = 4000, seed: int = 173005) -> float:
    rng = np.random.default_rng(seed)
    false_pos = 0
    for _ in range(trials):
        k = _binom_counts(0.5, n_shots, rng)
        p_lo = binom_lower(k, n_shots, 0.5)
        p_hi = binom_upper(k, n_shots, 0.5)
        if p_lo <= alpha / 2.0 or p_hi <= alpha / 2.0:
            false_pos += 1
    return float(false_pos / trials)

def t06_audit_drift_detection_speed(drift_mqg: float = 8.0, sigma_mqg: float = 20.0, n_shots: int = 256, max_batches: int = 40, trials: int = 500, seed: int = 173006) -> float:
    """Speed gain = max_batches - mean detection delay; higher is better."""
    rng = np.random.default_rng(seed)
    delays = []
    threshold = 3.0 * sigma_mqg / math.sqrt(n_shots)
    for _ in range(trials):
        for b in range(1, max_batches + 1):
            mean = b * drift_mqg + rng.normal(0.0, sigma_mqg / math.sqrt(n_shots))
            if abs(mean) > threshold:
                delays.append(b)
                break
        else:
            delays.append(max_batches)
    return float(max_batches - np.mean(delays))

def t07_count_interval_coverage_gain(p0: float = 0.98, n_shots: int = 64, trials: int = 2000, seed: int = 173007) -> float:
    rng = np.random.default_rng(seed)
    wilson_hits, normal_hits = 0, 0
    for _ in range(trials):
        k0 = _binom_counts(p0, n_shots, rng)
        est_w = qg_estimate(k0, n_shots, method="wilson")
        qg_true = 2 * p0 - 1
        if est_w.low <= qg_true <= est_w.high:
            wilson_hits += 1
        ph = k0 / n_shots
        se = math.sqrt(max(ph * (1 - ph) / n_shots, 1e-12))
        lo, hi = 2 * (ph - 1.96 * se) - 1, 2 * (ph + 1.96 * se) - 1
        if lo <= qg_true <= hi:
            normal_hits += 1
    return float((wilson_hits - normal_hits) / trials)

def t08_qgl_effect_estimation_error(p1: float = 0.52, p2: float = 0.50, n_shots: int = 4096, trials: int = 800, seed: int = 173008) -> float:
    rng = np.random.default_rng(seed)
    true = abs(2 * p1 - 1 - (2 * p2 - 1))
    errs = []
    for _ in range(trials):
        k1 = _binom_counts(p1, n_shots, rng)
        k2 = _binom_counts(p2, n_shots, rng)
        q1 = qg_estimate(k1, n_shots, method="wilson").qg_z
        q2 = qg_estimate(k2, n_shots, method="wilson").qg_z
        errs.append(abs(abs(q1 - q2) - true))
    return float(np.mean(errs))

def t09_dualrail_loss_bias_mqg(qg_z: float = 0.2, eta: float = 0.6) -> float:
    rho = dual_rail_state(qg_z)
    lost = apply_loss(rho, eta)
    unfiltered = float(readout_unfiltered(lost))
    filtered, _ = readout_sector_filtered(lost)
    return float(1000.0 * (abs(unfiltered - qg_z) - abs(float(filtered) - qg_z)))

def t10_dualrail_acceptance(eta: float = 0.7) -> float:
    rho = dual_rail_state(0.1)
    lost = apply_loss(rho, eta)
    _, acc = readout_sector_filtered(lost)
    return float(acc)

def t11_polarization_stokes_bias_mqg(qg_z: float = 0.3, depol: float = 0.85, n_photons: int = 4096, trials: int = 400, seed: int = 173011) -> float:
    rng = np.random.default_rng(seed)
    p_h = (1 + depol * qg_z) / 2
    raw_bias, cor_bias = [], []
    for _ in range(trials):
        nH = _binom_counts(p_h, n_photons, rng); nV = n_photons - nH
        nD = _binom_counts(0.5, n_photons, rng); nA = n_photons - nD
        nR = _binom_counts(0.5, n_photons, rng); nL = n_photons - nR
        est = qg_from_counts(nH, nV, nD, nA, nR, nL)
        raw = est["Z"]
        corrected = float(np.clip(raw / max(depol, 1e-9), -1.0, 1.0))
        raw_bias.append(abs(raw - qg_z))
        cor_bias.append(abs(corrected - qg_z))
    return float(1000.0 * (np.mean(raw_bias) - np.mean(cor_bias)))

def t12_polarization_ci_coverage_gain(qg_z: float = 0.95, n_photons: int = 64, trials: int = 2000, seed: int = 173012) -> float:
    rng = np.random.default_rng(seed)
    wilson_hits, normal_hits = 0, 0
    p_h = (1 + qg_z) / 2
    for _ in range(trials):
        k = _binom_counts(p_h, n_photons, rng)
        est = qg_estimate(k, n_photons, method="wilson")
        if est.low <= qg_z <= est.high:
            wilson_hits += 1
        ph = k / n_photons
        se = math.sqrt(max(ph * (1 - ph) / n_photons, 1e-12))
        lo, hi = 2 * (ph - 1.96 * se) - 1, 2 * (ph + 1.96 * se) - 1
        if lo <= qg_z <= hi:
            normal_hits += 1
    return float((wilson_hits - normal_hits) / trials)

FRONT_FUNCS = {
    "T01": t01_ramsey_polar_angle_bias,
    "T02": t02_ramsey_polar_angle_mse,
    "T03": t03_noniid_coverage_gain,
    "T04": t04_nonlinear_entropy_bias_reduction_pp,
    "T05": t05_audit_fpr_calibration,
    "T06": t06_audit_drift_detection_speed,
    "T07": t07_count_interval_coverage_gain,
    "T08": t08_qgl_effect_estimation_error,
    "T09": t09_dualrail_loss_bias_mqg,
    "T10": t10_dualrail_acceptance,
    "T11": t11_polarization_stokes_bias_mqg,
    "T12": t12_polarization_ci_coverage_gain,
}
