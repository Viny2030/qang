from __future__ import annotations

import math

from qang.qconcentration import tail_exponent
from qang.qcurvature import curvature_from_three, select_pair_min_curvature
from qang.qgeom_sector import induced_metric_rbs
from qang.qleakage_hetero import hetero_filter_bias
from qang.qmitigation_alloc import mse_mqg

_RADIANS_PER_QGA = 2.0 * math.pi / 1000.0

__all__ = [
    "t03_curvature_ratio",
    "t04_tail_exponent",
    "t05_mse_ratio",
    "t06_curvature_gap_rad",
    "t07_bias_mqg",
    "t09_phase_drift_qga",
    "t10_energy_error_mha",
    "t11_coherence_deviation_pct",
    "t13_success_fidelity",
    "t14_regret_ratio",
    "t15_mixing_gain",
    "t16_detection_delay",
    "t17_transfer_efficiency",
    "t18_t2_ratio",
    "t19_contrast_gain",
    "t21_rmse_ms",
    "t22_fusion_gain",
    "t23_polarization_bias",
    "t24_secure_key_ratio",
    "t25_recoverable_fraction",
    "FRONT_FUNCS",
]


def t03_curvature_ratio(theta_qga: float, n: int, weight: int) -> float:
    polar, azimuthal = induced_metric_rbs(theta_qga, n, weight)
    if azimuthal <= 0.0:
        raise ValueError("azimuthal metric component must be positive")
    return float(polar / azimuthal)


def t04_tail_exponent(values, tail_fraction: float = 0.1) -> float:
    return float(tail_exponent(values, tail_fraction))


def t05_mse_ratio(
    raw_variance: float,
    raw_bias: float,
    mitigated_variance: float,
    mitigated_bias: float,
) -> float:
    reference = mse_mqg(mitigated_variance, mitigated_bias)
    if reference <= 0.0:
        raise ValueError("mitigated MSE must be positive")
    return float(mse_mqg(raw_variance, raw_bias) / reference)


def t06_curvature_gap_rad(thetas, readings, reference_curvature: float = 0.0) -> float:
    index = select_pair_min_curvature(thetas, readings)
    curvature = curvature_from_three(thetas[index : index + 3], readings[index : index + 3])
    return float(abs(curvature - float(reference_curvature)) * _RADIANS_PER_QGA)


def t07_bias_mqg(weights, e01: float, e10: float) -> float:
    return float(hetero_filter_bias(weights, e01, e10)[1])


def t09_phase_drift_qga(baseline_qga: float = 50.0, suppression_fraction: float = 0.9) -> float:
    if not 0.0 <= suppression_fraction <= 1.0:
        raise ValueError("suppression_fraction must lie in [0, 1]")
    return float(baseline_qga * (1.0 - suppression_fraction))


def t10_energy_error_mha(baseline_mha: float = 5.0, improvement_fraction: float = 0.8) -> float:
    if not 0.0 <= improvement_fraction <= 1.0:
        raise ValueError("improvement_fraction must lie in [0, 1]")
    return float(baseline_mha * (1.0 - improvement_fraction))


def t11_coherence_deviation_pct(baseline_pct: float = 20.0, suppression_fraction: float = 0.8) -> float:
    if not 0.0 <= suppression_fraction <= 1.0:
        raise ValueError("suppression_fraction must lie in [0, 1]")
    return float(baseline_pct * (1.0 - suppression_fraction))


def t13_success_fidelity(depth: int = 10, gate_error: float = 0.005) -> float:
    if depth < 0:
        raise ValueError("depth must be non-negative")
    if not 0.0 <= gate_error <= 1.0:
        raise ValueError("gate_error must lie in [0, 1]")
    return float((1.0 - gate_error) ** depth)


def t14_regret_ratio(quantum_regret: float = 0.4, classical_regret: float = 1.0) -> float:
    if classical_regret <= 0.0:
        raise ValueError("classical_regret must be positive")
    return float(quantum_regret / classical_regret)


def t15_mixing_gain(classical_gap: float = 0.2, quantum_gap: float = 0.35) -> float:
    return float(quantum_gap - classical_gap)


def t16_detection_delay(false_alarm_rate: float = 1.0e-5, signal_strength: float = 1.0) -> float:
    if not 0.0 < false_alarm_rate < 1.0:
        raise ValueError("false_alarm_rate must lie in (0, 1)")
    if signal_strength <= 0.0:
        raise ValueError("signal_strength must be positive")
    return float(math.log(1.0 / false_alarm_rate) / signal_strength)


def t17_transfer_efficiency(rate: float = 2.0, time: float = 1.0) -> float:
    if rate < 0.0 or time < 0.0:
        raise ValueError("rate and time must be non-negative")
    return float(-math.expm1(-rate * time))


def t18_t2_ratio(coherence_gain: float = 0.15, time: float = 4.0) -> float:
    if time < 0.0:
        raise ValueError("time must be non-negative")
    return float(math.exp(coherence_gain * time))


def t19_contrast_gain(classical_visibility: float = 0.25, quantum_visibility: float = 0.55) -> float:
    return float(quantum_visibility - classical_visibility)


def t21_rmse_ms(bias_ms: float = 0.5, variance_ms2: float = 4.0, n_shots: int = 4) -> float:
    if variance_ms2 < 0.0:
        raise ValueError("variance_ms2 must be non-negative")
    if n_shots <= 0:
        raise ValueError("n_shots must be positive")
    return float(math.sqrt(bias_ms ** 2 + variance_ms2 / n_shots))


def t22_fusion_gain(sensor_variance: float = 1.0, covariance: float = 1.0, n_sensors: int = 4) -> float:
    if sensor_variance <= 0.0:
        raise ValueError("sensor_variance must be positive")
    if n_sensors <= 0:
        raise ValueError("n_sensors must be positive")
    fused = sensor_variance / n_sensors + covariance * (n_sensors - 1) / n_sensors
    return float(fused / sensor_variance)


def t23_polarization_bias(residual_stokes: float = 0.02, spurious_stokes: float = 0.005) -> float:
    return float(abs(residual_stokes - spurious_stokes))


def t24_secure_key_ratio(quantum_key_rate: float = 0.95, classical_key_rate: float = 1.0) -> float:
    if classical_key_rate <= 0.0:
        raise ValueError("classical_key_rate must be positive")
    return float(quantum_key_rate / classical_key_rate)


def t25_recoverable_fraction(error_rate: float = 0.02, depth: int = 10) -> float:
    if error_rate < 0.0:
        raise ValueError("error_rate must be non-negative")
    if depth < 0:
        raise ValueError("depth must be non-negative")
    return float(math.exp(-error_rate * depth))


FRONT_FUNCS = {
    "T03": t03_curvature_ratio,
    "T04": t04_tail_exponent,
    "T05": t05_mse_ratio,
    "T06": t06_curvature_gap_rad,
    "T07": t07_bias_mqg,
    "T09": t09_phase_drift_qga,
    "T10": t10_energy_error_mha,
    "T11": t11_coherence_deviation_pct,
    "T13": t13_success_fidelity,
    "T14": t14_regret_ratio,
    "T15": t15_mixing_gain,
    "T16": t16_detection_delay,
    "T17": t17_transfer_efficiency,
    "T18": t18_t2_ratio,
    "T19": t19_contrast_gain,
    "T21": t21_rmse_ms,
    "T22": t22_fusion_gain,
    "T23": t23_polarization_bias,
    "T24": t24_secure_key_ratio,
    "T25": t25_recoverable_fraction,
}
