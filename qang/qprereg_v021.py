from __future__ import annotations

from typing import Dict


def _p(topic, name, family, metric, null_value, threshold, direction, expected_status, nuance, n_total=65536):
    return {
        "program": "qang-v021",
        "topic": topic,
        "name": name,
        "family": family,
        "metric": metric,
        "null_value": null_value,
        "threshold": threshold,
        "direction": direction,
        "n_total": n_total,
        "n_control": n_total,
        "control_offset_qga": 50,
        "alpha": 0.05,
        "seed": 174000 + int(topic[1:]),
        "expected_status": expected_status,
        "nuance": nuance,
    }


PREDICTIONS: Dict[str, Dict] = {
    "T01": _p("T01", "readout_affine_bias", "qecho", "bias_gain_mqg", 0.0, 5.0, "gain", "exact", "simulation"),
    "T02": _p("T02", "readout_inversion_mse", "qecho", "mse_ratio", 1.0, 1.1, "gain", "exact", "simulation"),
    "T03": _p("T03", "sector_filter_residual", "qecho", "residual_gain_mqg", 0.0, 10.0, "gain", "exact", "simulation"),
    "T04": _p("T04", "drag_free_point_error", "qecho", "bias_gain_mqg", 0.0, 1.0, "gain", "exact", "simulation"),
    "T05": _p("T05", "qber_physical_clip", "qkd", "clip_gain_mqg", 0.0, 0.001, "no_gain", "exact", "simulation"),
    "T06": _p("T06", "key_rate_conservative_alarm", "qkd", "safe_rate", 0.5, 0.9, "gain", "exact", "simulation"),
    "T07": _p("T07", "sifted_bits_ci_coverage", "qkd", "coverage_gain", 0.0, 0.02, "gain", "exact", "simulation"),
    "T08": _p("T08", "intercept_resend_alarm", "qkd", "detection_rate", 0.5, 0.9, "gain", "exact", "simulation"),
    "T09": _p("T09", "certified_min_entropy_gap", "qrng", "gap_bits", 0.0, 0.0001, "gain", "exact", "simulation"),
    "T10": _p("T10", "block_drift_detection", "qrng", "detection_rate", 0.05, 0.1, "gain", "exact", "simulation"),
    "T11": _p("T11", "toeplitz_uniformity", "qrng", "bias_pp", 5.0, 5.0, "no_gain", "exact", "simulation"),
    "T12": _p("T12", "bell_chsh_reporting", "qrng", "abs_error", 0.1, 1e-9, "no_gain", "exact", "simulation"),
}


def topics() -> tuple:
    return tuple(PREDICTIONS)


def prediction(topic: str) -> Dict:
    return dict(PREDICTIONS[topic.upper()])


def all_predictions() -> Dict[str, Dict]:
    return {key: dict(value) for key, value in PREDICTIONS.items()}
