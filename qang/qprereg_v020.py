from __future__ import annotations

from typing import Dict


def _p(topic, name, family, metric, null_value, threshold, direction, expected_status, nuance, n_total=65536):
    return {
        "program": "qang-v020",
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
        "seed": 173000 + int(topic[1:]),
        "expected_status": expected_status,
        "nuance": nuance,
    }


PREDICTIONS: Dict[str, Dict] = {
    "T01": _p("T01", "ramsey_polar_angle_bias", "qmetro", "mae_gain_qga", 0.0, 5.0, "gain", "exact", "simulation"),
    "T02": _p("T02", "ramsey_polar_angle_mse", "qmetro", "mse_ratio", 1.0, 2.0, "gain", "exact", "simulation"),
    "T03": _p("T03", "noniid_coverage", "qbayes_noniid", "coverage_gain", 0.0, 0.03, "gain", "exact", "simulation"),
    "T04": _p("T04", "nonlinear_entropy_bias", "qestim_nonlinear", "bias_reduction_pp", 0.0, 0.005, "gain", "exact", "simulation"),
    "T05": _p("T05", "audit_fpr_calibration", "qaudit", "false_positive_rate", 0.05, 0.06, "no_gain", "exact", "simulation"),
    "T06": _p("T06", "audit_drift_detection_speed", "qaudit", "speed_gain_batches", 0.0, 30.0, "gain", "exact", "simulation"),
    "T07": _p("T07", "count_interval_coverage", "statistics", "coverage_gain", 0.0, 0.02, "gain", "exact", "simulation"),
    "T08": _p("T08", "qgl_effect_estimation_error", "statistics", "mae_qg", 0.05, 0.02, "no_gain", "exact", "simulation"),
    "T09": _p("T09", "dualrail_loss_bias", "qdualrail", "bias_gain_mqg", 0.0, 50.0, "gain", "exact", "simulation"),
    "T10": _p("T10", "dualrail_acceptance", "qdualrail", "acceptance_rate", 0.5, 0.6, "gain", "exact", "simulation"),
    "T11": _p("T11", "polarization_stokes_bias", "polarization", "bias_gain_mqg", 0.0, 5.0, "gain", "exact", "simulation"),
    "T12": _p("T12", "polarization_ci_coverage", "statistics", "coverage_gain", 0.0, 0.02, "gain", "exact", "simulation"),
}


def topics() -> tuple:
    return tuple(PREDICTIONS)


def prediction(topic: str) -> Dict:
    return dict(PREDICTIONS[topic.upper()])


def all_predictions() -> Dict[str, Dict]:
    return {key: dict(value) for key, value in PREDICTIONS.items()}
