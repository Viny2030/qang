from __future__ import annotations

from typing import Dict


def _p(topic, name, family, metric, null, threshold, direction, expected_status, nuance, n_total=65536):
    return {
        "program": "qang-v022",
        "topic": topic,
        "name": name,
        "family": family,
        "metric": metric,
        "null": null,
        "null_value": null,
        "threshold": threshold,
        "direction": direction,
        "n_total": n_total,
        "n_control": n_total,
        "control_offset_qga": 50,
        "alpha": 0.05,
        "seed": 175000 + int(topic[1:]),
        "expected_status": expected_status,
        "nuance": nuance,
    }


PREDICTIONS: Dict[str, Dict] = {
    "T01": _p("T01", "chemistry_fisher_qg_gain", "fisher+qchem", "fisher_ratio_qg_over_theta", 1.0, 1.25, "gain", "exact", "simulation"),
    "T02": _p("T02", "chemistry_vqe_t1_bias", "qchem", "bias_gain_ha", 0.0, 0.0016, "gain", "exact", "simulation"),
    "T03": _p("T03", "kernel_gram_repair", "kernels", "gram_error_gain", 0.0, 0.01, "gain", "exact", "simulation"),
    "T04": _p("T04", "barren_plateau_variance_ratio", "qconcentration+qml", "variance_ratio_qg_vs_global", 1.0, 20.0, "gain", "exact", "simulation"),
}


def topics() -> tuple:
    return tuple(PREDICTIONS)


def prediction(topic: str) -> Dict:
    return dict(PREDICTIONS[topic.upper()])


def all_predictions() -> Dict[str, Dict]:
    return {key: dict(value) for key, value in PREDICTIONS.items()}
