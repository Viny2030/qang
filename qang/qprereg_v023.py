from __future__ import annotations

from typing import Dict


def _p(topic, name, family, metric, null, threshold, direction, expected_status, nuance, n_total):
    return {
        "program": "qang-v023",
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
        "seed": 176000 + int(topic[1:]),
        "expected_status": expected_status,
        "nuance": nuance,
    }


PREDICTIONS: Dict[str, Dict] = {
    "F01": _p(
        "F01",
        "spectral_mask_before_born",
        "spectral+qg_moments",
        "tv_gain_mask_vs_walsh",
        0.0,
        0.01,
        "gain",
        "exact",
        "simulation",
        5,
    ),
    "F02": _p(
        "F02",
        "fourier_vs_qg_encoding_crossover",
        "qml+encoding",
        "mse_gain_fourier_over_qg",
        0.0,
        0.05,
        "gain",
        "exact",
        "simulation",
        257,
    ),
    "F03": _p(
        "F03",
        "readout_inversion_vs_walsh_truncation",
        "qecho+qg_moments",
        "mse_gain_inverted_vs_raw",
        0.0,
        20.0,
        "gain",
        "exact",
        "simulation",
        4096,
    ),
}


def topics() -> tuple:
    return tuple(PREDICTIONS)


def prediction(topic: str) -> Dict:
    return dict(PREDICTIONS[topic.upper()])


def all_predictions() -> Dict[str, Dict]:
    return {key: dict(value) for key, value in PREDICTIONS.items()}
