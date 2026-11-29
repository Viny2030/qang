from __future__ import annotations

from typing import Dict


def _p(
    topic: str,
    name: str,
    family: str,
    metric: str,
    null_value: float,
    threshold: float,
    direction: str,
    expected_status: str,
    nuance: str,
) -> Dict:
    return {
        "program": "qang-v019",
        "topic": topic,
        "name": name,
        "family": family,
        "metric": metric,
        "null_value": null_value,
        "threshold": threshold,
        "direction": direction,
        "n_total": 65536,
        "n_control": 65536,
        "control_offset_qga": 50,
        "alpha": 0.05,
        "seed": 172000 + int(topic[1:]),
        "expected_status": expected_status,
        "nuance": nuance,
    }


PREDICTIONS: Dict[str, Dict] = {
    "T01": _p("T01", "hierarchical_noniid", "qbayes_noniid", "coverage_gain", 0.85, 0.05, "gain", "exact", "simulation"),
    "T02": _p("T02", "second_order_entropy_bias", "qestim_nonlinear", "bias_reduction_pp", 5.0, 1.0, "gain", "exact", "simulation"),
    "T08": _p("T08", "preregistered_audit", "qaudit", "false_positive_rate", 0.05, 0.05, "no_gain", "exact", "simulation"),
    "T12": _p("T12", "relativistic_demarcation", "qdemarc_rel", "eta_upper", 0.5, 0.693, "against", "against", "theoretical_bound"),
    "T20": _p("T20", "two_stream_affine", "qtwostream", "entropy_reduction", 0.0, 0.0, "no_gain", "no gain", "theoretical_bound"),
    "T26": _p("T26", "uhe_neutrino_coherence", "qneutrino_uhe", "separation_resolution_m", 1.0e-7, 4.0e-8, "no_gain", "no gain", "theoretical_bound"),
}


def topics() -> tuple:
    return tuple(PREDICTIONS)


def prediction(topic: str) -> Dict:
    return dict(PREDICTIONS[topic.upper()])


def all_predictions() -> Dict[str, Dict]:
    return {key: dict(value) for key, value in PREDICTIONS.items()}
