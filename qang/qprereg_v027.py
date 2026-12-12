"""qang.qprereg_v027 - preregistro formal de Cap. 83 (v0.27): termodinámica cuántica.

Payloads congelados ANTES de medir. El digest SHA-256 se obtiene con
``qang.qfalsify.register`` y se versiona en ``examples/data/v027.prereg``;
``tools/verify_v027.py`` comprueba payload, digest y hashes de código.

La familia tiene una hipótesis (T01: Jarzynski en dos medidas puntuales) y la
regla de multiplicidad es Holm (familia de un elemento).
"""
from __future__ import annotations

from typing import Dict

PROGRAM = "qang-v027"
ALPHA = 0.05
POWER_TARGET = 0.8
POWER_P0 = 0.5
POWER_P1 = 0.55
POWER_MIN_SHOTS = 654
MULTIPLE_TESTING = {
    "rule": "holm",
    "family": ["T01"],
    "alpha": ALPHA,
    "family_alpha": ALPHA,
    "note": "Holm step-down; single-element family.",
}


def _p(topic, name, family, metric, null, threshold, direction, expected_status, nuance, n_total, seed):
    return {
        "program": PROGRAM,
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
        "alpha": ALPHA,
        "seed": seed,
        "expected_status": expected_status,
        "nuance": nuance,
        "power_reference": {
            "test": "binomial_one_sided",
            "p0": POWER_P0,
            "p1": POWER_P1,
            "target": POWER_TARGET,
            "min_shots": POWER_MIN_SHOTS,
        },
        "multiple_testing": MULTIPLE_TESTING,
    }


PREDICTIONS: Dict[str, Dict] = {
    "T01": _p(
        "T01",
        "jarzynski_two_point_measurement",
        "quantum-thermodynamics",
        "jarzynski_residual",
        0.0,
        1e-3,
        "no_gain / bounded residual",
        "simulation",
        "exact/simulated; no gain without W",
        654,
        177001,
    ),
}


def topics():
    return list(PREDICTIONS.keys())


def prediction(topic: str) -> Dict:
    if topic not in PREDICTIONS:
        raise KeyError(f"unknown v027 topic {topic!r}; expected one of {topics()}")
    return PREDICTIONS[topic]
