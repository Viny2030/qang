"""qang.qprereg_v025 - preregistro formal de Cap. 79-81 (v0.25).

Payloads congelados ANTES de medir. El digest SHA-256 se obtiene con
``qang.qfalsify.register`` y se versiona en ``examples/data/v025.prereg``;
``tools/verify_v025.py`` comprueba payload, digest y hashes de codigo.

La familia tiene tres hipotesis y la regla de multiplicidad es Holm.
"""

from __future__ import annotations

from typing import Dict

PROGRAM = "qang-v025"
ALPHA = 0.05
POWER_TARGET = 0.8
POWER_P0 = 0.5
POWER_P1 = 0.55
POWER_MIN_SHOTS = 654
MULTIPLE_TESTING = {
    "rule": "holm",
    "family": ["S01", "S02", "S03"],
    "alpha": ALPHA,
    "family_alpha": ALPHA,
    "note": "Holm step-down; the smallest p-value must be <= alpha/3.",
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
    "S01": _p(
        "S01",
        "surface_d3_t1_logical_gain",
        "qec+stabilizer",
        "logical_error_gain_mw_minus_t1aware",
        0.0,
        1e-4,
        "gain",
        "simulation",
        "simulation",
        4096,
        178001,
    ),
    "S02": _p(
        "S02",
        "qpe_phase_qg_readout_gain",
        "algorithms+qft",
        "phase_mse_gain_naive_minus_qg",
        0.0,
        1e-5,
        "gain",
        "simulation",
        "simulation",
        4096,
        178002,
    ),
    "S03": _p(
        "S03",
        "rb_shadow_estimation_gain",
        "benchmarking+tomography",
        "error_estimation_gain_naive_minus_qg",
        0.0,
        1e-4,
        "gain",
        "simulation",
        "simulation",
        2048,
        178003,
    ),
}


def topics() -> tuple:
    return tuple(PREDICTIONS)


def prediction(topic: str) -> Dict:
    return dict(PREDICTIONS[topic.upper()])


def all_predictions() -> Dict[str, Dict]:
    return {key: dict(value) for key, value in PREDICTIONS.items()}
