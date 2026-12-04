"""qang.qprereg_v024 - preregistro formal de los Cap. 77-78 (v0.24).

Payloads congelados ANTES de medir. El digest SHA-256 se obtiene con
``qang.qfalsify.register`` y se versiona en ``examples/data/v024.prereg``;
``tools/verify_v024.py`` comprueba payload, digest y hashes de codigo. La
familia tiene dos hipotesis y la regla de multiplicidad es Holm.

Las cotas de potencia usan ``qang.qfalsify.shots_for_power`` (prueba binomial
unilateral exacta) como referencia; ``n_total`` es el presupuesto realmente
ejecutado por el verificador correspondiente.
"""

from __future__ import annotations

from typing import Dict

PROGRAM = "qang-v024"
ALPHA = 0.05
POWER_TARGET = 0.8
POWER_P0 = 0.5
POWER_P1 = 0.55
POWER_MIN_SHOTS = 654
MULTIPLE_TESTING = {
    "rule": "holm",
    "family": ["C01", "C02"],
    "alpha": ALPHA,
    "family_alpha": ALPHA,
    "note": "Holm step-down; with two hypotheses the smallest p-value must be <= alpha/2.",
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
    "C01": _p(
        "C01",
        "shot_gradient_allocation_mse",
        "qml+shots",
        "mse_gain_qang_alloc_over_naive",
        0.0,
        1.0,
        "gain",
        "simulation",
        "simulation",
        1024,
        177901,
    ),
    "C02": _p(
        "C02",
        "iqm_readout_bias_reduction",
        "iqm+qg_moments",
        "bias_reduction_qg_z",
        0.0,
        0.05,
        "gain",
        "simulation",
        "simulation",
        4096,
        177902,
    ),
}


def topics() -> tuple:
    return tuple(PREDICTIONS)


def prediction(topic: str) -> Dict:
    return dict(PREDICTIONS[topic.upper()])


def all_predictions() -> Dict[str, Dict]:
    return {key: dict(value) for key, value in PREDICTIONS.items()}
