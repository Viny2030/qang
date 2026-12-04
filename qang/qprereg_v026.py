"""qang.qprereg_v026 - preregistro formal de Cap. 82 (v0.26).

Cap. 82: quantum internet / redes y repetidores.

R01 es un frente *estructural*: verifica swapping de entrelazamiento ideal
sobre dos pares Bell, sin afirmar ventaja de repetidor, hardware, memorias,
transductores, routers ni sincronizacion fisica.
"""

from __future__ import annotations

from typing import Dict

PROGRAM = "qang-v026"
ALPHA = 0.05

MULTIPLE_TESTING = {
    "rule": "holm",
    "family": ["R01"],
    "alpha": ALPHA,
    "family_alpha": ALPHA,
    "note": "single structural hypothesis; no repeater-advantage claim",
}

PREDICTIONS: Dict[str, Dict] = {
    "R01": {
        "program": PROGRAM,
        "topic": "R01",
        "name": "repeater_entanglement_swapping_fidelity",
        "family": "quantum-internet+repeaters",
        "metric": "swapped_bell_fidelity",
        "null": 0.0,
        "null_value": 0.0,
        "threshold": 1e-12,
        "direction": "gain",
        "n_total": 654,
        "n_control": 654,
        "control_offset_qga": 50,
        "alpha": ALPHA,
        "seed": 179001,
        "expected_status": "simulation",
        "nuance": "ideal entanglement swapping; no repeater advantage or hardware",
        "power_reference": {
            "test": "structural_exact",
            "target": 1.0,
            "min_shots": 654,
            "note": "deterministic exact/simulado check; no sampling claim",
        },
        "multiple_testing": MULTIPLE_TESTING,
    }
}


def topics() -> tuple:
    return tuple(PREDICTIONS)


def prediction(topic: str) -> Dict:
    return dict(PREDICTIONS[topic.upper()])


def all_predictions() -> Dict[str, Dict]:
    return {key: dict(value) for key, value in PREDICTIONS.items()}
