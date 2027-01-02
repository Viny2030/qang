"""qang.qprereg_v028 - preregistro de la corrección de unidades de v021/T04 (punto drag-free).

``qang.qv021_fronts.t04_drag_free_point_error`` multiplica por 1000 un error que
ya está en m-qg. Su código está fijado por el prerregistro v021 y no se toca:
este programa registra el cálculo corregido.

No es una predicción a ciegas: el valor (20 m-qg) se conocía al registrar, porque
el cálculo es determinista. El registro fija el umbral de v021 (> 1 m-qg) y los
bytes del código corregido. El digest se versiona en ``examples/data/v028.prereg``.
"""
from __future__ import annotations

from typing import Dict

PROGRAM = "qang-v028"

PREDICTIONS: Dict[str, Dict] = {
    "T01": {
        "program": PROGRAM,
        "topic": "T01",
        "name": "drag_free_point_error_units",
        "family": "qecho",
        "metric": "bias_gain_mqg",
        "corrects": "qang-v021/T04",
        "blind": False,
        "e01": 0.03,
        "e10": 0.02,
        "m_probe": 200.0,
        "threshold": 1.0,
        "direction": "gain",
        "expected_status": "exact",
        "nuance": "simulation; unit correction of a known value",
    },
}


def topics():
    return list(PREDICTIONS.keys())


def prediction(topic: str) -> Dict:
    if topic not in PREDICTIONS:
        raise KeyError(f"unknown v028 topic {topic!r}; expected one of {topics()}")
    return PREDICTIONS[topic]
