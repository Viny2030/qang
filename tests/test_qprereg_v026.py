from __future__ import annotations

from qang.qprereg_v026 import PREDICTIONS, prediction, topics


def test_v026_topics_complete():
    assert list(topics()) == ["R01"]
    assert set(PREDICTIONS) == {"R01"}


def test_v026_prediction_fields():
    payload = prediction("r01")
    assert payload["program"] == "qang-v026"
    assert payload["topic"] == "R01"
    assert payload["name"] == "repeater_entanglement_swapping_fidelity"
    assert payload["family"] == "quantum-internet+repeaters"
    assert payload["metric"] == "swapped_bell_fidelity"
    assert payload["null"] == 0.0
    assert payload["threshold"] == 1e-12
    assert payload["direction"] == "gain"
    assert payload["n_total"] == 654
    assert payload["n_control"] == 654
    assert payload["control_offset_qga"] == 50
    assert payload["alpha"] == 0.05
    assert payload["seed"] == 179001
    assert payload["expected_status"] == "simulation"
    assert payload["multiple_testing"]["rule"] == "holm"
    assert payload["multiple_testing"]["family"] == ["R01"]
    assert "no repeater advantage" in payload["nuance"]
