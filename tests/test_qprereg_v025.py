from __future__ import annotations

from qang.qfalsify import register
from qang.qprereg_v025 import PREDICTIONS, prediction, topics


def test_v025_topics_complete():
    assert topics() == ("S01", "S02", "S03")


def test_v025_prediction_fields():
    for topic in topics():
        payload = prediction(topic)
        for key in [
            "program",
            "topic",
            "name",
            "family",
            "metric",
            "null",
            "null_value",
            "threshold",
            "direction",
            "n_total",
            "n_control",
            "control_offset_qga",
            "alpha",
            "seed",
            "expected_status",
            "nuance",
            "power_reference",
            "multiple_testing",
        ]:
            assert key in payload
        assert payload["program"] == "qang-v025"
        assert payload["null_value"] == payload["null"]
        assert payload["control_offset_qga"] == 50
        assert payload["alpha"] == 0.05
        assert payload["n_total"] >= payload["power_reference"]["min_shots"]
        assert payload["multiple_testing"]["rule"] == "holm"
        assert payload["multiple_testing"]["family"] == list(topics())


def test_v025_payloads_stable():
    for topic in topics():
        assert register(prediction(topic)) == register(PREDICTIONS[topic])
