from __future__ import annotations

from qang.qfalsify import register
from qang.qprereg_v022 import PREDICTIONS, prediction, topics


def test_v022_topics_complete():
    assert topics() == ("T01", "T02", "T03", "T04")


def test_v022_prediction_fields():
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
        ]:
            assert key in payload
        assert payload["program"] == "qang-v022"
        assert payload["null_value"] == payload["null"]
        assert payload["control_offset_qga"] == 50
        assert payload["alpha"] == 0.05
        assert payload["seed"] == 175000 + int(topic[1:])


def test_v022_payloads_stable():
    for topic in topics():
        assert register(prediction(topic)) == register(PREDICTIONS[topic])
