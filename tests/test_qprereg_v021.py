from __future__ import annotations
from qang.qfalsify import register
from qang.qprereg_v021 import PREDICTIONS, prediction, topics

def test_v021_topics_complete():
    assert topics() == tuple(f"T{i:02d}" for i in range(1, 13))

def test_v021_prediction_fields():
    for topic in topics():
        p = prediction(topic)
        for key in ["program","topic","name","family","metric","threshold","direction","n_total","n_control","control_offset_qga","alpha","seed","expected_status","nuance"]:
            assert key in p
        assert p["program"] == "qang-v021"
        assert p["control_offset_qga"] == 50
        assert p["alpha"] == 0.05

def test_v021_payloads_stable():
    for topic in topics():
        assert register(prediction(topic)) == register(PREDICTIONS[topic])
