from __future__ import annotations

from qang import qprereg_v025, qv025_fronts


def test_v025_fronts_confirm_all_topics():
    assert set(qv025_fronts.FRONT_FUNCS) == set(qprereg_v025.topics())
    for topic in qprereg_v025.topics():
        payload = qprereg_v025.prediction(topic)
        result = qv025_fronts.FRONT_FUNCS[topic]()
        assert result["decision"] == "confirmada"
        assert result["value"] > payload["threshold"]
        assert result["standard_error"] > 0.0
        assert abs(result["delta"] - (result["value"] - payload["null"])) < 1e-12
