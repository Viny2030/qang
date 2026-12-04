from __future__ import annotations

from qang import qprereg_v026, qv026_fronts


def test_v026_fronts_confirm_all_topics():
    assert set(qv026_fronts.FRONT_FUNCS) == set(qprereg_v026.topics())
    for topic in qprereg_v026.topics():
        payload = qprereg_v026.prediction(topic)
        result = qv026_fronts.FRONT_FUNCS[topic]()
        assert result["decision"] == "confirmada"
        assert result["value"] > payload["threshold"]
        assert abs(result["delta"] - (result["value"] - payload["null"])) <= 1e-12
        assert result["standard_error"] > 0.0
        assert result["evidence"] == "exact/simulado"
        assert {"coordinate_qg", "cost_filter", "model"} <= set(result["ablation"])
