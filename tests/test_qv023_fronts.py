from __future__ import annotations

from qang import qprereg_v023, qv023_fronts


def test_front_topics_match_preregistration():
    assert set(qv023_fronts.FRONT_FUNCS) == set(qprereg_v023.topics())


def test_fronts_are_falsifiable_and_reproducible():
    for topic, function in qv023_fronts.FRONT_FUNCS.items():
        payload = qprereg_v023.prediction(topic)
        first = function()
        second = function()
        assert first == second
        assert first["decision"] == "confirmada"
        assert first["value"] > payload["threshold"]
        assert abs(first["delta"] - (first["value"] - payload["null"])) < 1e-12
        assert first["standard_error"] > 0.0
        assert {"coordinate_qg", "cost_filter", "model"} <= set(first["ablation"])


def test_fronts_report_paired_baselines():
    for function in qv023_fronts.FRONT_FUNCS.values():
        result = function()
        assert {"with_qang", "without_qang", "value"} <= set(result)
        assert result["with_qang"] != result["without_qang"]
