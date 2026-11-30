from __future__ import annotations

import pytest

pytest.importorskip("jax")
from qang import qv022_fronts
from qang.qprereg_v022 import prediction, topics


def test_fronts_cover_topics():
    assert set(qv022_fronts.FRONT_FUNCS) == set(topics())


def test_fronts_match_preregistration():
    for topic, fn in qv022_fronts.FRONT_FUNCS.items():
        payload = prediction(topic)
        result = fn()
        assert result["topic"] == topic
        assert result["decision"] == "confirmada"
        assert result["value"] > payload["threshold"]
        assert abs(result["delta"] - (result["value"] - payload["null"])) < 1e-12
        assert result["standard_error"] > 0.0
        assert abs(result["control_delta"] - (result["control_value"] - payload["null"])) < 1e-12
        assert set(["coordinate_qg", "cost_filter", "model"]) <= set(result["ablation"])
        assert result["evidence"] == "exact/simulado"
