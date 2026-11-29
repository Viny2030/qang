from __future__ import annotations
import pytest
pytest.importorskip("jax")
from qang import qv021_fronts
from qang.qprereg_v021 import prediction, topics

def test_fronts_cover_topics():
    assert set(qv021_fronts.FRONT_FUNCS) == set(topics())

def test_fronts_match_direction():
    for topic, fn in qv021_fronts.FRONT_FUNCS.items():
        p = prediction(topic)
        value = fn()
        if p["direction"] == "gain":
            assert value > p["threshold"], (topic, value, p["threshold"])
        elif p["direction"] == "no_gain":
            assert value <= p["threshold"], (topic, value, p["threshold"])
        else:
            raise AssertionError(p["direction"])
