from __future__ import annotations

import pytest
pytest.importorskip("jax")

from qang import qv020_fronts
from qang.qprereg_v020 import prediction, topics


def test_fronts_cover_topics():
    assert set(qv020_fronts.FRONT_FUNCS) == set(topics())


def test_fronts_match_direction():
    for topic, fn in qv020_fronts.FRONT_FUNCS.items():
        p = prediction(topic)
        value = fn()
        if p["direction"] == "gain":
            assert value > p["threshold"], (topic, value, p["threshold"])
        elif p["direction"] == "no_gain":
            # for no_gain, metric should be within acceptable bound (threshold as upper bound)
            assert value <= p["threshold"], (topic, value, p["threshold"])
        else:
            raise AssertionError(f"unexpected direction {p['direction']}")
