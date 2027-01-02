"""Tests for qang.qprereg_v028."""
import pytest

from qang import qprereg_v028
from qang.qprereg_v021 import prediction as v021_prediction


def test_topics_and_lineage():
    assert qprereg_v028.topics() == ["T01"]
    payload = qprereg_v028.prediction("T01")
    assert payload["corrects"] == "qang-v021/T04"
    assert payload["blind"] is False
    assert payload["threshold"] == v021_prediction("T04")["threshold"]


def test_unknown_topic():
    with pytest.raises(KeyError):
        qprereg_v028.prediction("T99")
