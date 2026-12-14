import pytest

from qang.qmonitor import idle_watch, latency_mqg, w1_1d


def test_w1_1d_identical_zero():
    a = [0.1, 0.2, 0.3]
    assert w1_1d(a, a) == pytest.approx(0.0)


def test_w1_1d_shift():
    a = [0.0, 0.0, 0.0]
    b = [1.0, 1.0, 1.0]
    assert w1_1d(a, b) == pytest.approx(1.0)


def test_latency_mqg_basic():
    out = latency_mqg(0.0, 100.0)
    assert out["qg"] == pytest.approx(1.0)
    assert out["m_qg"] == pytest.approx(1000.0)
    out2 = latency_mqg(100.0, 100.0)
    assert out2["qg"] == pytest.approx(0.0)
    out3 = latency_mqg(200.0, 100.0)
    assert out3["qg"] == pytest.approx(-1.0)


def test_idle_watch_alert():
    out = idle_watch([0.0, 0.01, -0.02, 0.06], threshold_mqg=50.0)
    assert out["alert"] is True
    assert out["drift_mqg_max_abs"] == pytest.approx(60.0)
    out2 = idle_watch([0.0, 0.01, -0.02], threshold_mqg=50.0)
    assert out2["alert"] is False
