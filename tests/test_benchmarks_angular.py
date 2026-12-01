from qang.benchmarks.angular_metrics import angular_metrics, benchmark_result


def test_angular_metrics_basic():
    m = angular_metrics(qg_z=[1.0, -1.0], reference_qg_z=[1.0, -0.5], shots=100, time_s=0.1, kept_fraction=0.9)
    assert m["mqg"] == [1000.0, -1000.0]
    assert abs(m["mae_mqg"] - 250.0) < 1e-9
    assert abs(m["max_abs_mqg"] - 500.0) < 1e-9
    assert m["shots"] == 100


def test_benchmark_result_unavailable():
    r = benchmark_result("cudaq", False, "ry_pi_3", error="missing")
    assert r["available"] is False
    assert r["error"] == "missing"
    assert "metrics" not in r
