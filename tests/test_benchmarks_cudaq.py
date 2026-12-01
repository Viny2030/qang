import pytest


def test_benchmarks_cudaq_backend_contract():
    pytest.importorskip("cudaq")
    from qang.benchmarks.backends_cudaq import capabilities, run_angular_case

    cap = capabilities()
    assert cap["backend"] == "cudaq"
    assert isinstance(cap.get("available"), bool)
    r = run_angular_case(case="ry_pi_3", shots=1024)
    assert r["backend"] == "cudaq"
    assert "available" in r
    if r.get("available") and not r.get("error"):
        assert "metrics" in r
        assert len(r["metrics"]["qg_z"]) == 1
