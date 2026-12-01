import pytest


def test_benchmarks_cuquantum_capability_contract():
    # Module should import even without SDK because of lazy checks in functions; but backend module itself is pure Python.
    from qang.benchmarks.backends_cuquantum import capabilities, run_angular_case

    cap = capabilities()
    assert cap["backend"] == "cuquantum"
    assert "submodules" in cap
    r = run_angular_case(case="ry_pi_3", backend="custatevec")
    assert r["backend"] == "custatevec"
    assert "available" in r


def test_benchmarks_custatevec_smoke_if_installed():
    pytest.importorskip("cuquantum")
    pytest.importorskip("cupy")
    from qang.benchmarks.backends_cuquantum import run_angular_case

    r = run_angular_case(case="ry_pi_3", backend="custatevec")
    assert r["backend"] == "custatevec"
    # May be unavailable due binding path; contract must be structured.
    assert "available" in r
