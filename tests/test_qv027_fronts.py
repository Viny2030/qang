"""Tests for qang.qv027_fronts (v0.27 Jarzynski front)."""

import qang
from qang import qv027_fronts


def test_front_funcs_match_topics():
    assert set(qv027_fronts.FRONT_FUNCS) == set(qang.qprereg_v027.topics())


def test_t01_jarzynski_residual_small():
    result = qv027_fronts.t01_jarzynski_two_point_measurement(
        beta=1.0, omega_i=1.0, omega_f=2.0, n_shots=4096, seed=177001
    )
    assert result["program"] == "qang-v027"
    assert result["topic"] == "T01"
    assert result["decision"] in ("confirmada", "rechazada")
    assert "value" in result
    assert result["value"] >= 0.0
    assert result["n_shots"] == 4096
    assert result["seed"] == 177001
    assert result["backend"] == "exact-numpy"
    assert -1.0 <= result["qg_z_initial"] <= 1.0
    assert -1.0 <= result["qg_z_final"] <= 1.0
    assert -1000.0 <= result["m_qg_initial"] <= 1000.0
    assert -1000.0 <= result["m_qg_final"] <= 1000.0


def test_t01_reproducible_with_seed():
    r1 = qv027_fronts.t01_jarzynski_two_point_measurement(seed=177001)
    r2 = qv027_fronts.t01_jarzynski_two_point_measurement(seed=177001)
    assert r1["value"] == r2["value"]
    assert r1["jarzynski_lhs"] == r2["jarzynski_lhs"]
    assert r1["jarzynski_rhs"] == r2["jarzynski_rhs"]


def test_t01_invalid_inputs_raise():
    try:
        qv027_fronts.t01_jarzynski_two_point_measurement(beta=0.0)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    try:
        qv027_fronts.t01_jarzynski_two_point_measurement(n_shots=0)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
