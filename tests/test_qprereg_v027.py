"""Tests for qang.qprereg_v027 (v0.27 preregistration: quantum thermodynamics)."""

import qang
from qang import qprereg_v027


def test_topics():
    assert qprereg_v027.topics() == ["T01"]


def test_prediction_structure():
    p = qprereg_v027.prediction("T01")
    assert p["program"] == "qang-v027"
    assert p["topic"] == "T01"
    assert p["name"] == "jarzynski_two_point_measurement"
    assert p["family"] == "quantum-thermodynamics"
    assert p["metric"] == "jarzynski_residual"
    assert p["null"] == 0.0
    assert p["threshold"] == 1e-3
    assert p["direction"] == "no_gain / bounded residual"
    assert p["expected_status"] == "simulation"
    assert p["alpha"] == 0.05
    assert p["n_total"] == 654
    assert p["seed"] == 177001
    ref = p["power_reference"]
    assert ref["test"] == "binomial_one_sided"
    assert ref["min_shots"] == 654


def test_unknown_topic_raises():
    try:
        qprereg_v027.prediction("T99")
        raise AssertionError("expected KeyError")
    except KeyError:
        pass


def test_multiple_testing_holm():
    mt = qprereg_v027.prediction("T01")["multiple_testing"]
    assert mt["rule"] == "holm"
    assert mt["family"] == ["T01"]
    assert mt["alpha"] == 0.05
