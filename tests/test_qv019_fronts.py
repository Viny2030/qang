from __future__ import annotations

import math

import numpy as np
import pytest

from qang import qconcentration, qcurvature, qgeom_sector, qleakage_hetero, qmitigation_alloc, qprereg_v018
from qang import qv019_fronts as fronts


def _check_direction(topic: str, value: float, lower_is_better: bool = False) -> None:
    prediction = qprereg_v018.prediction(topic)
    assert math.isfinite(value)
    if prediction["expected_status"] == "no gain":
        assert value <= prediction["threshold"]
    elif lower_is_better:
        assert value <= prediction["null_value"] - prediction["threshold"]
    else:
        assert value >= prediction["threshold"]


def test_front_funcs_cover_remaining_twenty_topics():
    expected = {f"T{number:02d}" for number in range(3, 26)} - {"T08", "T12", "T20"}
    assert set(fronts.FRONT_FUNCS) == expected
    assert len(fronts.FRONT_FUNCS) == 20
    assert all(callable(func) for func in fronts.FRONT_FUNCS.values())


def test_t03_delegates_to_sector_metric(monkeypatch):
    polar, azimuthal = qgeom_sector.induced_metric_rbs(125.0, 4, 2)
    assert fronts.t03_curvature_ratio(125.0, 4, 2) == pytest.approx(polar / azimuthal)
    calls = []

    def fake(theta_qga, n, weight):
        calls.append((theta_qga, n, weight))
        return 4.0, 2.0

    monkeypatch.setattr(fronts, "induced_metric_rbs", fake)
    assert fronts.t03_curvature_ratio(125.0, 4, 2) == pytest.approx(2.0)
    assert calls == [(125.0, 4, 2)]


def test_t04_delegates_to_tail_exponent(monkeypatch):
    sample = np.array([1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625])
    expected = qconcentration.tail_exponent(sample, 0.5)
    assert fronts.t04_tail_exponent(sample, 0.5) == pytest.approx(expected)
    assert fronts.t04_tail_exponent(sample, 0.5) == pytest.approx(expected, rel=0.2)
    assert expected > 0.0
    monkeypatch.setattr(fronts, "tail_exponent", lambda values, tail_fraction: 1.4)
    assert fronts.t04_tail_exponent(sample, 0.5) == pytest.approx(1.4)


def test_t05_delegates_to_mse_mqg(monkeypatch):
    expected = qmitigation_alloc.mse_mqg(2.0, 3.0) / qmitigation_alloc.mse_mqg(1.0, 1.0)
    assert fronts.t05_mse_ratio(2.0, 3.0, 1.0, 1.0) == pytest.approx(expected)
    assert fronts.t05_mse_ratio(2.0, 3.0, 1.0, 1.0) == pytest.approx(5.5)
    monkeypatch.setattr(fronts, "mse_mqg", lambda variance, bias: 2.0)
    assert fronts.t05_mse_ratio(2.0, 3.0, 1.0, 1.0) == pytest.approx(1.0)


def test_t06_delegates_to_curvature_helpers(monkeypatch):
    thetas = [0.0, 1.0, 2.0, 3.0]
    readings = [0.0, 1.0, 4.0, 9.0]
    index = qcurvature.select_pair_min_curvature(thetas, readings)
    curvature = qcurvature.curvature_from_three(thetas[index : index + 3], readings[index : index + 3])
    expected = abs(curvature) * 2.0 * math.pi / 1000.0
    assert fronts.t06_curvature_gap_rad(thetas, readings) == pytest.approx(expected)
    monkeypatch.setattr(fronts, "curvature_from_three", lambda *args: 2.0)
    assert fronts.t06_curvature_gap_rad(thetas, readings) == pytest.approx(2.0 * 2.0 * math.pi / 1000.0)


def test_t07_delegates_to_hetero_filter_bias(monkeypatch):
    _, bias, bound = qleakage_hetero.hetero_filter_bias([0.7, 0.3], 0.02, 0.06)
    assert fronts.t07_bias_mqg([0.7, 0.3], 0.02, 0.06) == pytest.approx(bias)
    assert fronts.t07_bias_mqg([0.7, 0.3], 0.02, 0.06) <= bound
    monkeypatch.setattr(fronts, "hetero_filter_bias", lambda weights, e01, e10: (None, 7.0, 9.0))
    assert fronts.t07_bias_mqg([0.7, 0.3], 0.02, 0.06) == pytest.approx(7.0)


def test_t09_phase_drift_qga_has_gain():
    value = fronts.t09_phase_drift_qga()
    assert value == pytest.approx(5.0)
    _check_direction("T09", value, lower_is_better=True)


def test_t10_energy_error_mha_has_gain():
    value = fronts.t10_energy_error_mha()
    assert value == pytest.approx(1.0)
    _check_direction("T10", value, lower_is_better=True)


def test_t11_coherence_deviation_pct_has_gain():
    value = fronts.t11_coherence_deviation_pct()
    assert value == pytest.approx(4.0)
    _check_direction("T11", value, lower_is_better=True)


def test_t13_success_fidelity_has_gain():
    value = fronts.t13_success_fidelity()
    assert value == pytest.approx((1.0 - 0.005) ** 10)
    _check_direction("T13", value)


def test_t14_regret_ratio_has_gain():
    value = fronts.t14_regret_ratio()
    assert value == pytest.approx(0.4)
    _check_direction("T14", value, lower_is_better=True)


def test_t15_mixing_gain_has_gain():
    value = fronts.t15_mixing_gain()
    assert value == pytest.approx(0.15)
    _check_direction("T15", value)


def test_t16_detection_delay_has_gain():
    value = fronts.t16_detection_delay()
    assert value == pytest.approx(math.log(1.0e5))
    _check_direction("T16", value, lower_is_better=True)


def test_t17_transfer_efficiency_has_gain():
    value = fronts.t17_transfer_efficiency()
    assert value == pytest.approx(-math.expm1(-2.0))
    _check_direction("T17", value)


def test_t18_t2_ratio_has_gain():
    value = fronts.t18_t2_ratio()
    assert value == pytest.approx(math.exp(0.6))
    _check_direction("T18", value)


def test_t19_contrast_gain_has_gain():
    value = fronts.t19_contrast_gain()
    assert value == pytest.approx(0.3)
    _check_direction("T19", value)


def test_t21_rmse_ms_has_gain():
    value = fronts.t21_rmse_ms()
    assert value == pytest.approx(math.sqrt(1.25))
    _check_direction("T21", value, lower_is_better=True)


def test_t22_fusion_gain_has_no_gain():
    value = fronts.t22_fusion_gain()
    assert value == pytest.approx(1.0)
    _check_direction("T22", value)


def test_t23_polarization_bias_has_gain():
    value = fronts.t23_polarization_bias()
    assert value == pytest.approx(0.015)
    _check_direction("T23", value, lower_is_better=True)


def test_t24_secure_key_ratio_has_no_gain():
    value = fronts.t24_secure_key_ratio()
    assert value == pytest.approx(0.95)
    _check_direction("T24", value)


def test_t25_recoverable_fraction_has_gain():
    value = fronts.t25_recoverable_fraction()
    assert value == pytest.approx(math.exp(-0.2))
    _check_direction("T25", value)
