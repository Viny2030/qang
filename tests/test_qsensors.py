"""Tests for qang.qsensors (sensores cuánticos en unidades qg)."""

import numpy as np
import pytest

import qang
from qang import qsensors as S


def test_nv_vector_reading():
    qx, qy, qz, r = S.nv_vector_reading_qg(0.3, -0.4, 0.5)
    assert qx == pytest.approx(0.3)
    assert qy == pytest.approx(-0.4)
    assert qz == pytest.approx(0.5)
    assert r == pytest.approx(np.sqrt(0.3**2 + 0.4**2 + 0.5**2))


def test_nv_vector_reading_invalid():
    with pytest.raises(ValueError):
        S.nv_vector_reading_qg(1.5, 0.0, 0.0)  # qg_x > 1
    with pytest.raises(ValueError):
        S.nv_vector_reading_qg(0.6, 0.6, 0.6)  # r > 1


def test_nv_magnetometer_bias():
    corrected = S.nv_magnetometer_bias_qg(0.5, 0.1)
    assert corrected == pytest.approx(0.4)
    # corregido fuera de [-1, 1]: 0.9 - (-0.5) = 1.4
    with pytest.raises(ValueError):
        S.nv_magnetometer_bias_qg(0.9, -0.5)


def test_inertial_phase_to_qg():
    assert S.inertial_phase_to_qg(0.0) == pytest.approx(1.0)
    assert S.inertial_phase_to_qg(np.pi) == pytest.approx(-1.0)
    assert S.inertial_phase_to_qg(np.pi / 2) == pytest.approx(0.0)


def test_atomic_gradiometer_reading():
    qg_top, qg_bottom = S.atomic_gradiometer_reading_qg(10.0, 5.0, g_ref=9.8)
    assert -1.0 <= qg_top <= 1.0
    assert -1.0 <= qg_bottom <= 1.0
    # g_top > g_ref -> qg positivo
    assert qg_top > 0.0
    # g_bottom < g_ref -> qg negativo
    assert qg_bottom < 0.0


def test_readout_affine_invert():
    e01, e10 = 0.02, 0.03
    m_true = 500.0
    denom = 1.0 - e01 - e10
    m_raw = denom * m_true + 1000.0 * (e10 - e01)
    recovered = S.readout_affine_invert(m_raw, e01, e10)
    assert recovered == pytest.approx(m_true, abs=1e-6)
    assert -1000.0 <= recovered <= 1000.0


def test_echo_invert_readout_matches_affine_invert():
    e01, e10 = 0.02, 0.03
    m_raw = 100.0
    assert S.echo_invert_readout(m_raw, e01, e10) == S.readout_affine_invert(m_raw, e01, e10)


def test_readout_invert_zero_contrast():
    with pytest.raises(ValueError):
        S.readout_affine_invert(100.0, 0.5, 0.5)


def test_shot_noise_sensor():
    sigma = S.shot_noise_sensor_milliqang(0.0, 10000)
    assert sigma == pytest.approx(1000.0 / 100.0)
    sigma_pole = S.shot_noise_sensor_milliqang(1.0, 10000)
    assert sigma_pole == pytest.approx(0.0)


def test_kept_fraction_t1_sensor():
    k = S.kept_fraction_t1_sensor(gamma=0.01, k=2, d=10)
    assert k == pytest.approx((1.0 - 0.01) ** 20)
    assert 0.0 <= k <= 1.0
    k_zero = S.kept_fraction_t1_sensor(gamma=0.0, k=5, d=5)
    assert k_zero == pytest.approx(1.0)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        S.shot_noise_sensor_milliqang(1.5, 1000)
    with pytest.raises(ValueError):
        S.kept_fraction_t1_sensor(gamma=1.5, k=1, d=1)
