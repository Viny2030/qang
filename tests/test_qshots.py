import math

import numpy as np
import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_aer")

from qang.qga import radians_from_qga
from qang.qshots import (
    aer_z_memory,
    aer_z_memory_thermal,
    apply_readout_confusion,
    bootstrap_theta_qga,
    bootstrap_zne_qg_z,
    corrected_theta_qga_from_bits,
    qg_z_from_bits,
    shot_angle_audit,
    theta_qga_from_bits,
    theta_qga_from_qg_z,
    zne_qg_z,
)


def test_equator_memory_has_balanced_outcomes():
    bits = aer_z_memory(250.0, shots=4096, seed=174001)
    assert bits.size == 4096
    assert 0.45 < float(np.mean(bits)) < 0.55


def test_zero_readout_error_is_identity():
    bits = np.array([0, 1, 1, 0, 1], dtype=np.int8)
    assert np.array_equal(apply_readout_confusion(bits, 0.0, 0.0, seed=1), bits)


def test_affine_correction_recovers_a_biased_readout():
    truth = 250.0
    bits = aer_z_memory(truth, shots=20000, seed=174002)
    observed = apply_readout_confusion(bits, e01=0.06, e10=0.02, seed=174003)
    raw_error = abs(theta_qga_from_bits(observed) - truth)
    corrected_error = abs(corrected_theta_qga_from_bits(observed, 0.06, 0.02) - truth)
    assert raw_error > corrected_error
    assert corrected_error < 3.0


def test_shot_angle_audit_reduces_bias_and_covers_truth():
    audit = shot_angle_audit(
        80.0,
        shots=8192,
        n_bootstrap=64,
        e01=0.06,
        e10=0.02,
        seed=176401,
        readout_seed=176402,
        bootstrap_seed=176403,
    )
    assert audit["bias_reduction_qga"] > 10.0
    assert audit["corrected_covers"]
    assert not audit["raw_covers"]
    assert abs(audit["qga_corrected"] - 80.0) < 3.0
    assert audit["corrected_bootstrap_std_qga"] > 1.1 * audit["raw_bootstrap_std_qga"]


def test_bootstrap_has_requested_length_and_is_finite():
    bits = aer_z_memory(80.0, shots=2048, seed=174004)
    samples = bootstrap_theta_qga(bits, n_bootstrap=32, e01=0.02, e10=0.01, seed=174005)
    assert samples.shape == (32,)
    assert np.all(np.isfinite(samples))


def _memory_with_qg(qg_z, shots=1000):
    ones = int(round((1.0 - qg_z) * shots / 2.0))
    return np.concatenate([np.zeros(shots - ones, dtype=np.int8), np.ones(ones, dtype=np.int8)])


def test_richardson_extrapolation_uses_the_three_noise_orders():
    memories = [_memory_with_qg(0.8), _memory_with_qg(0.7), _memory_with_qg(0.6)]
    assert zne_qg_z(memories) == pytest.approx(0.9, abs=1e-9)


def test_bootstrap_zne_has_requested_length_and_finite_values():
    memories = [_memory_with_qg(0.8), _memory_with_qg(0.7), _memory_with_qg(0.6)]
    samples = bootstrap_zne_qg_z(memories, [400, 400, 200], n_bootstrap=16, seed=174007)
    assert samples.shape == (16,)
    assert np.all(np.isfinite(samples))


def test_thermal_relaxation_drives_qg_z_toward_the_ground_reading():
    theta = theta_qga_from_qg_z(-0.7)
    bits = aer_z_memory_thermal(
        theta,
        shots=20000,
        seed=176600,
        t1_s=5e-6,
        duration_s=1e-6,
    )
    assert qg_z_from_bits(bits) == pytest.approx(-0.392, abs=0.03)


def test_depolarizing_noise_shrinks_the_polar_reading():
    clean = qg_z_from_bits(aer_z_memory(80.0, shots=20000, seed=174006, noise_p=0.0))
    noisy = qg_z_from_bits(aer_z_memory(80.0, shots=20000, seed=174006, noise_p=0.10))
    assert noisy < clean - 0.05


def test_invalid_readout_parameters_are_rejected():
    with pytest.raises(ValueError):
        apply_readout_confusion(np.array([0, 1], dtype=np.int8), e01=0.6, e10=0.5)
    with pytest.raises(ValueError):
        apply_readout_confusion(np.array([0, 1], dtype=np.int8), e01=-0.1, e10=0.0)


def test_qg_z_from_bits_uses_p0_minus_p1():
    bits = np.array([0, 0, 0, 1], dtype=np.int8)
    assert qg_z_from_bits(bits) == pytest.approx(0.5)
    assert theta_qga_from_bits(bits) == pytest.approx(500.0 / 3.0, abs=1e-9)


def test_theta_from_bits_is_born_inverse():
    theta = 80.0
    p1 = math.sin(math.pi * theta / 1000.0) ** 2
    n0 = int(round((1.0 - p1) * 10000))
    bits = np.concatenate([np.zeros(n0, dtype=np.int8), np.ones(10000 - n0, dtype=np.int8)])
    assert theta_qga_from_bits(bits) == pytest.approx(theta, abs=0.05)
    assert radians_from_qga(theta) > 0.0
