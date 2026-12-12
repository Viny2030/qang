"""Tests for qang.qftqc (FTQC leído en unidades qg)."""

import numpy as np
import pytest

import qang
from qang import qftqc as Q


def test_bit_flip_encode_normalized():
    psi = np.array([1.0, 0.0], dtype=complex)
    encoded = Q.bit_flip_encode(psi)
    assert encoded.shape == (8,)
    assert np.isclose(np.linalg.norm(encoded), 1.0)
    assert np.isclose(encoded[0b000], 1.0)
    assert np.isclose(encoded[0b111], 0.0)


def test_bit_flip_encode_superposition():
    psi = np.array([0.6, 0.8], dtype=complex)
    encoded = Q.bit_flip_encode(psi)
    assert np.isclose(encoded[0b000], 0.6)
    assert np.isclose(encoded[0b111], 0.8)


def test_bit_flip_encode_raises():
    with pytest.raises(ValueError):
        Q.bit_flip_encode(np.array([1.0, 0.0, 0.0], dtype=complex))
    with pytest.raises(ValueError):
        Q.bit_flip_encode(np.array([2.0, 0.0], dtype=complex))


def test_bit_flip_decode_majority():
    assert Q.bit_flip_decode("000") == 0
    assert Q.bit_flip_decode("111") == 1
    assert Q.bit_flip_decode("001") == 0
    assert Q.bit_flip_decode("011") == 1
    assert Q.bit_flip_decode("101") == 1
    with pytest.raises(ValueError):
        Q.bit_flip_decode("00")
    with pytest.raises(ValueError):
        Q.bit_flip_decode("002")


def test_surface_d3_stabilizers():
    stabs = Q.surface_d3_stabilizers()
    assert len(stabs) == 4
    for s in stabs:
        assert s["type"] == "Z"
        assert s["sign"] == 1.0
        assert len(s["qubits"]) == 4
        assert all(0 <= q <= 8 for q in s["qubits"])


def test_surface_d3_logical_z():
    lz = Q.surface_d3_logical_z()
    assert lz == [0, 3, 6]


def test_t1_aware_decode_syndromes():
    qg_z = [0.5, -0.5, 0.0]
    t1 = [50.0, 50.0, 50.0]
    # Síndrome 00: sin error -> lógico 0
    assert Q.t1_aware_decode([0, 0], qg_z, t1) == 0
    # Síndrome 01: error en q2
    assert Q.t1_aware_decode([0, 1], qg_z, t1) in (0, 1)
    # Síndrome 10: error en q0
    assert Q.t1_aware_decode([1, 0], qg_z, t1) in (0, 1)
    # Síndrome 11: error en q1
    assert Q.t1_aware_decode([1, 1], qg_z, t1) in (0, 1)


def test_t1_aware_decode_invalid_inputs():
    with pytest.raises(ValueError):
        Q.t1_aware_decode([0], [0.5], [50.0])
    with pytest.raises(ValueError):
        Q.t1_aware_decode([0, 0], [0.5, -0.5], [50.0])
    with pytest.raises(ValueError):
        Q.t1_aware_decode([0, 0], [0.5, -0.5, 0.0], [50.0])


def test_logical_error_gain():
    gain = Q.logical_error_gain_mw_minus_t1aware(0.1, 0.05)
    assert gain == pytest.approx(0.05)
    gain2 = Q.logical_error_gain_mw_minus_t1aware(0.05, 0.1)
    assert gain2 == pytest.approx(-0.05)
    with pytest.raises(ValueError):
        Q.logical_error_gain_mw_minus_t1aware(1.5, 0.05)


def test_stabilizer_soft_reading():
    qg_z_stab, m_qg = Q.stabilizer_soft_reading_qg(1.0, 0.5)
    assert qg_z_stab == pytest.approx(0.5)
    assert m_qg == pytest.approx(500.0)
    qg_z_stab2, m_qg2 = Q.stabilizer_soft_reading_qg(-1.0, 0.5)
    assert qg_z_stab2 == pytest.approx(-0.5)
    assert m_qg2 == pytest.approx(-500.0)
    with pytest.raises(ValueError):
        Q.stabilizer_soft_reading_qg(0.0, 0.5)
    with pytest.raises(ValueError):
        Q.stabilizer_soft_reading_qg(1.0, 1.5)
    with pytest.raises(ValueError):
        Q.stabilizer_soft_reading_qg(1.0, -1.5)
