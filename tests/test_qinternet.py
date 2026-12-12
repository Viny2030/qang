"""Tests for qang.qinternet (redes cuánticas en unidades qg)."""

import numpy as np
import pytest

import qang
from qang import qinternet as QI


def test_bell_pair():
    psi = QI.bell_pair()
    assert psi.shape == (4,)
    assert np.isclose(np.linalg.norm(psi), 1.0)
    assert np.isclose(psi[0b00], 1.0 / np.sqrt(2.0))
    assert np.isclose(psi[0b11], 1.0 / np.sqrt(2.0))
    assert np.isclose(psi[0b01], 0.0)
    assert np.isclose(psi[0b10], 0.0)


def test_entanglement_swapping_ideal():
    phi_plus = QI.bell_pair()
    psi_ad = QI.entanglement_swapping(phi_plus, phi_plus)
    assert psi_ad.shape == (4,)
    assert np.isclose(np.linalg.norm(psi_ad), 1.0, atol=1e-6)
    # Dos pares de Bell ideal -> el par swapado debe ser Bell (fidelidad 1)
    f = QI.swapped_bell_fidelity(psi_ad)
    assert f == pytest.approx(1.0, abs=1e-6)


def test_qg_zz_correlator():
    phi_plus = QI.bell_pair()
    # |Phi+> = (|00> + |11>)/sqrt2: <ZZ> = 1
    zz = QI.qg_zz_correlator(phi_plus)
    assert zz == pytest.approx(1.0)
    psi = np.zeros(4, dtype=complex)
    psi[0b01] = 1.0  # |01>: <ZZ> = -1
    zz2 = QI.qg_zz_correlator(psi)
    assert zz2 == pytest.approx(-1.0)


def test_kept_fraction_heralding():
    assert QI.kept_fraction_heralding(0.5) == pytest.approx(0.5)
    assert QI.kept_fraction_heralding(1.0) == pytest.approx(1.0)
    assert QI.kept_fraction_heralding(0.0) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        QI.kept_fraction_heralding(1.5)
    with pytest.raises(ValueError):
        QI.kept_fraction_heralding(-0.1)


def test_bell_measurement_outcomes():
    phi_plus = QI.bell_pair()
    # Estado de 4 qubits con dos pares de Bell en (0,1) y (2,3)
    psi_4 = np.kron(phi_plus, phi_plus)  # [0,1,2,3] = [A,C,B,D]
    outcome, state = QI.bell_measurement(psi_4)
    assert outcome in (0, 1, 2, 3)
    assert state.shape == (16,)
    assert np.isclose(np.linalg.norm(state), 1.0, atol=1e-6)
