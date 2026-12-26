"""Cap. 82: swapping de entrelazamiento calculado, no asignado (R01 fija la salida a |Phi+>)."""
import itertools

import numpy as np
import pytest


def test_swapping_leaves_phi_plus_between_the_end_nodes():
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.diag([1, -1]).astype(complex)
    phi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    state = np.kron(phi, phi).reshape(2, 2, 2, 2)
    total = 0.0
    for a, b in itertools.product(range(2), range(2)):
        pauli = np.linalg.matrix_power(x, a) @ np.linalg.matrix_power(z, b)
        bell = np.kron(np.eye(2), pauli) @ phi  # resultado de la medicion en los qubits 1,2
        ends = np.einsum("jk,ijkl->il", bell.conj().reshape(2, 2), state)
        probability = float(np.sum(np.abs(ends) ** 2))
        corrected = (ends / np.sqrt(probability)) @ pauli.T  # correccion local en el qubit 3
        total += probability
        assert probability == pytest.approx(0.25)
        assert abs(np.vdot(phi, corrected.ravel())) ** 2 == pytest.approx(1.0)
    assert total == pytest.approx(1.0)
