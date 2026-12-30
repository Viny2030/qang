import numpy as np
import pytest

from qang import qanomaly as A


def test_kernel_matches_cos_squared():
    a = np.array([[0.1, -0.4]])
    b = np.array([[0.5, 0.3]])
    assert A.fidelity_kernel(a, b)[0, 0] == pytest.approx(np.prod(np.cos((a - b) / 2) ** 2))
    assert A.fidelity_kernel(a, a)[0, 0] == pytest.approx(1.0)


def test_auc_and_detection():
    assert A.auc([0, 1, 2, 3], [0, 0, 1, 1]) == 1.0
    assert A.auc([1, 1], [0, 1]) == 0.5
    ref, test, y = A.make_data(0)
    assert A.auc(A.scores(A.fidelity_kernel(test, ref)), y) > 0.7
