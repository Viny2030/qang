import numpy as np
import pytest

from qang.qaudit import batch_z, holm_mask, lag1_autocorr, prereg_with_code, q_statistic
from qang.qcurvature import branch_sign_step, condition_number, pulse_curvature_mqg, select_pair_min_curvature
from qang.qleakage_hetero import acceptance_fraction, hetero_filter_bias, t1_ratio_bias, zz_coherence_factor
from qang.qmitigation_alloc import mse_mqg, optimal_allocation, uniform_allocation, zne_variance, zne_weights


def test_zne_weights_and_variance():
    assert zne_weights([1, 2, 3]) == pytest.approx(np.array([3.0, -3.0, 1.0]))
    assert zne_variance(1.0, 0.0, [1, 2, 3]) == pytest.approx(19.0)
    assert zne_variance(1.0, 0.01, [1, 2, 3]) == pytest.approx(19.3)
    with pytest.raises(ValueError):
        zne_weights([1, 1, 2])


def test_allocation_and_mse():
    assert uniform_allocation(10, 3) == [4, 3, 3]
    assert optimal_allocation(100, [1, 4, 9], [1, 1, 1]) == [17, 33, 50]
    assert sum(optimal_allocation(97, [1, 4, 9], [2, 1, 3])) == 97
    assert mse_mqg(2.0, 3.0) == 11.0


def test_curvature_and_branch():
    assert pulse_curvature_mqg(0.0, 1.0, 2.0, 0.0, 1.0, 4.0) == pytest.approx(2.0)
    q, sign = branch_sign_step(0.9, 1, 0.2)
    assert q == pytest.approx(0.9) and sign == -1
    q, sign = branch_sign_step(-0.9, -1, -0.2)
    assert q == pytest.approx(-0.9) and sign == 1
    assert condition_number([[2.0, 0.0], [0.0, 1.0]]) == pytest.approx(2.0)
    assert select_pair_min_curvature([0, 1, 2, 3], [0, 1, 4, 9]) == 0


def test_leakage_helpers():
    filtered, bias, bound = hetero_filter_bias([0.7, 0.3], 0.02, 0.06)
    assert abs(filtered.sum() - 1.0) < 1e-12
    assert 0.0 <= bias <= bound
    assert bound == pytest.approx(0.0012 / 0.9212 / (1.0 + 0.0012 / 0.9212))
    _, worst, limit = hetero_filter_bias([1.0] + [0.0] * 9, 0.1, 0.1)
    assert worst == pytest.approx(limit) == pytest.approx(0.1)
    assert acceptance_fraction([0.25, 0.5, 0.25], [True, False, True]) == pytest.approx(0.5)
    assert zz_coherence_factor([0.5, 0.5]) == pytest.approx(0.5)
    assert t1_ratio_bias([1.0, 2.0, 3.0], 0.5) == pytest.approx(-0.04476505580245549)


def test_audit_helpers(tmp_path):
    z = batch_z([6, 8], [10, 10], p0=0.5)
    assert z[0] == pytest.approx(0.1 / np.sqrt(0.025))
    assert q_statistic([1.0, 2.0], [1.0, 1.0], [1.0, 1.0]) == pytest.approx(1.0)
    assert lag1_autocorr([1.0, 2.0, 3.0, 2.0, 1.0]) == pytest.approx(0.0)
    assert lag1_autocorr([1.0, 1.0, 1.0, 1.0]) == 0.0
    assert holm_mask([0.01, 0.04, 0.6], 0.05).tolist() == [True, False, False]
    code = tmp_path / "audit.py"
    code.write_text("x = 1\n", encoding="utf-8")
    digest, code_digest = prereg_with_code({"topic": "T08"}, str(code))
    assert len(digest) == 64 and len(code_digest) == 64
