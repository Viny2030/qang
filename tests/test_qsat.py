import numpy as np
import pytest

from qang import qsat as S
from qang.qcolor import apply_readout

F = S.random_formula(6, 20, seed=3)


def test_correlator_expansion_matches_direct_count():
    p = S.run_qaoa(6, F, 90.0, 60.0)
    assert p.sum() == pytest.approx(1.0)
    assert S.expected_from_correlators(S.correlators(p, 6, F), F) == pytest.approx(p @ S.satisfied(6, F))


def test_uniform_state_satisfies_seven_eighths():
    p = S.run_qaoa(6, F, 0.0, 0.0)
    assert p @ S.satisfied(6, F) == pytest.approx(20 * 7 / 8)


def test_symmetric_readout_is_inverted():
    p = S.run_qaoa(6, F, 90.0, 60.0)
    noisy = apply_readout(p, 0.05, 0.05)
    fixed = S.correct_correlators(S.correlators(noisy, 6, F), 0.05)
    assert S.expected_from_correlators(fixed, F) == pytest.approx(p @ S.satisfied(6, F))
    assert not np.isclose(noisy @ S.satisfied(6, F), p @ S.satisfied(6, F))
