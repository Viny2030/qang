"""Tests for experiments/p4_ham_learning_qg_sweep.py (simulation, no hardware)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "experiments" / "p4_ham_learning_qg_sweep.py"
spec = importlib.util.spec_from_file_location("p4_ham_learning", PATH)
hl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hl)


@pytest.fixture(scope="module")
def grid():
    return hl.build_grid()


def test_probabilities_without_couplings_are_independent_rabi():
    p = hl.probabilities(np.array([[0.0, 0.0]]))[0]
    assert p.shape == (len(hl.TIMES), 8) and np.allclose(p.sum(-1), 1.0)
    for k, t in enumerate(hl.TIMES):
        assert np.allclose(hl.moments(p[k])[:3], np.cos(2 * hl.FIELD * t))


def test_both_estimators_recover_j_from_exact_frequencies(grid):
    exact = hl.probabilities(np.array([hl.TRUTH]))[0]
    for name in ("ml", "moments"):
        assert hl.estimate(exact[None], 10_000, grid, name)[0] == pytest.approx(hl.TRUTH, abs=hl.STEP)


def test_ml_reaches_the_cramer_rao_bound_and_moments_do_not_beat_it(grid):
    r = hl.compare(shots=4000, trials=400, seed=7, grid=grid)
    assert r["ml"]["rmse"] == pytest.approx(r["crb"]["full"], rel=0.15)
    assert r["moments"]["rmse"] > 0.95 * r["ml"]["rmse"]
    assert r["crb"]["moments"] >= r["crb"]["full"]


def test_compare_is_reproducible(grid):
    kw = dict(shots=2000, trials=50, seed=3, grid=grid)
    assert hl.compare(**kw) == hl.compare(**kw)
