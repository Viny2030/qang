"""Tests for qang.sectors.reweight_sectors (§154)."""

import numpy as np
import pytest


def test_reweight_sectors_generalises_the_filter():
    from qang.sectors import filter_distribution, reweight_sectors

    rng = np.random.default_rng(3)
    p = rng.random(16)
    f, kept = filter_distribution(p, 4, 2)
    r, kept_r = reweight_sectors(p, 4, [0, 0, 1, 0, 0])
    assert np.allclose(f, r) and kept == pytest.approx(kept_r)
    target = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    r, _ = reweight_sectors(p, 4, target)
    w = np.array([bin(k).count("1") for k in range(16)])
    assert np.allclose(np.bincount(w, weights=r, minlength=5), target)


def test_stabilizer_shot_budget_matches_brute_force():
    """2026 context: the 0/1-knapsack behind arXiv:2607.01072 (optimal QED+PEC symmetry-check
    selection under a cost budget), checked exactly against brute force. Status: sin_verificar."""
    from itertools import combinations

    from qang.sectors import stabilizer_shot_budget

    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(1, 9))
        w = rng.uniform(0, 5, n)
        c = rng.integers(0, 6, n)
        budget = int(rng.integers(0, 15))
        chosen, got = stabilizer_shot_budget(w, c, budget)

        assert sum(c[i] for i in chosen) <= budget
        assert abs(sum(w[i] for i in chosen) - got) < 1e-9

        want = max(
            (sum(w[i] for i in combo)
             for k in range(n + 1)
             for combo in combinations(range(n), k)
             if sum(c[i] for i in combo) <= budget),
            default=0.0,
        )
        assert abs(got - want) < 1e-9


def test_stabilizer_shot_budget_validates_input():
    from qang.sectors import stabilizer_shot_budget

    with pytest.raises(ValueError):
        stabilizer_shot_budget([1.0, 2.0], [1], 5)  # mismatched lengths
    with pytest.raises(ValueError):
        stabilizer_shot_budget([1.0], [1], -1)  # negative budget
    with pytest.raises(ValueError):
        stabilizer_shot_budget([1.0], [-1], 5)  # negative cost
    with pytest.raises(ValueError):
        stabilizer_shot_budget([1.0] * 21, [1] * 21, 5)  # over exact_max_n


def test_stabilizer_shot_budget_matches_milp():
    """Independent mixed-integer check of the simplified knapsack reduction."""
    pytest.importorskip("scipy")
    from scipy.optimize import Bounds, LinearConstraint, milp

    from qang.sectors import stabilizer_shot_budget

    rng = np.random.default_rng(175002)
    worst = 0.0
    for _ in range(300):
        n = int(rng.integers(1, 13))
        w = rng.uniform(0, 5, n)
        c = rng.integers(0, 8, n).astype(float)
        budget = int(rng.integers(0, 30))

        chosen, got = stabilizer_shot_budget(w, c, budget)
        chosen_array = np.zeros(n)
        chosen_array[chosen] = 1.0
        assert float(c @ chosen_array) <= budget + 1e-12
        assert float(w @ chosen_array) == pytest.approx(got, abs=1e-12)

        result = milp(
            c=-w,
            integrality=np.ones(n),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(c, -np.inf, budget),
        )
        assert result.success, result.message
        want = -float(result.fun)
        worst = max(worst, abs(got - want))
        assert got == pytest.approx(want, abs=1e-9)
    assert worst < 1e-9


def test_stabilizer_shot_budget_validates_discrete_contract():
    from qang.sectors import stabilizer_shot_budget

    invalid_calls = [
        ([1.0, 2.0], [1, 1.5], 5),
        ([1.0], [1.9], 5),
        ([1.0], [1], 5.0),
        ([1.0], [1], 5.5),
        ([1.0], [1], True),
        ([1.0], [1], -1),
        ([1.0], [1], 5, 1.5),
        ([1.0], [1], 5, -1),
        ([1.0], [1], 5, True),
        ([1.0, float("nan")], [1], 5),
        ([1.0, float("inf")], [1], 5),
        ([[1.0]], [1], 5),
        ([1.0], [[1]], 5),
        ([1.0], [1, 1], 5),
    ]
    for args in invalid_calls:
        with pytest.raises(ValueError):
            stabilizer_shot_budget(*args)


def test_stabilizer_shot_budget_edge_cases_scaling_and_independence():
    from qang.sectors import stabilizer_shot_budget

    assert stabilizer_shot_budget([], [], 0, exact_max_n=0) == ([], 0.0)
    assert stabilizer_shot_budget([5.0, 3.0], [1, 1], 0)[0] == []
    assert sorted(stabilizer_shot_budget([5.0, 3.0, 2.0], [0, 0, 1], 0)[0]) == [0, 1]
    assert stabilizer_shot_budget([1.0, 1.0], [1, 1], 1)[1] == pytest.approx(1.0)

    w = [0.2, 0.5, 0.1, -1.0, 0.0]
    c = [1, 2, 1, 1, 0]
    base = stabilizer_shot_budget(w, c, 3)[1]
    scaled = stabilizer_shot_budget([2.0 * x for x in w], c, 3)[1]
    shifted_budget = stabilizer_shot_budget(w, c, 4)[1]
    assert scaled == pytest.approx(2.0 * base)
    assert shifted_budget >= base - 1e-12

    cost_scaled = stabilizer_shot_budget(w, [2 * x for x in c], 6)[1]
    assert cost_scaled == pytest.approx(base, abs=1e-12)

    # `exact_max_n`, `n`, `cost`, `budget`, `detected_weight` are the only inputs;
    # readout/in-sector/crosstalk/leakage/noise are not silently inferred.
    assert stabilizer_shot_budget(w, c, 3) == stabilizer_shot_budget(w, c, 3, exact_max_n=20)
