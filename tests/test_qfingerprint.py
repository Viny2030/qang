import numpy as np
import pytest

from qang import qfingerprint as F


def test_overlap_matches_brute_force():
    g = F.random_code(5, 32, seed=1)
    h = [(-1.0) ** F.codeword(g, x) / np.sqrt(32) for x in range(32)]
    brute = max(abs(h[a] @ h[b]) for a in range(32) for b in range(a))
    assert F.max_overlap(g) == pytest.approx(brute)


def test_acceptance_limits():
    assert F.accept_probability(1.0, 32) == pytest.approx(1.0)
    assert F.accept_probability(0.0, 32) == pytest.approx(0.5)
    assert F.accept_probability(1.0, 32, v=0.9) < 1.0
    assert F.accept_probability(1.0, 32, e01=0.02) == pytest.approx(0.98)
    assert F.rounds_needed(0.5, 32) > 0 and F.qubits(32, 3) == 30
    with pytest.raises(ValueError):
        F.accept_probability(0.0, 32, v=2.0)
