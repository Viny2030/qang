"""Tests for experiments/p3_hom_swap_qg_sweep.py (simulation, no hardware)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "experiments" / "p3_hom_swap_qg_sweep.py"
spec = importlib.util.spec_from_file_location("p3_hom_swap", PATH)
hom = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hom)


@pytest.mark.parametrize("m", [0.0, 0.5, 1.0])
def test_coincidence_limits(m):
    assert hom.coincidence_probability(m, tau=0.0) == pytest.approx((1 - m) / 2)
    assert hom.coincidence_probability(m, tau=50.0) == pytest.approx(0.5)


def test_swap_circuit_ancilla_reads_the_overlap():
    pytest.importorskip("qiskit")
    x, y = np.array([0.6, 0.8]), np.array([1.0, 0.0])
    assert hom.swap_circuit_qg(x, y) == pytest.approx(0.36)


def test_both_estimators_are_exact_without_noise_or_sampling():
    taus = hom.DELAYS
    p = hom.coincidence_probability(0.7, taus)
    assert hom.direct_visibility(float(hom.coincidence_probability(0.7, 0.0))) == pytest.approx(0.7)
    v, tau0 = hom.fit_dip(taus, p)
    assert v == pytest.approx(0.7) and tau0 == pytest.approx(0.0, abs=1e-9)


def test_readout_correction_removes_the_bias():
    e01, e10 = 0.03, 0.02
    p = float(hom.coincidence_probability(0.7, 0.0))
    read = p * (1 - e10) + (1 - p) * e01
    assert hom.direct_visibility(read) != pytest.approx(0.7, abs=0.01)
    assert hom.direct_visibility(read, e01, e10) == pytest.approx(0.7)


def test_direct_reading_is_biased_when_the_dip_is_misaligned():
    r = hom.compare(0.9, shots=13000, trials=200, tau0=0.5, seed=7)
    assert abs(r["direct"]["bias"]) > 0.15
    assert abs(r["fit"]["bias"]) < 0.02


def test_compare_is_reproducible_and_matches_binomial_std():
    r = hom.compare(0.9, shots=13000, trials=2000, seed=7)
    assert r == hom.compare(0.9, shots=13000, trials=2000, seed=7)
    assert r["direct"]["std"] == pytest.approx(np.sqrt((1 - 0.81) / 13000), rel=0.1)
    assert r["direct"]["std"] < r["fit"]["std"]


def test_three_chosen_delays_beat_the_uniform_scan_and_stay_unbiased():
    kw = dict(shots=13000, trials=2000, tau0=0.5, seed=7)
    uniform = hom.compare(0.9, **kw)["fit"]
    three = hom.compare(0.9, delays=hom.THREE_DELAYS, weights=hom.THREE_WEIGHTS, **kw)["fit"]
    assert three["std"] < 0.7 * uniform["std"] and abs(three["bias"]) < 0.01
