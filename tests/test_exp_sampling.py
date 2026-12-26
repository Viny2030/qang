"""Los experimentos F1-F13 estiman fases a partir de conteos, no de un ruido impuesto."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import verify_exp_common as common  # noqa: E402


@pytest.mark.parametrize("signal", [0.0, 0.11, 0.25, 0.343, 0.5, 0.964])
def test_born_probabilities_of_the_circuit(signal: float) -> None:
    phi = 2.0 * math.pi * signal
    assert common.born_p0(signal, "X") == pytest.approx((1 + math.cos(phi)) / 2, abs=1e-12)
    assert common.born_p0(signal, "Y") == pytest.approx((1 + math.sin(phi)) / 2, abs=1e-12)


@pytest.mark.parametrize("signal", [0.0, 0.125, 0.343])
def test_spread_matches_binomial_shot_noise(signal: float) -> None:
    samples = common.noisy_phase_samples(signal, np.random.default_rng(1))
    error = (samples - 1000.0 * signal + 500.0) % 1000.0 - 500.0
    phi = 2.0 * math.pi * signal
    gain = 1.0 - common.E01 - common.E10
    offset = common.E10 - common.E01
    var_x = (1 - (gain * math.cos(phi) + offset) ** 2) / (common.SHOTS * gain**2)
    var_y = (1 - (gain * math.sin(phi) + offset) ** 2) / (common.SHOTS * gain**2)
    sigma_qga = 1000.0 / (2 * math.pi) * math.sqrt(math.sin(phi) ** 2 * var_x + math.cos(phi) ** 2 * var_y)
    assert np.std(error) == pytest.approx(sigma_qga, rel=0.12)
    assert abs(np.mean(error)) < 4 * sigma_qga / math.sqrt(common.N_ESTIMATES)


def test_a_wrong_prediction_is_not_confirmed() -> None:
    samples = common.noisy_phase_samples(0.25, np.random.default_rng(2))
    assert common.falsify_angular(250.0, samples)[0] == "confirmada"
    assert common.falsify_angular(260.0, samples)[0] == "refutada"
