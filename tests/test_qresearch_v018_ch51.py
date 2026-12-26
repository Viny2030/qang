import numpy as np
import pytest

from qang.qbayes_noniid import ar1_effective_n, coverage_halfwidth_mqg, drift_bias_mqg, drift_interval_mqg
from qang.qconcentration import haar_exceedance, levy_tail, moment_ratio, tail_exponent
from qang.qestim_nonlinear import acceptance_fisher, binary_entropy, delta_bias, delta_method_var, fisher_efficiency
from qang.qgeom_sector import (
    azimuth_fisher_z,
    induced_metric_rbs,
    sector_dimension,
    transverse_fisher_qga,
    z_fisher_polar,
)


def test_ar1_effective_n():
    assert ar1_effective_n(0.0, 1000) == 1000.0
    assert ar1_effective_n(0.5, 1000) == pytest.approx(333.7783711615487)
    assert ar1_effective_n(0.5, 1000) < ar1_effective_n(0.0, 1000)
    with pytest.raises(ValueError):
        ar1_effective_n(1.0, 1000)


def test_drift_interval():
    assert drift_bias_mqg(2.0, 5) == 4.0
    assert coverage_halfwidth_mqg(1.0, 65536) == pytest.approx(0.007656109314609584)
    baseline = drift_interval_mqg(1.0, 0.0, 65536, 0.0, 1)
    correlated = drift_interval_mqg(1.0, 0.5, 65536, 2.0, 5)
    assert correlated > baseline
    assert correlated == pytest.approx(4.013260567982539)


def test_delta_method_and_entropy():
    assert delta_method_var([2.0], [[0.25]]) == pytest.approx(1.0)
    assert delta_bias([[2.0]], [[0.25]]) == pytest.approx(0.25)
    assert fisher_efficiency([[4.0]], [[0.25]]) == pytest.approx(1.0)
    assert binary_entropy(0.5) == pytest.approx(1.0)
    assert binary_entropy(0.0) == 0.0
    assert acceptance_fisher(0.25, 0.5) == pytest.approx(4.0 / 3.0)


def test_sector_metric_and_fisher():
    assert sector_dimension(4, 2) == 6
    polar, azimuthal = induced_metric_rbs(250.0, 4, 2)
    assert polar > 0.0 and azimuthal == pytest.approx(polar)
    assert z_fisher_polar(0.0, 100) == pytest.approx(100.0)
    assert z_fisher_polar(0.5, 100) == pytest.approx(133.33333333333334)
    assert z_fisher_polar(1.0, 100) == np.inf
    assert azimuth_fisher_z(250.0, 1000) == 0.0
    assert transverse_fisher_qga(250.0, 1000) > transverse_fisher_qga(0.0, 1000)


def test_concentration_measures():
    assert levy_tail(1.0, 1.0) == pytest.approx(0.6826894921370859)
    assert levy_tail(100.0, 1.0) < levy_tail(1.0, 1.0)
    assert levy_tail(0.0, 1.0) == 1.0
    assert haar_exceedance([0.1, 0.5, 0.9], 0.5) == pytest.approx(1.0 / 3.0)
    assert moment_ratio(np.ones(4), 2.0) == pytest.approx(1.0)
    rng = np.random.default_rng(7)
    uniform = rng.uniform(1e-6, 1.0 - 1e-6, 20000)
    sample = (1.0 - uniform) ** (-1.0 / 1.4)
    assert tail_exponent(sample, 0.1) == pytest.approx(1.4, rel=0.15)
