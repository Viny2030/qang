from __future__ import annotations

import math

import pytest

from qang import qbayes_noniid, qdemarc_rel, qestim_nonlinear, qneutrino_uhe, qtwostream
from qang.qga import qga_from_radians


def test_hierarchical_filter_tracks_two_drift_regimes():
    observations = [0.02 * sign + 0.01 * index for index, sign in enumerate((-1, -1, -1, 1, 1, 1), start=1)]
    means, variances, probabilities = qbayes_noniid.hierarchical_filter(
        observations,
        drift_mqg=0.02,
        switch_rate=0.5,
        process_sigma_mqg=0.005,
        observation_sigma_mqg=0.02,
    )
    assert len(means) == len(variances) == len(probabilities) == 6
    assert all(variance > 0.0 for variance in variances)
    assert all(0.0 <= probability <= 1.0 for probability in probabilities)
    assert probabilities[-1] > probabilities[0]
    halfwidth = qbayes_noniid.posterior_interval_mqg(means[-1], variances[-1])
    assert halfwidth > 0.0
    assert 0.0 <= qbayes_noniid.coverage_rate(means, [halfwidth] * len(means), means) <= 1.0
    assert qbayes_noniid.coverage_rate([0.0], [0.1], [0.05]) == 1.0
    assert qbayes_noniid.coverage_rate([0.0], [0.1], [0.2]) == 0.0


def test_entropy_derivatives_and_random_kept_bias_are_analytic():
    first, second, third = qestim_nonlinear.entropy_derivatives(0.0)
    assert first == 0.0
    assert second == pytest.approx(-1.0 / math.log(2.0))
    assert third == 0.0
    assert qestim_nonlinear.kept_inverse_moments(100, 1.0) == (0.01, 0.0001)
    inverse_mean, inverse_square = qestim_nonlinear.kept_inverse_moments(100, 0.3)
    assert inverse_mean > 1.0 / 100.0
    assert inverse_square > inverse_mean ** 2
    bias = qestim_nonlinear.entropy_bias_bits(0.0, 100, 1.0)
    assert bias == pytest.approx(-1.0 / (2.0 * math.log(2.0) * 100.0))
    assert qestim_nonlinear.entropy_corrected(0.0, 100, 1.0) > 1.0


def test_relativistic_front_reports_parameter_deficit():
    assert qdemarc_rel.eta_upper() == pytest.approx(math.log(2.0))
    assert qdemarc_rel.parameter_deficit() == pytest.approx(1.0 / 6.0)
    assert qdemarc_rel.composition_gap_qga(0.3, 0.4) == pytest.approx(0.0, abs=1e-12)
    assert qdemarc_rel.covariant_axiom_score(0.0, 0.0)
    assert qdemarc_rel.covariant_axiom_score(0.3, 0.4, 1e-12)
    assert qdemarc_rel.azimuth_blindness(0.0, 65536) == 0.0
    assert qdemarc_rel.rapidity_from_z(0.0) == 0.0
    assert qdemarc_rel.z_from_rapidity(0.0) == 0.0
    assert qga_from_radians(math.pi) == pytest.approx(500.0)


def test_two_stream_affine_reparameterization_has_zero_gain():
    reduction = qtwostream.entropy_reduction(1.0, 0.0, 0.5, 0.8)
    assert reduction < 0.0
    assert qtwostream.affine_gap(1.0, 0.0, 0.5, 0.8) == pytest.approx(0.0, abs=1e-12)
    assert qtwostream.affine_gap(1.0, 0.3, 2.0, 0.9, 0.2) == pytest.approx(0.0, abs=1e-12)
    assert qtwostream.two_stream_scalar(1.0, 0.0, 0.5, 1.0, 1.0) == pytest.approx((1.0, 0.0))
    channel = qtwostream.affine_bloch_channel(0.5, 0.8)
    total, polarization = qtwostream.apply_affine(channel, 1.0, 1.0)
    assert total == pytest.approx(0.9809674836071919)
    assert polarization == pytest.approx(0.9048374180359595)


def test_uhe_neutrino_front_is_not_resolvable():
    separation = qneutrino_uhe.separation_m(qneutrino_uhe.GPC_METERS, 1.0e18, 7.5e-5)
    assert separation == pytest.approx(1.15712918e-15, rel=1e-6)
    report = qneutrino_uhe.resolution_report(qneutrino_uhe.GPC_METERS, 1.0e18, 7.5e-5, 1.0e-10)
    assert not report["resolved"]
    assert report["target_m"] == 4.0e-8
    assert 0.0 <= report["qg_tau"] <= 1.0
    assert qneutrino_uhe.qg_tau_from_overlap(1.0) == 0.0
    assert qneutrino_uhe.qg_tau_from_overlap(0.0) == 1.0
    with pytest.raises(ValueError):
        qneutrino_uhe.qg_tau_from_overlap(1.1)
