from __future__ import annotations

import math

import pytest

from qang import measures as M
from qang.probability import pulse_error_milliqang
from qang.pulse_area import qg_sensitivity


def _milliqang(theta: float) -> float:
    return 1000.0 * math.cos(theta)


def _kappa_qg(theta: float) -> float:
    return 1000.0 * abs(math.cos(theta))


@pytest.mark.parametrize(
    "theta,expected_kappa",
    [
        (0.0, 1000.0),
        (math.pi / 2.0, 0.0),
        (math.pi, 1000.0),
        (3.0 * math.pi / 2.0, 0.0),
        (2.0 * math.pi, 1000.0),
    ],
)
def test_kappa_qg_formula_and_poles_equator(theta: float, expected_kappa: float) -> None:
    """κ_qg = |m''| = 1000 |cos θ|; m(θ)=1000 cos θ in m-qg."""
    assert _kappa_qg(theta) == pytest.approx(expected_kappa, abs=1e-12)
    h = 1e-3
    m2 = (_milliqang(theta + h) - 2.0 * _milliqang(theta) + _milliqang(theta - h)) / h**2
    assert abs(m2) == pytest.approx(expected_kappa, abs=1e-4)
    assert _kappa_qg(theta + 2.0 * math.pi) == pytest.approx(_kappa_qg(theta), abs=1e-12)
    assert _kappa_qg(-theta) == pytest.approx(_kappa_qg(theta), abs=1e-12)
    assert _kappa_qg(math.pi - theta) == pytest.approx(_kappa_qg(theta), abs=1e-12)


def test_kappa_qg_scaling_and_distinct_from_qg_kappa() -> None:
    # Same shape in qg/qga/m-qg; scale conversion cannot create a barren-plateau mitigation.
    theta = 0.3
    kappa = _kappa_qg(theta)
    assert kappa == pytest.approx(1000.0 * abs(math.cos(theta)))
    assert kappa != pytest.approx(1.0 / (math.log(2.0) * (1.0 - math.cos(theta) ** 2)))

    m_qg = _milliqang(theta)
    qg_z = m_qg / 1000.0
    assert qg_z == pytest.approx(math.cos(theta))
    assert m_qg == pytest.approx(1000.0 * qg_z)
    theta_qga = 1000.0 * theta / (2.0 * math.pi)
    assert (2.0 * math.pi / 1000.0) * theta_qga == pytest.approx(theta)


def test_gradient_variance_scaling_does_not_change_barren_plateau() -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from qang.qfisher import gradient_variance

    key = jax.random.PRNGKey(175002)
    P = 3
    samples = 80

    def loss(theta):
        return jnp.sum(jnp.cos(theta)) + jnp.sin(theta[0] * theta[1])

    base = gradient_variance(loss, P, key, samples=samples)
    scaled = gradient_variance(lambda theta: 2.0 * loss(theta), P, key, samples=samples)
    assert scaled == pytest.approx(4.0 * base, abs=1e-12)
    assert base >= 0.0
    # Unit rescaling Var_qga = (2π/1000)^2 Var_rad is checked in test_qfisher/book;
    # it cannot mitigate barren plateaus. Noise/mitigation evidence: test_barren_plateaus_qg_vs_theta.


def test_gradient_variance_qga_rad_rescaling() -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from qang.qfisher import gradient_variance

    key = jax.random.PRNGKey(175003)
    P = 3
    samples = 128
    rad_per_qga = 2.0 * math.pi / 1000.0

    def loss_rad(theta_rad):
        return jnp.sum(jnp.cos(theta_rad)) + jnp.sin(theta_rad[0] * theta_rad[1])

    def loss_qga(theta_qga):
        return loss_rad(rad_per_qga * theta_qga)

    theta_qga = jax.random.uniform(key, (samples, P), minval=0.0, maxval=1000.0)
    theta_rad = rad_per_qga * theta_qga
    g_rad = jax.vmap(jax.grad(loss_rad))(theta_rad)[:, 0]
    var_rad = float(jnp.var(g_rad))
    var_qga = gradient_variance(loss_qga, P, key, samples=samples)
    assert var_qga == pytest.approx(rad_per_qga**2 * var_rad, abs=1e-12)

    m = M.find("kappa_qg")
    assert m.status == "exacta"
    assert m.definition == r"$1000\,\lvert\cos\theta\rvert$"
    assert m.symbol == r"$\kappa_{qg}$"
    assert m.code == "qang.probability.pulse_error_milliqang"


def test_kappa_qg_second_order_amplitude_error_prediction() -> None:
    sigma = 1e-3
    for theta in (math.pi, 0.0, math.pi / 2.0):
        kappa = _kappa_qg(theta)
        shift = pulse_error_milliqang(theta, sigma)
        expected = 0.5 * theta**2 * sigma**2 * kappa
        if theta == math.pi / 2.0:
            assert shift == pytest.approx(0.0, abs=1e-12)
        elif theta == 0.0:
            assert shift == pytest.approx(0.0, abs=1e-12)
        else:
            assert shift == pytest.approx(expected, rel=1e-3)

    # qang.pulse_area.qg_sensitivity is dm/dθ / 1000 = -sinθ; it is not κ_qg.
    assert qg_sensitivity(0.0) == pytest.approx(0.0, abs=1e-12)
    assert qg_sensitivity(math.pi / 2.0) == pytest.approx(-1.0, abs=1e-12)
    assert qg_sensitivity(math.pi) == pytest.approx(0.0, abs=1e-12)


def test_kappa_compile_remains_unverified_without_defined_objective() -> None:
    proposal = M.find("kappa_compile")
    assert proposal.key == "kappa_compile"
    assert proposal.symbol[0] == r"compilación por $\kappa_{qg}$"
    assert proposal.symbol[1] == r"$\kappa_{qg}$ compilation"
    assert proposal.definition[0] == "mínima curvatura de llegada"
    assert proposal.definition[1] == "minimum arrival curvature"
    assert proposal.decision == ("mitigar mesetas estériles", "mitigate barren plateaus")
    assert proposal.status == "sin_verificar"
    assert proposal.evidence == ("sin prueba", "untested")
    assert proposal.code == ""
    with pytest.raises(ValueError):
        M.resolve(proposal)
    with pytest.raises(AttributeError):
        getattr(M, "kappa_compile")
