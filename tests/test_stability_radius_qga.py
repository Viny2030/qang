from __future__ import annotations

import math

import numpy as np
import pytest

from qang import qthermo_geom as G


def _positive_matrix(rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(3, 3))
    return a @ a.T + np.eye(3)


def test_stability_radius_worst_direction_and_inside_ball() -> None:
    rng = np.random.default_rng(175002)
    metric = _positive_matrix(rng)
    epsilon = 0.03

    out = G.stability_radius_qga(metric, epsilon, r2=0.5)

    eigenvalues, eigenvectors = np.linalg.eigh(metric)
    worst_direction = eigenvectors[:, -1]
    delta_at_radius = out["radius_qga"] * worst_direction

    assert out["lambda_max"] == pytest.approx(eigenvalues[-1], abs=1e-12)
    assert out["radius_qga"] == pytest.approx(math.sqrt(epsilon / eigenvalues[-1]), abs=1e-12)
    assert out["epsilon"] == pytest.approx(epsilon)
    assert float(delta_at_radius @ metric @ delta_at_radius) == pytest.approx(epsilon, abs=1e-12)

    for scale in (0.0, 0.1, 0.5, 0.99, 1.0):
        random_direction = rng.normal(size=metric.shape[0])
        random_direction /= np.linalg.norm(random_direction)
        delta = scale * out["radius_qga"] * random_direction
        assert float(delta @ metric @ delta) <= epsilon * scale**2 + 1e-12
        assert float(delta @ metric @ delta) <= epsilon + 1e-12


def test_stability_radius_zero_flat_and_symmetric_inputs() -> None:
    epsilon = 0.02
    metric = np.array([[2.0, 0.25], [0.25, 1.0]])

    out = G.stability_radius_qga(metric, epsilon, r2=0.5)
    symmetric = G.stability_radius_qga(metric.T, epsilon, r2=0.5)
    antisymmetric_noise = np.array([[0.0, 3.0], [-3.0, 0.0]])
    symmetrized = G.stability_radius_qga(metric + antisymmetric_noise, epsilon, r2=0.5)

    assert symmetric == pytest.approx(out)
    assert symmetrized == pytest.approx(out)
    assert G.stability_radius_qga(metric, 0.0, r2=0.5)["radius_qga"] == pytest.approx(0.0)
    assert G.stability_radius_qga(np.zeros((2, 2)), epsilon, r2=0.0)["radius_qga"] == math.inf
    assert G.stability_radius_qga(metric, epsilon, r2=0.5) == G.stability_radius_qga(metric, epsilon, r2=1.0)


def test_stability_radius_scaling_epsilon_metric_and_qga_rad() -> None:
    rng = np.random.default_rng(175003)
    metric = _positive_matrix(rng)
    epsilon = 0.04
    factor = 3.5

    base = G.stability_radius_qga(metric, epsilon, r2=0.5)["radius_qga"]
    metric_scaled = G.stability_radius_qga(factor * metric, epsilon, r2=0.5)["radius_qga"]
    epsilon_scaled = G.stability_radius_qga(metric, factor * epsilon, r2=0.5)["radius_qga"]

    assert metric_scaled == pytest.approx(base / math.sqrt(factor), abs=1e-12)
    assert epsilon_scaled == pytest.approx(base * math.sqrt(factor), abs=1e-12)

    rad_per_qga = 2.0 * math.pi / 1000.0
    metric_rad = metric / rad_per_qga**2
    in_rad = G.stability_radius_qga(metric_rad, epsilon, r2=0.5)["radius_qga"]
    in_qga_from_rad = in_rad / rad_per_qga
    in_qga = G.stability_radius_qga(metric, epsilon, r2=0.5)["radius_qga"]
    assert in_qga_from_rad == pytest.approx(in_qga, abs=1e-12)


def test_stability_radius_one_qubit_poles_equator_and_polar_metric() -> None:
    r = 0.5
    epsilon = 0.01
    r2 = r * r
    g0 = (math.pi * r / 1000.0) ** 2
    radius_at_lambda_g0 = 1000.0 / (math.pi * r) * math.sqrt(epsilon)

    north_pole = G.stability_radius_qga(
        np.diag([g0, 0.0]), epsilon, r2=r2
    )
    south_pole = G.stability_radius_qga(
        np.diag([g0, 0.0]), epsilon, r2=r2
    )
    equator = G.stability_radius_qga(
        np.diag([g0, g0]), epsilon, r2=r2
    )

    assert north_pole["lambda_max"] == pytest.approx(g0)
    assert north_pole["radius_qga"] == pytest.approx(radius_at_lambda_g0)
    assert south_pole == pytest.approx(north_pole)
    assert equator["lambda_max"] == pytest.approx(g0)
    assert equator["radius_qga"] == pytest.approx(radius_at_lambda_g0)


@pytest.mark.parametrize("theta_qga", [0.0, 125.0, 250.0, 375.0, 500.0])
def test_local_bures_bound_against_explicit_one_qubit_fidelity(theta_qga: float) -> None:
    rad_per_qga = 2.0 * math.pi / 1000.0
    phi_qga = 0.3
    r2 = 1.0
    g0 = (math.pi / 1000.0) ** 2
    theta_rad = rad_per_qga * theta_qga
    metric = np.diag([g0, g0 * math.sin(theta_rad) ** 2])

    def psi(theta_qga_value: float, phi_qga_value: float) -> np.ndarray:
        theta = rad_per_qga * theta_qga_value
        phi = rad_per_qga * phi_qga_value
        return np.array(
            [math.cos(theta / 2.0), np.exp(1j * phi) * math.sin(theta / 2.0)],
            dtype=complex,
        )

    rng = np.random.default_rng(175002)
    h = 1e-2
    base = psi(theta_qga, phi_qga)
    for _ in range(32):
        direction = rng.normal(size=2)
        direction /= np.linalg.norm(direction)
        delta = h * direction
        fidelity = abs(np.vdot(base, psi(theta_qga + delta[0], phi_qga + delta[1]))) ** 2
        infidelity = 1.0 - fidelity
        quadratic = float(delta @ metric @ delta)
        assert infidelity <= quadratic + 1e-12

    # `r2` is validated but not rescaled; `metric` already contains the pure-state radius.
    assert r2 == 1.0


def test_stability_radius_numerical_psd_noise_can_only_tighten_radius() -> None:
    rng = np.random.default_rng(175004)
    metric = np.eye(3)
    noise = 0.01 * rng.normal(size=(3, 3))
    noisy_metric = metric + noise @ noise.T
    epsilon = 0.02

    clean = G.stability_radius_qga(metric, epsilon, r2=0.5)
    noisy = G.stability_radius_qga(noisy_metric, epsilon, r2=0.5)

    assert noisy["lambda_max"] >= clean["lambda_max"] - 1e-12
    assert noisy["radius_qga"] <= clean["radius_qga"] + 1e-12
    assert np.linalg.eigvalsh(noisy_metric)[0] >= -1e-12


def test_optional_c_qg_generalization_term_and_gap_bound() -> None:
    epsilon = 0.02
    n = 4
    n_shots = 1000
    qg_s = 0.5
    observable_norm = -1.5

    out = G.stability_radius_qga(
        np.eye(1),
        epsilon,
        r2=0.5,
        qg_s=qg_s,
        n=n,
        n_shots=n_shots,
        observable_norm=observable_norm,
    )

    c_qg = math.sqrt(n * qg_s * math.log(2.0) / (2.0 * n_shots))
    obs_norm = abs(observable_norm)
    assert out["generalization_term"] == pytest.approx(c_qg, abs=1e-12)
    assert out["length_bound"] == pytest.approx(2.0 * obs_norm * math.sqrt(epsilon), abs=1e-12)
    assert out["gap_bound"] == pytest.approx(2.0 * obs_norm * (math.sqrt(epsilon) + c_qg), abs=1e-12)

    no_observable = G.stability_radius_qga(
        np.eye(1), epsilon, r2=0.5, qg_s=qg_s, n=n, n_shots=n_shots
    )
    assert no_observable["generalization_term"] == pytest.approx(c_qg, abs=1e-12)
    assert no_observable["gap_bound"] is None
    assert no_observable["length_bound"] is None


def test_optional_c_qg_scaling_with_n_shots_n_and_qg_s() -> None:
    base_kwargs = {
        "G_qga": np.eye(1),
        "epsilon": 0.01,
        "r2": 0.5,
        "qg_s": 0.5,
        "n": 4,
        "n_shots": 1000,
        "observable_norm": 1.0,
    }

    base = G.stability_radius_qga(**base_kwargs)["generalization_term"]
    shots4 = G.stability_radius_qga(**{**base_kwargs, "n_shots": 4000})["generalization_term"]
    n16 = G.stability_radius_qga(**{**base_kwargs, "n": 16})["generalization_term"]
    entropy_scaled = G.stability_radius_qga(**{**base_kwargs, "qg_s": 0.75})["generalization_term"]

    assert base is not None
    assert shots4 == pytest.approx(base / 2.0, abs=1e-12)
    assert n16 == pytest.approx(base * 2.0, abs=1e-12)
    assert entropy_scaled == pytest.approx(base * math.sqrt(1.5), abs=1e-12)


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_shots": 0},
        {"n_shots": -1},
        {"n_shots": 10, "n": 0},
        {"n_shots": 10, "n": -1},
        {"n_shots": 10, "n": 1.5},
        {"n_shots": 10, "n": True},
        {"n_shots": 10, "qg_s": -0.1},
        {"n_shots": 10, "qg_s": 1.1},
    ],
)
def test_optional_c_qg_rejects_invalid_shots_n_and_qg_s(overrides: dict) -> None:
    params = {
        "G_qga": np.eye(1),
        "epsilon": 0.01,
        "r2": 0.5,
        "qg_s": 0.5,
    }
    params.update(overrides)
    with pytest.raises(ValueError):
        G.stability_radius_qga(**params)


def test_stability_radius_rejects_invalid_epsilon_metric_and_r2() -> None:
    with pytest.raises(ValueError):
        G.stability_radius_qga([[1.0]], -0.1, r2=0.5)
    with pytest.raises(ValueError):
        G.stability_radius_qga([[1.0]], 0.1, r2=-0.1)
    with pytest.raises(ValueError):
        G.stability_radius_qga([[1.0]], 0.1, r2=1.5)
    with pytest.raises(ValueError):
        G.stability_radius_qga([[1.0, 0.0], [0.0, -1.0]], 0.1, r2=0.5)
    with pytest.raises(ValueError):
        G.stability_radius_qga([[1.0, 0.0]], 0.1, r2=0.5)
