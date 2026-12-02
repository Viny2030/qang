"""Deterministic property tests for the qang invariants (Phase A).

The suite is intentionally independent of optional quantum SDKs: every case
uses NumPy/math and a seeded ``numpy.random.default_rng``.  The registry in
``tools/audit_benchmark_schema.py`` names the invariants checked here, so an
experiment audit can cite stable IDs instead of prose.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import qang
from qang import algebra, complementarity, fisher, gradients, mixed, multiqubit, probability, qfalsify, qga, qthermo
from qang import qthermo_geom
from qang import sectors
from qang import statistics
from qang.core import _binary_entropy, qg_s_from_qg_z

ROOT = Path(__file__).resolve().parents[1]
MASTER_SEED = 20261202


def _load_tool(name: str):
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit_schema = _load_tool("audit_benchmark_schema")
check_translation = _load_tool("check_translation")


def rng_for(tag: str) -> np.random.Generator:
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return np.random.default_rng([MASTER_SEED, int.from_bytes(digest[:8], "big")])


def _unit_vector(rng: np.random.Generator, dim: int) -> np.ndarray:
    vector = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    return vector / np.linalg.norm(vector)


def _random_density(rng: np.random.Generator, dim: int = 2) -> np.ndarray:
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = matrix @ matrix.conj().T
    return rho / np.trace(rho)


def test_qg_core_entropy_and_bounds():
    rng = rng_for("QG-CORE")
    edge = np.array([-1.0, -0.999999, -0.5, 0.0, 0.5, 0.999999, 1.0])
    samples = np.concatenate([edge, rng.uniform(-1.0, 1.0, size=64)])
    for qg_z in samples:
        p0 = (1.0 + qg_z) / 2.0
        expected = 0.0 if p0 in (0.0, 1.0) else -(
            p0 * math.log2(p0) + (1.0 - p0) * math.log2(1.0 - p0)
        )
        assert qg_s_from_qg_z(float(qg_z)) == pytest.approx(expected, abs=1e-12)
        assert qg_s_from_qg_z(float(qg_z)) == pytest.approx(
            qg_s_from_qg_z(float(-qg_z)), abs=1e-12
        )
        assert 0.0 <= qg_s_from_qg_z(float(qg_z)) <= 1.0
        assert _binary_entropy(p0) == pytest.approx(expected, abs=1e-12)

    with pytest.raises(ValueError):
        qg_s_from_qg_z(1.0000001)
    with pytest.raises(ValueError):
        qang.Qang(1.2)


def test_qg_core_qga_and_probability_roundtrips():
    rng = rng_for("QG-CORE-roundtrip")
    for p0 in np.concatenate([[0.0, 0.25, 0.5, 0.75, 1.0], rng.uniform(0.0, 1.0, size=64)]):
        assert qga.p0_from_qga(qga.qga_from_p0(float(p0))) == pytest.approx(p0, abs=1e-10)
        reading = probability.readings_from_p0(float(p0))
        assert reading["p0"] == pytest.approx(p0)
        assert reading["qg_z"] == pytest.approx(2.0 * p0 - 1.0)
        assert reading["qg_s"] == pytest.approx(qg_s_from_qg_z(2.0 * p0 - 1.0), abs=1e-12)
        assert probability.p0_from_milliqang(probability.milliqang_from_p0(float(p0))) == pytest.approx(
            p0, abs=1e-12
        )

    for theta_qga in np.concatenate([[0.0, 250.0, 500.0], rng.uniform(0.0, 500.0, size=64)]):
        m = qga.milliqang_from_qga(float(theta_qga))
        assert qga.qga_from_milliqang(m) == pytest.approx(theta_qga, abs=1e-9)
        assert qga.qga_from_radians(qga.radians_from_qga(float(theta_qga))) == pytest.approx(
            theta_qga, abs=1e-12
        )

    for phi in rng.uniform(0.0, 2.0 * math.pi, size=64):
        azimuth = qga.azimuth_qga(math.cos(phi), math.sin(phi))
        expected = qga.qga_from_radians(phi) % 1000.0
        assert azimuth == pytest.approx(expected, abs=1e-9)

    for theta in rng.uniform(0.0, math.pi, size=64):
        qang_value = qang.Qang.from_angles(float(theta))
        assert qang_value.to_theta() == pytest.approx(theta, abs=1e-12)
        assert qang_value.milliqang == pytest.approx(1000.0 * math.cos(theta), abs=1e-9)


def test_qg_core_wilson_reading_intervals():
    rng = rng_for("QG-CORE-wilson")
    for n_shots in (1, 5, 17, 100, 1000):
        for _ in range(8):
            k0 = int(rng.integers(0, n_shots + 1))
            reading = probability.analyze(k0, n_shots)
            assert reading.qg_z[0] == pytest.approx(reading.qg_z[0])
            assert reading.qg_z[1] <= reading.qg_z[0] <= reading.qg_z[2]
            assert reading.p0[1] <= reading.p0[0] <= reading.p0[2]
            assert reading.qg_s[1] <= reading.qg_s[0] <= reading.qg_s[2]


def test_qg_mixed_density_and_povm_invariants():
    rng = rng_for("QG-MIX")
    for _ in range(64):
        psi = _unit_vector(rng, 2)
        rho = mixed.density_from_statevector(psi)
        assert mixed.is_valid_density_matrix(rho)
        assert mixed.purity(rho) == pytest.approx(1.0, abs=1e-12)
        assert mixed.von_neumann_entropy(rho) == pytest.approx(0.0, abs=1e-12)
        assert mixed.qg_z_density(rho) == pytest.approx(abs(psi[0]) ** 2 - abs(psi[1]) ** 2, abs=1e-12)

        rho_b = _random_density(rng)
        p = float(rng.uniform(0.0, 1.0))
        blended = mixed.mix(rho, rho_b, p)
        assert mixed.is_valid_density_matrix(blended)
        assert 0.5 - 1e-12 <= mixed.purity(blended) <= 1.0 + 1e-12
        assert 0.0 - 1e-12 <= mixed.von_neumann_entropy(blended) <= 1.0 + 1e-12
        assert mixed.qg_z_density(blended) == pytest.approx(
            p * mixed.qg_z_density(rho) + (1.0 - p) * mixed.qg_z_density(rho_b), abs=1e-12
        )

        z_povm = mixed.standard_z_povm()
        assert mixed.is_valid_povm(z_povm)
        probabilities = mixed.povm_outcome_probabilities(rho, z_povm)
        assert sum(probabilities) == pytest.approx(1.0, abs=1e-12)
        assert mixed.qg_s_povm(rho, z_povm) == pytest.approx(
            qg_s_from_qg_z(mixed.qg_z_density(rho)), abs=1e-12
        )

        trine = mixed.trine_povm()
        assert mixed.is_valid_povm(trine)
        entropy = mixed.qg_s_povm(rho_b, trine)
        assert 0.0 - 1e-12 <= entropy <= 1.0 + 1e-12


def test_qg_sector_filter_and_reweighting():
    rng = rng_for("QG-SECT")
    for n_qubits in (1, 2, 3, 4):
        weights = sectors.hamming_weights(n_qubits)
        expected = np.array([sum((index >> bit) & 1 for bit in range(n_qubits)) for index in range(2**n_qubits)])
        assert np.array_equal(weights, expected)
        probabilities = rng.random(2**n_qubits)
        probabilities /= probabilities.sum()
        for weight in range(n_qubits + 1):
            filtered, kept = sectors.filter_distribution(probabilities, n_qubits, weight)
            assert 0.0 <= kept <= 1.0
            assert np.all(filtered[weights != weight] == 0.0)
            if kept > 0.0:
                assert filtered.sum() == pytest.approx(1.0, abs=1e-12)

            delta = np.zeros(n_qubits + 1)
            delta[weight] = 1.0
            reweighted, measured = sectors.reweight_sectors(probabilities, n_qubits, delta)
            assert np.allclose(reweighted, filtered, atol=1e-12)
            assert measured == pytest.approx(kept, abs=1e-12)

        target = rng.random(n_qubits + 1)
        target /= target.sum()
        reweighted, _ = sectors.reweight_sectors(probabilities, n_qubits, target)
        assert reweighted.sum() == pytest.approx(1.0, abs=1e-12)
        masses = np.bincount(weights, weights=reweighted, minlength=n_qubits + 1)
        assert np.allclose(masses, target, atol=1e-12)


def test_qg_fisher_and_gradient_invariants():
    rng = rng_for("QG-FISH")
    for theta in rng.uniform(0.05, math.pi - 0.05, size=64):
        assert fisher.fisher_theta(float(theta)) == pytest.approx(1.0, abs=1e-9)
        a, b, c = rng.normal(size=3)
        shift = float(rng.uniform(0.05, 2.0))
        f = lambda t: a + b * math.cos(t) + c * math.sin(t)  # noqa: E731
        expected = -b * math.sin(theta) + c * math.cos(theta)
        assert fisher.shift_gradient(f, float(theta), shift) == pytest.approx(expected, abs=1e-12)

    for qg_z in rng.uniform(-0.999, 0.999, size=64):
        expected = 1.0 / (1.0 - qg_z * qg_z)
        assert fisher.fisher_qg(float(qg_z)) == pytest.approx(expected, abs=1e-12)
        assert gradients.qfi_qg(float(qg_z)) == pytest.approx(expected, abs=1e-12)
        n_shots = int(rng.integers(1, 2000))
        assert fisher.cramer_rao_qg(float(qg_z), n_shots) == pytest.approx(
            (1.0 - qg_z * qg_z) / n_shots, abs=1e-15
        )

    for theta in rng.uniform(0.0, math.pi, size=64):
        assert abs(gradients.jacobian(float(theta))) <= 1.0 + 1e-12
        assert math.isfinite(gradients.inverse_jacobian_clipped(float(theta), 0.05))
        assert abs(gradients.inverse_jacobian_clipped(float(theta), 0.05)) <= 20.0 + 1e-12
        assert math.isfinite(gradients.inverse_jacobian_tikhonov(float(theta), 0.05))
        assert 0.05 - 1e-12 <= gradients.pole_damping_factor(float(theta), 0.05) <= 1.0 + 1e-12

    for _ in range(64):
        qg_z = float(rng.uniform(-0.999, 0.999))
        q_new = gradients.natural_gradient_step_qg(qg_z, float(rng.normal()), float(rng.uniform(0.0, 0.1)))
        assert -1.0 <= q_new <= 1.0


def test_qg_geometry_and_complementarity():
    rng = rng_for("QG-GEOM")
    for _ in range(64):
        radius = float(rng.uniform(0.0, 1.0))
        direction = _unit_vector(rng, 3).real
        direction /= np.linalg.norm(direction)
        qg_x, qg_y, qg_z = radius * direction
        assert complementarity.duality_sum(float(qg_x), float(qg_y), float(qg_z)) == pytest.approx(
            radius * radius, abs=1e-12
        )
        assert complementarity.predictability(float(qg_z)) == pytest.approx(abs(qg_z))
        assert complementarity.visibility(float(qg_x), float(qg_y)) == pytest.approx(
            math.hypot(qg_x, qg_y)
        )
        entropy_sum = complementarity.entropic_sum(float(qg_z), float(qg_x))
        bound = complementarity.entropic_bound(float(qg_x), float(qg_y), float(qg_z))
        assert entropy_sum >= bound - 1e-12
        assert 0.0 - 1e-12 <= complementarity.von_neumann_entropy_bits(radius) <= 1.0 + 1e-12

    prefactor = (math.pi / 1000.0) ** 2
    for theta_qga in rng.uniform(0.0, 1000.0, size=64):
        g_theta, g_phi = qga.fubini_study_metric_qga(float(theta_qga))
        assert g_theta == pytest.approx(prefactor, abs=1e-15)
        assert g_phi == pytest.approx(prefactor * math.sin(qga.radians_from_qga(float(theta_qga))) ** 2, abs=1e-15)
        assert g_phi >= 0.0
    assert qga.FISHER_PER_QGA2 == pytest.approx(qga.fubini_study_metric_qga(0.0)[0] * 4.0)


def test_qg_thermo_and_geometry_invariants():
    rng = rng_for("QG-THERMO")
    for _ in range(64):
        qg_z = float(rng.uniform(-1.0, 1.0))
        delta_omega = float(rng.normal())
        expected = delta_omega**2 * (1.0 - qg_z * qg_z) / 4.0
        assert qthermo.work_variance_qg(delta_omega, qg_z) == pytest.approx(expected, abs=1e-12)

        beta = float(rng.uniform(0.0, 3.0))
        omega = float(rng.uniform(0.0, 4.0))
        radius = float(rng.uniform(abs(qg_z), 1.0))
        out = qthermo.heat_entropy_qg(beta, omega, qg_z, radius)
        thermal = math.tanh(0.5 * beta * omega)
        assert out["thermal_qg_z"] == pytest.approx(thermal)
        assert out["mean_heat"] == pytest.approx(0.5 * omega * (qg_z - thermal), abs=1e-12)
        assert out["var_heat"] == pytest.approx(
            0.25 * omega**2 * ((1.0 - qg_z * qg_z) + (1.0 - thermal * thermal)), abs=1e-12
        )
        assert out["relative_entropy"] >= -1e-12
        assert out["qg_s"] >= out["s_rho"] - 1e-12

        if radius > 0.0:
            assert qthermo.ergotropy_fraction_qga(qg_z, radius) == pytest.approx(
                (radius - qg_z) / (2.0 * radius), abs=1e-12
            )

        theta_qga = float(rng.uniform(0.0, 500.0))
        polar = qthermo_geom.thermodynamic_length_qga([0.0, theta_qga], radius)
        assert polar["angular_length_qga"] == pytest.approx(theta_qga, abs=1e-12)
        assert polar["length_qga"] == pytest.approx(radius * theta_qga, abs=1e-12)

        d_phi = float(rng.uniform(-500.0, 500.0))
        latitude = qthermo_geom.thermodynamic_length_qga([(theta_qga, 0.0), (theta_qga, d_phi)], radius)
        expected_length = radius * abs(d_phi) * abs(math.sin(qga.radians_from_qga(theta_qga)))
        assert latitude["length_qga"] == pytest.approx(expected_length, abs=1e-12)

        matrix = rng.normal(size=(2, 2))
        G = matrix @ matrix.T
        epsilon = float(rng.uniform(0.0, 0.1))
        radius2 = float(rng.uniform(0.0, 1.0))
        stability = qthermo_geom.stability_radius_qga(G, epsilon, radius2)
        lambda_max = float(np.linalg.eigvalsh(G)[-1])
        assert stability["lambda_max"] == pytest.approx(lambda_max, abs=1e-12)
        assert stability["radius_qga"] == pytest.approx(math.sqrt(epsilon / lambda_max), abs=1e-12)


def test_qg_multiqubit_entropy_correlation():
    bell = multiqubit.bell_state("phi_plus")
    assert multiqubit.per_qubit_qg_z(bell, 2) == pytest.approx([0.0, 0.0], abs=1e-12)
    assert multiqubit.marginal_qg_s(bell, 2) == pytest.approx([1.0, 1.0], abs=1e-12)
    assert multiqubit.joint_qg_s(bell, 2) == pytest.approx(0.5)
    assert multiqubit.qg_correlation(bell, 2) == pytest.approx(1.0, abs=1e-12)

    ghz = multiqubit.ghz_state(3)
    assert multiqubit.qg_correlation(ghz, 3) == pytest.approx(2.0, abs=1e-12)

    product = multiqubit.product_state([np.array([1.0, 0.0]), np.array([0.0, 1.0])])
    assert multiqubit.qg_correlation(product, 2) == pytest.approx(0.0, abs=1e-12)


def test_qg_hash_invariants():
    payload = {"b": [2, 3], "a": 1}
    canonical = audit_schema.canonical(payload)
    assert canonical == '{"a":1,"b":[2,3]}'
    digest = audit_schema.register(payload)
    assert digest == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert qfalsify.verify_registration(payload, digest)
    assert qfalsify.register({"a": 1, "b": [2, 3]}) == digest
    assert not qfalsify.verify_registration({"a": 2, "b": [2, 3]}, digest)
    assert qfalsify.decide(60, 100, 0.5) == "confirmada"
    assert qfalsify.holm((0.001, 0.03, 0.04)) == (True, False, False)


def test_qg_public_api_and_measure_catalogue():
    assert len(qang.__all__) == len(set(qang.__all__))
    for name in qang.__all__:
        assert hasattr(qang, name), name

    from qang import measures

    keys = [measure.key for measure in measures.CATALOG]
    assert len(keys) == len(set(keys))
    for measure in measures.CATALOG:
        assert measure.status in measures.STATUSES
        assert measure.family in measures.FAMILIES
        assert measure.symbol and measure.definition and measure.where
    assert measures.summary()["exacta"] > 0
    assert measures.summary()["sin_verificar"] > 0


def test_qg_invariant_registry_and_template():
    ids = audit_schema.invariant_ids()
    assert len(ids) == len(set(ids))
    assert set(audit_schema.INVARIANT_GROUPS) == {
        item["group"] for item in audit_schema.INVARIANTS
    }
    assert "qg-z-domain" in ids
    assert "work-variance" in ids
    assert "stability-radius" in ids
    assert "schema-template" in ids

    payload = audit_schema.template()
    assert audit_schema.validate(payload) == []
    assert payload["preregistration"]["canonical_sha256"] == audit_schema.register(
        payload["preregistration"]["prediction"]
    )
    assert audit_schema.template()["preregistration"]["canonical_sha256"] == payload["preregistration"]["canonical_sha256"]


def test_qg_schema_rejects_invalid_audits():
    payload = audit_schema.template()
    bad = copy.deepcopy(payload)
    bad["invariants"][0]["status"] = "bogus"
    assert any("status" in error for error in audit_schema.validate(bad))

    bad = copy.deepcopy(payload)
    bad["artifacts"].append({"name": "escape", "path": "../outside.json", "sha256": "0" * 64})
    assert any("relative path" in error for error in audit_schema.validate(bad))

    bad = copy.deepcopy(payload)
    bad["results"].append(
        {
            "invariant_id": "qg-z-domain",
            "status": "pass",
            "severity": "critical",
            "passed": False,
        }
    )
    bad["summary"] = audit_schema.summary_for(bad["results"])
    assert any("must be true" in error for error in audit_schema.validate(bad))

    bad = copy.deepcopy(payload)
    bad["environment"]["python"] = float("nan")
    assert any("NaN" in error for error in audit_schema.validate(bad))

    bad = copy.deepcopy(payload)
    bad["preregistration"]["canonical_sha256"] = "f" * 64
    assert any("canonical" in error or "match" in error for error in audit_schema.validate(bad))

    bad = copy.deepcopy(payload)
    bad["summary"]["total"] = 99
    assert any("summary.total" in error for error in audit_schema.validate(bad))


def test_qg_book_status_and_translation_token_rules():
    status = audit_schema.book_status()
    assert set(status) == set(audit_schema.BOOK_LANGS)
    for lang, entry in status.items():
        assert entry["status"] in audit_schema.BOOK_STATUSES
        assert entry["chapters"] >= 0
        assert 0 <= entry["stubs"] <= entry["chapters"]
        assert isinstance(entry["bibliography"], bool)
        assert entry["details"]
    assert status["es"]["status"] == "ok"
    assert status["en"]["status"] == "ok"

    source = "## 1.1 T\n\n```python\nx = 1  # comment\nprint('texto')\n```\n"
    translated = "## 1.1 T\n\n```python\nx = 1  # comentario\nprint('texto traducido')\n```\n"
    assert check_translation.python_logic(source) == check_translation.python_logic(translated)
    assert check_translation.sections(source) == check_translation.sections(translated)
    changed = translated.replace("x = 1", "x = 2")
    assert check_translation.python_logic(source) != check_translation.python_logic(changed)


def test_qg_reproducibility_contract():
    assert MASTER_SEED == audit_schema.MASTER_SEED
    first = rng_for("repro").normal(size=8)
    second = rng_for("repro").normal(size=8)
    assert np.array_equal(first, second)
    assert np.all(np.isfinite(first))
    assert statistics.p0_from_theta(0.0) == pytest.approx(1.0)
    assert statistics.var_qg_z_shot_noise(0.0, 10) == pytest.approx(0.0)
    expected_geodesic = abs(math.acos(0.3) - math.acos(-0.5)) / 2.0
    assert algebra.geodesic_distance(0.3, -0.5) == pytest.approx(expected_geodesic, abs=1e-12)
