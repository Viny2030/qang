from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("jax")

from qang.qfalsify import register  # noqa: E402
from tools.verify_regularized_energy_original import (  # noqa: E402
    HARDWARE_REQUIRED,
    PLACEHOLDER,
    REGISTRATION_REQUIRED,
    STATUS,
    classify_regularized_energy,
    hardware_ready,
    registration_digest,
    registration_template,
    run_synthetic_checks,
)


def test_verify_regularized_energy_original_synthetic_checks() -> None:
    n_total, failures = run_synthetic_checks()
    assert n_total > 0
    assert failures == []


def test_original_regularized_energy_remains_unverified() -> None:
    assert STATUS == "unverified"


def test_registration_template_is_incomplete_and_not_digested() -> None:
    template = registration_template()
    assert template["key"] == "regularized_energy"
    assert template["definition"] == "<H> + lambda_theta L_theta + lambda_phi L_phi"
    assert template["n_total"] is None
    assert template["n_control"] is None
    assert template["n_runs"] is None
    assert template["n_invalid"] is None
    assert template["n"] is None
    assert template["n_shots"] is None
    assert template["n_i"] is None
    assert template["n_pw0"] is None
    assert template["n_kept"] is None
    assert template["NA"] is None
    assert template["P_keep"] is None
    assert "mixed" not in template
    assert registration_digest(template) is None
    assert registration_digest({}) is None


def test_registration_digest_only_when_complete_and_placeholders_removed() -> None:
    payload = {key: f"value_{key}" for key in REGISTRATION_REQUIRED}
    assert registration_digest(payload) == register(payload)
    payload[REGISTRATION_REQUIRED[0]] = PLACEHOLDER
    assert registration_digest(payload) is None
    payload = {key: f"value_{key}" for key in REGISTRATION_REQUIRED}
    payload.pop(REGISTRATION_REQUIRED[-1])
    assert registration_digest(payload) is None


def test_hardware_gate_rejects_missing_and_placeholder_values() -> None:
    assert hardware_ready({}) is False
    assert hardware_ready({key: PLACEHOLDER for key in HARDWARE_REQUIRED}) is False
    assert hardware_ready({key: None for key in HARDWARE_REQUIRED}) is False


def test_classification_status_tokens_and_evidence_gate() -> None:
    assert classify_regularized_energy(0.3, 0.1, evidence_complete=False) == "unverified"
    assert classify_regularized_energy(0.3, 0.1, holm_rejected=True, evidence_complete=True) == "measured gain"
    assert classify_regularized_energy(0.05, 0.1, evidence_complete=True) == "no gain"
    assert classify_regularized_energy(-0.3, 0.1, holm_rejected=True, evidence_complete=True) == "against"
    assert classify_regularized_energy(regimes=["measured gain", "no gain"], evidence_complete=True) == "mixed"
    assert classify_regularized_energy(rejected=True, evidence_complete=True) == "not adopted"
    assert classify_regularized_energy(exact_identity=True, evidence_complete=True) == "exact"
    assert classify_regularized_energy(0.3, 0.1, holm_rejected=True, evidence_complete=True) != "measured_gain"
    assert classify_regularized_energy(0.05, 0.1, evidence_complete=True) != "no_gain"
    assert classify_regularized_energy(rejected=True, evidence_complete=True) != "not_adopted"


@pytest.mark.parametrize("invalid_token", ["measured_gain", "no_gain", "not_adopted"])
def test_invalid_status_tokens_not_emitted(invalid_token: str) -> None:
    template = registration_template()
    assert invalid_token not in template
