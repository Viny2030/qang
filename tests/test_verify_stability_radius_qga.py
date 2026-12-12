from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qang.qfalsify import register  # noqa: E402
from tools.verify_stability_radius_qga import (  # noqa: E402
    C_QG_STATUS,
    PLACEHOLDER,
    REGISTRATION_REQUIRED,
    classify_stability_radius_qga,
    registration_digest,
    registration_template,
    run_synthetic_checks,
)


def test_verify_stability_radius_qga_synthetic_checks() -> None:
    n_total, failures = run_synthetic_checks()
    assert n_total > 0
    assert failures == []


def test_verify_stability_radius_qga_C_qg_remains_unverified() -> None:
    assert C_QG_STATUS == "unverified"


def test_registration_template_is_incomplete_and_not_digested() -> None:
    template = registration_template()
    assert any(template.get(key) in (None, "", PLACEHOLDER) for key in REGISTRATION_REQUIRED)
    assert registration_digest(template) is None
    assert template["metric"] == "gap_bound"
    assert template["key"] == "stability_radius_qga"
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
    assert not template.get("mixed", False)
    assert not template.get("measured_gain", False)
    assert not template.get("measured gain", False)


def test_registration_digest_only_when_complete_and_placeholders_removed() -> None:
    payload = {key: f"value_{key}" for key in REGISTRATION_REQUIRED}
    assert registration_digest(payload) == register(payload)

    payload[REGISTRATION_REQUIRED[0]] = PLACEHOLDER
    assert registration_digest(payload) is None


def test_registration_digest_rejects_missing_keys_and_null_values() -> None:
    payload = {key: f"value_{key}" for key in REGISTRATION_REQUIRED}
    payload.pop(REGISTRATION_REQUIRED[-1])
    assert registration_digest(payload) is None

    payload = {key: f"value_{key}" for key in REGISTRATION_REQUIRED}
    payload[REGISTRATION_REQUIRED[0]] = None
    assert registration_digest(payload) is None


@pytest.mark.parametrize("invalid_token", ["measured_gain", "no_gain", "not_adopted"])
def test_invalid_status_tokens_not_emitted(invalid_token: str) -> None:
    template = registration_template()
    assert invalid_token not in template


def test_classification_status_tokens_and_evidence_gate() -> None:
    assert classify_stability_radius_qga(0.3, 0.1, evidence_complete=False) == "unverified"
    assert classify_stability_radius_qga(0.3, 0.1, holm_rejected=True, evidence_complete=True) == "measured gain"
    assert classify_stability_radius_qga(0.05, 0.1, evidence_complete=True) == "no gain"
    assert classify_stability_radius_qga(-0.3, 0.1, holm_rejected=True, evidence_complete=True) == "against"
    assert classify_stability_radius_qga(regimes=["measured gain", "no gain"], evidence_complete=True) == "mixed"
    assert classify_stability_radius_qga(rejected=True, evidence_complete=True) == "not adopted"
    assert classify_stability_radius_qga(exact_identity=True, evidence_complete=True) == "exact"
    assert classify_stability_radius_qga(0.3, 0.1, holm_rejected=True, evidence_complete=True) != "measured_gain"
    assert classify_stability_radius_qga(0.3, -0.1, holm_rejected=True, evidence_complete=True) == "unverified"
    assert classify_stability_radius_qga(float("nan"), 0.1, holm_rejected=True, evidence_complete=True) == "unverified"
