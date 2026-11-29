from __future__ import annotations

from pathlib import Path

import pytest

from qang import qaudit, qprereg_v018, qprereg_v019
from qang.qfalsify import canonical, file_sha256, register, verify_registration_with_code


ROOT = Path(__file__).resolve().parents[1]


def test_v019_covers_all_twenty_six_fronts():
    assert qprereg_v019.topics() == tuple(f"T{index:02d}" for index in range(1, 27))
    for topic, payload in qprereg_v019.all_predictions().items():
        assert payload["program"] == "qang-v019"
        assert payload["topic"] == topic
        assert payload["direction"] in ("gain", "no_gain", "against")
        assert payload["control_offset_qga"] == 50
        assert payload["alpha"] == 0.05
        assert payload["seed"] == 172000 + int(topic[1:])


def test_v019_payloads_register_with_code_hash():
    code = str(ROOT / "qang" / "qprereg_v019.py")
    code_digest = file_sha256(code)
    for topic in qprereg_v019.topics():
        payload = qprereg_v019.prediction(topic)
        digest = register(payload)
        assert verify_registration_with_code(payload, code, digest, code_digest)
        assert isinstance(canonical(payload), str)


def test_v018_code_digest_remains_frozen():
    code = str(ROOT / "qang" / "qprereg_v018.py")
    assert file_sha256(code) == "599700e9abc781a6dfbe6c534b550e0aa55c92331e38d679e67867ab49b7cee7"
    assert qprereg_v018.prediction("T08")["expected_status"] == "exact"


def test_control_shift_and_artifact_guard():
    assert qaudit.control_shift_qga(950.0) == 0.0
    assert qaudit.control_shift_qga(10.0) == 60.0
    assert qaudit.effect_decision(0.1, 0.01, 0.05, 0.0) == "confirmada"
    assert qaudit.effect_decision(0.1, 0.01, 0.05, 0.06) == "artefacto"
    assert qaudit.effect_decision(0.0, 0.01, 0.05, 0.0, "no_gain") == "confirmada"
    assert qaudit.effect_decision(-0.1, 0.01, 0.05, 0.0, "against") == "confirmada"


def test_audit_chain_is_order_sensitive_and_deterministic():
    first = {"topic": "T08", "k": 1}
    second = {"topic": "T08", "k": 2}
    chain = qaudit.audit_chain([first, second])
    assert len(chain) == 64
    assert chain == qaudit.audit_chain([first, second])
    assert chain != qaudit.audit_chain([second, first])
    assert chain != qaudit.audit_chain([first])


def test_subbinomial_flag_detects_underdispersion():
    assert qaudit.subbinomial_flag(0, 100)
    assert not qaudit.subbinomial_flag(50, 100)
    with pytest.raises(ValueError):
        qaudit.subbinomial_flag(101, 100)
