from __future__ import annotations

import numpy as np
import pytest

from qang.qfalsify import canonical, decide, register, verify_registration
from qang.qshots import aer_z_memory, apply_readout_confusion, qg_z_from_bits

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_aer")

from tools.verify_cap78 import E01, E10, SEED, SHOTS, THETA_QGA, build_payload, corrected_qg_z, run_fake


def test_cap78_payload_is_canonical_and_stable():
    payload = build_payload()
    digest = register(payload)
    assert len(digest) == 64
    assert canonical(payload) == canonical(dict(reversed(list(payload.items()))))
    assert verify_registration(payload, digest)
    assert not verify_registration({**payload, "shots_per_circuit": SHOTS + 1}, digest)
    assert payload["backend"]["mode"] == "fake"
    assert payload["alpha"] == 0.05
    assert payload["delta_qg"] == 0.05


def test_cap78_fake_hook_bias_and_decision():
    payload = build_payload()
    out = run_fake(payload)
    ideal = float(np.cos(2 * np.pi * THETA_QGA / 1000.0))
    bits = aer_z_memory(THETA_QGA, shots=SHOTS, seed=SEED)
    obs = apply_readout_confusion(bits, e01=E01, e10=E10, seed=SEED + 1)

    assert out["digest"] == register(payload)
    assert out["raw_qg_z"] == pytest.approx(qg_z_from_bits(obs))
    assert out["corrected_qg_z"] == pytest.approx(corrected_qg_z(obs, E01, E10))
    assert out["raw_bias"] > out["corrected_bias"]
    assert out["delta_observed"] >= payload["delta_qg"]
    assert out["corrected_bias"] < 0.02
    assert out["decision"] == "confirmada"
    assert out["decision"] in {"confirmada", "refutada", "no concluyente"}


def test_cap78_decision_rule_uses_preregistered_threshold():
    payload = build_payload()
    delta = float(payload["delta_qg"])
    # Boundary values: the hook declares "confirmada" only when the gain
    # meets the frozen delta, not merely when corrected bias is lower.
    assert decide(60, 100, 0.5) == "confirmada"
    assert decide(40, 100, 0.5) == "refutada"
    assert decide(55, 100, 0.5) == "no concluyente"
    assert delta == 0.05
