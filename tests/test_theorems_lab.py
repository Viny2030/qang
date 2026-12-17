from __future__ import annotations

import pytest


def test_theorems_lab_cirq_bridge() -> None:
    pytest.importorskip("cirq")
    from qang.theorems_lab import run_all_theorems_cirq

    out = run_all_theorems_cirq(seed=42)
    assert out["regime_status"] == "simulated / unverified on real hardware"
    assert 0.0 < out["banach_tarski"]["kept_fraction"] <= 1.0
    assert out["banach_tarski"]["with_qang_abs_err"] <= out["banach_tarski"]["without_qang_abs_err"]
    assert out["brouwer"]["with_qang_final_err"] <= out["brouwer"]["without_qang_final_err"]
    assert "godel" in out["companion"]
