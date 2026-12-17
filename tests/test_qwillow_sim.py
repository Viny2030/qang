from __future__ import annotations

import pytest
from qang.qwillow_sim import simulate_cirq_circuit_sector_filter


def test_simulate_cirq_circuit_sector_filter_matches_target() -> None:
    cirq = pytest.importorskip("cirq")
    q0, q1 = cirq.LineQubit.range(2)
    circ = cirq.Circuit(cirq.X(q0), cirq.measure(q0, q1, key="m"))
    out = simulate_cirq_circuit_sector_filter(
        circ, {"10", "01"}, repetitions=100, target_qg_z=-1.0, seed=7
    )
    assert out["n_shots_total"] == 100.0
    assert out["kept_fraction"] == 1.0
    assert out["qg_z_filtered"] == -1.0
    assert out["abs_err_with_qang"] == 0.0