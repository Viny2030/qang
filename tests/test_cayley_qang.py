from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from examples.cayley_qang import (  # noqa: E402
    CayleyAdapterQangAudit,
    CayleyBlock4,
    cayley_Q,
    mqg_shot_deviation,
    qg_s,
)


def test_cayley_Q_is_orthogonal_and_zero_is_identity() -> None:
    k = torch.tensor([0.2, -0.1, 0.3, 0.4, -0.2, 0.15], dtype=torch.float64)
    Q = cayley_Q(k)
    assert torch.allclose(Q.T @ Q, torch.eye(4, dtype=Q.dtype), atol=1e-12)
    assert torch.allclose(cayley_Q(torch.zeros(6, dtype=Q.dtype)), torch.eye(4, dtype=Q.dtype))
    assert k.numel() == 6


def test_cayley_block_identity_at_zero() -> None:
    block = CayleyBlock4()
    x = torch.tensor([0.1, -0.2, 0.3, 0.4])
    assert torch.allclose(block(x), x)


def test_qg_s_and_mqg_shot_deviation() -> None:
    assert torch.allclose(qg_s(torch.tensor([-1.0, 0.0, 1.0])), torch.tensor([0.0, 1.0, 0.0]))
    n_shots = 1000
    report = mqg_shot_deviation(torch.tensor(0.3), n_shots)
    assert torch.isclose(report["m_qg_ideal"], torch.tensor(300.0, dtype=torch.float64))
    assert torch.isclose(report["delta_m_qg"], report["m_qg_est"] - report["m_qg_ideal"])
    assert torch.isclose(report["sigma_m_pred"], torch.tensor(1000 * (1 - 0.3**2) ** 0.5 / n_shots**0.5, dtype=torch.float64))
    assert int(report["n_shots"]) == n_shots


def test_mqg_shot_deviation_rejects_invalid_input() -> None:
    with pytest.raises(ValueError):
        mqg_shot_deviation(torch.tensor(1.1), 100)
    with pytest.raises(ValueError):
        mqg_shot_deviation(torch.tensor(0.0), 0)


def test_cayley_adapter_audit_does_not_change_output() -> None:
    adapter = CayleyBlock4()
    audit = CayleyAdapterQangAudit(adapter, lambda y: torch.tanh(y[..., 0]), n_shots=1000)
    x = torch.tensor([0.1, -0.2, 0.3, 0.4])
    y, report = audit.audit_forward(x)
    assert torch.allclose(y, adapter(x))
    assert "delta_m_qg" in report
