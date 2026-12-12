"""Cayley 4x4 block + fail-closed qang one-qubit shot diagnostic."""
from __future__ import annotations

import torch

from qang.core import MILLIQANG_PER_QANG


def cayley_Q(k: torch.Tensor) -> torch.Tensor:
    """4x4 real orthogonal Q=(I-K/2)(I+K/2)^{-1}; k has six entries."""
    z = k.new_zeros(())
    K = torch.stack(
        [
            torch.stack([z, k[0], k[1], k[2]]),
            torch.stack([-k[0], z, k[3], k[4]]),
            torch.stack([-k[1], -k[3], z, k[5]]),
            torch.stack([-k[2], -k[4], -k[5], z]),
        ]
    )
    identity = torch.eye(4, dtype=k.dtype, device=k.device)
    return (identity - K / 2) @ torch.linalg.inv(identity + K / 2)


class CayleyBlock4(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.k = torch.nn.Parameter(torch.zeros(6))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ cayley_Q(self.k).T


def qg_s(qg_z: torch.Tensor) -> torch.Tensor:
    p0, p1 = (1 + qg_z) / 2, (1 - qg_z) / 2
    p0c, p1c = p0.clamp(1e-12, 1), p1.clamp(1e-12, 1)
    return torch.where(p0 > 0, -p0 * p0c.log2(), 0.0) + torch.where(
        p1 > 0, -p1 * p1c.log2(), 0.0
    )


def mqg_shot_deviation(qg_z_ideal: torch.Tensor, n_shots: int) -> dict[str, torch.Tensor]:
    """One-qubit Z shot audit. Input is ideal qg_Z in [-1,1], not arbitrary LLM output."""
    if n_shots < 1:
        raise ValueError("n_shots must be positive")
    qg_z_ideal = torch.as_tensor(qg_z_ideal, dtype=torch.float64)
    if torch.any((qg_z_ideal < -1) | (qg_z_ideal > 1)):
        raise ValueError("qg_z_ideal must lie in [-1,1]")

    p0 = (1 + qg_z_ideal) / 2
    n = torch.full_like(p0, float(n_shots))
    k0 = torch.binomial(n, p0)  # k0 ~ Binomial(N,p0); output-0 count
    qg_z_est = 2 * k0 / n_shots - 1
    mqg_ideal = MILLIQANG_PER_QANG * qg_z_ideal
    mqg_est = MILLIQANG_PER_QANG * qg_z_est
    return {
        "m_qg_ideal": mqg_ideal,
        "m_qg_est": mqg_est,
        "delta_m_qg": mqg_est - mqg_ideal,
        "sigma_m_pred": MILLIQANG_PER_QANG * torch.sqrt((1 - qg_z_ideal**2) / n_shots),
        "qg_s_ideal": qg_s(qg_z_ideal),
        "qg_s_est": qg_s(qg_z_est),
        "n_shots": torch.full_like(qg_z_ideal, n_shots),
    }


class CayleyAdapterQangAudit(torch.nn.Module):
    """Wrap any CayleyAdapter; to_qg_z must explicitly map output to bounded qg_Z."""

    def __init__(self, adapter: torch.nn.Module, to_qg_z, n_shots: int) -> None:
        super().__init__()
        self.adapter = adapter
        self.to_qg_z = to_qg_z
        self.n_shots = n_shots

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapter(x)

    def audit_forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        y = self.adapter(x)
        qg_z_ideal = self.to_qg_z(y).clamp(-1, 1)
        return y, mqg_shot_deviation(qg_z_ideal, self.n_shots)


if __name__ == "__main__":
    torch.manual_seed(175002)
    adapter = CayleyBlock4()
    Q = cayley_Q(adapter.k.detach())
    print("orthogonality_error", float((Q.T @ Q - torch.eye(4, dtype=Q.dtype)).abs().max()))
    audit = CayleyAdapterQangAudit(adapter, lambda y: torch.tanh(y[..., 0]), n_shots=1000)
    x = torch.tensor([0.1, -0.2, 0.3, 0.4], dtype=torch.float32)
    _, report = audit.audit_forward(x)
    print("delta_m_qg", float(report["delta_m_qg"].detach().reshape(-1)[0]))
