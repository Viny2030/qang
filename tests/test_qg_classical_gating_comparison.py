from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from examples.qg_classical_gating_comparison import (  # noqa: E402
    CosSigmoidGate,
    SigmoidGate,
    gate,
    run_one,
)


def test_cos_sigmoid_gate_bounded_zero_and_saturation() -> None:
    activation = CosSigmoidGate()
    x = torch.tensor([-100.0, -1.0, 0.0, 1.0, 100.0])
    y = activation(x)

    assert torch.all(y >= -1.0)
    assert torch.all(y <= 1.0)
    assert y[2].item() == pytest.approx(0.0, abs=1e-7)
    assert y[0].item() == pytest.approx(1.0, abs=1e-5)
    assert y[-1].item() == pytest.approx(-1.0, abs=1e-5)


def test_cos_sigmoid_gate_derivative_at_zero() -> None:
    x = torch.tensor(0.0, requires_grad=True)
    CosSigmoidGate()(x).backward()
    assert x.grad.item() == pytest.approx(-math.pi / 4.0, abs=1e-6)


def test_gate_names() -> None:
    assert isinstance(gate("tanh"), torch.nn.Tanh)
    assert isinstance(gate("sigmoid"), SigmoidGate)
    assert isinstance(gate("cos_sigmoid_qg"), CosSigmoidGate)
    with pytest.raises(ValueError):
        gate("unknown")


def test_minimal_one_epoch_smoke_and_metrics() -> None:
    result = run_one("cos_sigmoid_qg", seed=0, epochs=1, width=8)
    assert set(result) == {
        "accuracy",
        "saturation",
        "grad_var_init",
        "grad_norm_final",
        "seconds",
        "train_loss",
    }
    assert 0.0 <= result["accuracy"] <= 1.0
    assert 0.0 <= result["saturation"] <= 1.0
    assert result["grad_var_init"] >= 0.0
    assert result["grad_norm_final"] >= 0.0
    assert result["seconds"] >= 0.0
