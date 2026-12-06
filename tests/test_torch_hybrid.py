from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pennylane")

from qang.integrations.torch_hybrid import QangFewShotTorch, QangPrototypeTorch  # noqa: E402


def test_qang_few_shot_torch_shapes_backward_and_milliqang() -> None:
    torch.manual_seed(175002)
    n_features = 3
    x = torch.randn(4, n_features, dtype=torch.float64)
    model = QangFewShotTorch(n_features=n_features, output_dim=1, layers=1, qang=True, t1=0.0)

    readout = model.readout(x)
    milliqang = model.milliqang(x)
    out = model(x)

    assert readout.shape == (4, n_features + 1)
    assert milliqang.shape == (4, n_features + 1)
    assert out.shape == (4, 1)
    assert torch.allclose(milliqang, 1000.0 * readout)
    assert torch.isfinite(out).all()

    loss = out.sum()
    loss.backward()
    assert model.head.weight.grad is not None
    assert torch.isfinite(model.head.weight.grad).all()


def test_qang_prototype_torch_nearest_prototype() -> None:
    torch.manual_seed(175002)
    n_features = 3
    support_x = torch.randn(4, n_features, dtype=torch.float64)
    support_y = torch.tensor([0, 0, 1, 1])
    x = torch.randn(4, n_features, dtype=torch.float64)

    model = QangPrototypeTorch(n_features=n_features, layers=1, qang=True, t1=0.0)
    prototypes = model.prototypes(support_x, support_y)
    scores = model(x)

    assert prototypes.shape == (2, n_features + 1)
    assert scores.shape == (4, 2)
    assert torch.isfinite(scores).all()

    scores_from_call = model(x, support_x=support_x, support_y=support_y)
    assert scores_from_call.shape == (4, 2)
