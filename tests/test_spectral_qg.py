from __future__ import annotations

import numpy as np

from examples.spectral_qg import metrics, qg_s, rmse, spectral_smooth


def test_qg_s_poles_equator_and_mqg_scale() -> None:
    z = np.array([-1.0, 0.0, 1.0])
    assert np.allclose(qg_s(z), [0.0, 1.0, 0.0])
    assert np.isclose(rmse(1000 * z, np.zeros(3)), 1000 * rmse(z, np.zeros(3)))


def test_spectral_smooth_removes_high_frequency() -> None:
    n, dx = 128, 1.0 / 128
    x = np.arange(n) * dx
    low = np.sin(2 * np.pi * 3 * x)
    high = np.sin(2 * np.pi * 30 * x)
    smoothed, keep = spectral_smooth(low + high, 20.0, dx)
    assert keep.any() and not keep.all()
    assert np.sqrt(np.mean((smoothed - low) ** 2)) < 0.05
    assert np.sqrt(np.mean(((low + high) - low) ** 2)) > 0.5


def test_metrics_report_mqg_and_range() -> None:
    y = np.array([-1.0, 0.0, 1.0])
    report = metrics(y, y, np.array([True, True, True]))
    assert report["rmse"] == 0.0
    assert report["delta_m_qg_rmse"] == 0.0
    assert report["qg_s_est"] == report["qg_s_clean"]
    assert report["range_violation"] == 0.0
