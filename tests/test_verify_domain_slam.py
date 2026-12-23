"""Tests for tools/verify_domain_slam.py (pre-registered quantum_slam hypothesis)."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

pytest.importorskip("jax")  # verify_domain_slam importa qang.integrations.jax
import verify_domain_slam as vds  # noqa: E402


@pytest.fixture(scope="module")
def result():
    return vds.verify()


def test_verify_domain_slam_runs_ok():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "verify_domain_slam.py")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "verify_domain_slam: OK" in proc.stdout
    assert "seed=175005" in proc.stdout
    assert "sin_measured_gain" in proc.stdout


def test_no_slam_domain_api(result):
    assert result["slam_api"] == []
    assert result["blindness_ok"] is True


def test_exact_toy_identities(result):
    assert result["total_gap"] < 1e-12
    assert result["search_gap"] == 0.0
    assert result["sector_gap"] == 0.0
    assert result["var_gap"] == 0.0
    assert result["filter_gap"] < 1e-12


def test_query_ratio_statistics(result):
    ratios, sin_q, con_q, k_opts = result["ratios"]
    assert ratios == [pytest.approx(s / c, rel=1e-12) for s, c in zip(sin_q, con_q)]
    assert k_opts == [12, 8, 7, 6]
    rm, rs, rv = result["ratio_stats"]
    assert rm > 0.0 and rs > 0.0 and rv > 0.0
