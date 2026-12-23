"""Tests for tools/verify_domain_tierra_e3.py (E3 / qang.qseismo)."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import verify_domain_tierra_e3 as vde  # noqa: E402


@pytest.fixture(scope="module")
def result():
    return vde.verify()


def test_verify_domain_tierra_e3_runs_ok():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "verify_domain_tierra_e3.py")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "verify_domain_tierra_e3: OK" in proc.stdout
    assert "seed=175004" in proc.stdout
    assert "sin_measured_gain" in proc.stdout


def test_exact_re_expression(result):
    assert result["total_gap"] == 0.0
    assert result["base_gap"] == 0.0
    assert result["identity_gap"] == 0.0
    assert result["sigma_gap"] == 0.0
    assert result["speed_gap"] == 0.0
    assert result["ricker_gap"] == 0.0
    assert result["budget_ok"] is True


def test_cfl_and_shot_budget(result):
    assert abs(result["cfl"] - 0.2) < 1e-12
    assert result["n_req"] == 7500


def test_sweep_statistics(result):
    errs, sin_errs, con_errs = result["errs"]
    assert len(errs) == len(vde.BIASES)
    assert sin_errs[0] == 0.0 and con_errs[0] == 0.0
    assert sin_errs[1] < sin_errs[2]
    assert abs(con_errs[1]) < abs(con_errs[2])
    sm, ss, sv = result["sigma_stats"]
    assert sm > 0.0 and ss > 0.0 and sv > 0.0
