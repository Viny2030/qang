"""Tests for tools/verify_domain_fluidos.py (fluidos F1-F4)."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

pytest.importorskip("jax")  # verify_domain_fluidos importa qang.integrations.jax
import verify_domain_fluidos as vdf  # noqa: E402


def test_verify_domain_fluidos_runs_ok():
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "verify_domain_fluidos.py")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "verify_domain_fluidos: OK" in result.stdout
    assert "seed=175002" in result.stdout
    assert "sin_measured_gain" in result.stdout


def test_sin_qang_vs_con_qang_exact():
    r = vdf.verify()
    assert r["total_gap"] < 1e-12
    assert r["fluid_gap"] < 1e-12
    assert r["f1_gap"] < 1e-12 and r["f1_p0_gap"] < 1e-12
    assert all(g < 1e-12 for g in r["f2"][:5])
    assert all(max(v) < 1e-12 for v in r["f3"].values())
    assert r["f4"][-1] < 1e-12


def test_kraus_closure_and_analytic_vorticity():
    r = vdf.verify()
    assert all(cp < 1e-12 for cp, _sag, _cfd in r["f3"].values())
    assert 0.0 < r["omega_gap"] < 20.0  # discretizacion, no identidad
    assert -1.0 <= r["fluid_con"]["qg_T"] <= 1.0
    assert -1.0 <= r["fluid_con"]["qg_p"] <= 1.0
    assert r["n_shots"] == 9844


@pytest.mark.parametrize("name", ["amplitude_damping", "phase_damping", "thermal_relaxation"])
def test_f3_channel_identity(name):
    assert vdf.verify()["f3"][name][1] < 1e-12
