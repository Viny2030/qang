"""Tests for tools/verify_domain_naturaleza.py (naturaleza N1-N4)."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

# Una llamada literal por paquete: qang.qarch no reconoce importorskip dentro de un bucle.
pytest.importorskip("jax")  # integraciones opcionales
pytest.importorskip("torch")
pytest.importorskip("pennylane")
import verify_domain_naturaleza as vdn  # noqa: E402


@pytest.fixture(scope="module")
def result():
    return vdn.verify()


def test_verify_domain_naturaleza_runs_ok():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "verify_domain_naturaleza.py")],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "verify_domain_naturaleza: OK" in proc.stdout
    assert "seed=175003" in proc.stdout
    assert "sin_measured_gain" in proc.stdout


def test_sin_qang_vs_con_qang_exact(result):
    assert result["total_gap"] < 1e-9
    n1 = result["n1"]
    assert max(n1[0], n1[1], n1[2], n1[3]) < 1e-9
    assert 0.0 <= n1[4] <= 1.0


def test_entropy_and_transition_identities(result):
    n2, n3 = result["n2"], result["n3"]
    assert max(n2[0].values()) < 1e-12
    assert max(n2[1].values()) < 1e-12
    assert n2[2] < 1e-12 and n2[3] < 1e-12
    assert max(n3) < 1e-12


def test_n2_bell_maximally_entangled(result):
    from qang import qscramble

    bell = result["n2"][4]
    assert abs(qscramble.renyi2_subsystem(bell, 2, 1) - 1.0) < 1e-12
    assert abs(qscramble.renyi2_subsystem(result["n2"][5], 2, 1)) < 1e-12


@pytest.mark.parametrize("name", ["bell", "prod", "generic"])
def test_n2_renyi_and_shannon_offsets(result, name):
    assert result["n2"][0][name] < 1e-12
    assert result["n2"][1][name] < 1e-12


def test_n4_kraus_and_geometric_phase(result):
    n4 = result["n4"]
    assert n4[0] < 1e-12 and n4[1] < 1e-12
    assert n4[2] < 1e-12 and n4[3] < 1e-12
    assert n4[6] < 1e-12
    assert 0.0 <= n4[4] <= 1.0
