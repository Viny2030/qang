"""Tests for tools/verify_v027.py."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_verify_v027_runs_ok():
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "verify_v027.py")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "verify_v027: OK" in result.stdout
