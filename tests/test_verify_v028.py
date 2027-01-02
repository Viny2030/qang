"""The v028 preregistration, manifest and front verify."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_verify_v028():
    out = subprocess.run([sys.executable, str(ROOT / "tools" / "verify_v028.py")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "verify_v028: OK" in out.stdout
