"""Tests for tools/verify_cap55.py (cap. 55, T17-T26)."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

pytest.importorskip("jax")  # verify_cap55 importa qang.qkd (extra jax)
import verify_cap55  # noqa: E402


def test_verify_cap55_runs_ok():
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "verify_cap55.py")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "verify_cap55: OK" in result.stdout
    assert "sin_qang_vs_con_qang_max_gap=0.000e+00" in result.stdout


def test_ten_topics_cover_t17_to_t26():
    rows = verify_cap55.verify()["rows"]
    assert [row[0] for row in rows] == [f"T{n}" for n in range(17, 27)]
    assert all(abs(sin - con) < 1e-12 for _t, _n, sin, con, *_ in rows)
    assert all(-1.0 <= row[4] <= 1.0 for row in rows)
    assert {row[0] for row in rows if row[6] == "no gain"} == {
        "T20",
        "T22",
        "T24",
        "T26",
    }


@pytest.mark.parametrize("topic", ["T20", "T22", "T24", "T26"])
def test_declared_no_gain_fronts(topic):
    rows = {row[0]: row for row in verify_cap55.verify()["rows"]}
    assert rows[topic][6] == "no gain"
