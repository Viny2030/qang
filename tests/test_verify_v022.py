from __future__ import annotations

import pytest

pytest.importorskip("jax")
from tools import verify_v022


def test_v022_preregistration_matches_frozen_hashes():
    assert verify_v022.verify_preregistration() == ["T01", "T02", "T03", "T04"]


def test_v022_fronts_confirm_all_topics():
    results = verify_v022.verify_fronts()
    assert set(results) == {"T01", "T02", "T03", "T04"}
    assert all("decision=confirmada" in result for result in results.values())
