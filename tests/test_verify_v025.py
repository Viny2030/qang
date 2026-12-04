from __future__ import annotations

from tools import verify_v025


def test_v025_preregistration_matches_frozen_hashes():
    assert verify_v025.verify_preregistration() == ["S01", "S02", "S03"]


def test_v025_fronts_confirm_all_topics():
    results = verify_v025.verify_fronts()
    assert set(results) == {"S01", "S02", "S03"}
    assert all("decision=confirmada" in result for result in results.values())
