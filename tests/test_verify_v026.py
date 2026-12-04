from __future__ import annotations

from tools import verify_v026


def test_v026_preregistration_matches_frozen_hashes():
    assert verify_v026.verify_preregistration() == ["R01"]


def test_v026_fronts_confirm_all_topics():
    results = verify_v026.verify_fronts()
    assert set(results) == {"R01"}
    assert all("decision=confirmada" in result for result in results.values())
