import math
import pytest

from qang.qwillow_sim import (
    p0_to_qg_z,
    qg_z_to_milliqang,
    shot_sigma_milliqang,
    simulate_t1_and_sector_filter,
    t1_damping_milliqang_shift,
)


def test_conversions_and_identities():
    assert p0_to_qg_z(0.75) == pytest.approx(0.5)
    assert qg_z_to_milliqang(0.5) == pytest.approx(500.0)
    assert shot_sigma_milliqang(0.5, 1000) == pytest.approx(1000.0 / math.sqrt(1000))


def test_t1_damping_shift():
    assert t1_damping_milliqang_shift(0.5, 0.0, 80.0) == pytest.approx(0.0)
    assert t1_damping_milliqang_shift(0.5, 0.2, 80.0) < 0.0


def test_sector_filter_improves_valid_sector():
    # Subespacio de peso 1: {"01", "10"}, target qg_Z = 0.2 (p0 = 0.6)
    shots = ["01"] * 60 + ["10"] * 40 + ["11"] * 25
    res = simulate_t1_and_sector_filter(shots, {"01", "10"}, target_qg_z=0.2)
    assert res["kept_fraction"] == pytest.approx(100 / 125)
    assert res["qg_z_filtered"] == pytest.approx(0.2)
    assert res["abs_err_with_qang"] < res["abs_err_without_qang"]


def test_sector_filter_does_not_fix_intrasector_bias():
    # Error dentro del sector (p. ej. dephasing/rotación): el filtro retiene todo pero no corrige el sesgo
    shots = ["01"] * 50 + ["10"] * 50
    res = simulate_t1_and_sector_filter(shots, {"01", "10"}, target_qg_z=0.4)
    assert res["kept_fraction"] == pytest.approx(1.0)
    assert res["qg_z_raw"] == pytest.approx(res["qg_z_filtered"])
    assert res["abs_err_with_qang"] == pytest.approx(res["abs_err_without_qang"])
