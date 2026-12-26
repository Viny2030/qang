from __future__ import annotations

import math

import numpy as np

from qang.qwillow_sim import (
    simulate_t1_and_sector_filter,
    t1_damping_milliqang_shift,
)


def main() -> None:
    rng = np.random.default_rng(42)

    # 1) Desplazamiento por T1 (parámetros ilustrativos simulados: 0.25 us / 75 us)
    shift_mqg = t1_damping_milliqang_shift(initial_qg_z=0.30, t_gate_us=0.25, t1_us=75.0)
    print(f"[1] T1 damping shift (qg_Z=0.30, t=0.25 us, T1=75 us): {shift_mqg:.3f} m-qg [simulated]")

    # 2) Filtro de simetría en sector peso 1 {"01", "10"} (target qg_Z = 0.30)
    valid = {"01", "10"}
    shots_t1 = []
    for _ in range(2000):
        u = rng.random()
        if u < 0.65 * 0.85:
            shots_t1.append("01")
        elif u < 0.85:
            shots_t1.append("10")
        else:
            shots_t1.append("00" if rng.random() < 0.5 else "11")

    res_t1 = simulate_t1_and_sector_filter(shots_t1, valid, target_qg_z=0.30)
    print("[2] Sector filter (T1/fuga fuera de sector):")
    print(f"    kept_fraction        = {res_t1['kept_fraction']:.4f}")
    print(f"    sin qang (raw)       = {res_t1['m_qg_raw']:.2f} m-qg | abs_err = {res_t1['abs_err_without_qang']:.4f}")
    print(f"    con qang (filtered)  = {res_t1['m_qg_filtered']:.2f} m-qg | abs_err = {res_t1['abs_err_with_qang']:.4f}")

    # 3) Caso límite negativo: error dentro del sector (dephasing/rotación)
    shots_in_sector = ["01"] * 1000 + ["10"] * 1000
    res_lim = simulate_t1_and_sector_filter(shots_in_sector, valid, target_qg_z=0.30)
    print("[3] Limit case (error intra-sector, no mejora con filtro):")
    print(f"    kept_fraction        = {res_lim['kept_fraction']:.4f}")
    print(f"    sin qang vs con qang = {res_lim['abs_err_without_qang']:.4f} vs {res_lim['abs_err_with_qang']:.4f}")

    # Comprobaciones contra formulas cerradas y conteo directo.
    expected_shift = 1000.0 * (math.exp(-0.25 / 75.0) - 1.0) * (0.30 + 1.0)
    assert abs(shift_mqg - expected_shift) < 1e-9
    kept = [b for b in shots_t1 if b in valid]
    assert res_t1["kept_fraction"] == len(kept) / 2000
    assert abs(res_t1["m_qg_raw"] - 1000.0 * (2 * sum(b[0] == "0" for b in shots_t1) / 2000 - 1)) < 1e-9
    assert abs(res_t1["m_qg_filtered"] - 1000.0 * (2 * kept.count("01") / len(kept) - 1)) < 1e-9
    # Distribucion generadora: 01 0.5525, 10 0.2975, 00 y 11 0.075 cada uno.
    assert abs(res_t1["kept_fraction"] - 0.85) < 5 * math.sqrt(0.85 * 0.15 / 2000)
    assert abs(res_t1["m_qg_raw"] - 255.0) < 5 * 2000 * math.sqrt(0.6275 * 0.3725 / 2000)
    assert abs(res_t1["m_qg_filtered"] - 300.0) < 5 * 2000 * math.sqrt(0.65 * 0.35 / len(kept))
    assert res_lim["kept_fraction"] == 1.0
    assert res_lim["abs_err_without_qang"] == res_lim["abs_err_with_qang"]

    print("verify_qwillow_sim: OK (simulated / unverified on hardware)")


if __name__ == "__main__":
    main()
