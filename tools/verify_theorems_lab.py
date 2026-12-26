from __future__ import annotations

import math

from qang.theorems_lab import run_all_theorems_cirq


def main() -> None:
    report = run_all_theorems_cirq(seed=42)
    hb = report["hairy_ball"]
    bt = report["banach_tarski"]
    br = report["brouwer"]

    print(f"Date: {report['date']} | Status: {report['regime_status']}")
    print(
        f"Hairy Ball (err without/with qang): "
        f"{hb['without_qang_mean_abs_err']:.4f} / {hb['with_qang_mean_abs_err']:.4f} "
        f"(pole err: {hb['pole_theta_0_02_without_qang_err']:.4f} / {hb['pole_theta_0_02_with_qang_err']:.4f})"
    )
    print(
        f"Banach-Tarski filter (err without/with qang): "
        f"{bt['without_qang_abs_err']:.4f} / {bt['with_qang_abs_err']:.4f} "
        f"(kept_fraction={bt['kept_fraction']:.4f})"
    )
    print(
        f"Brouwer fixed point (err without/with qang): "
        f"{br['without_qang_final_err']:.6f} / {br['with_qang_final_err']:.6f}"
    )
    # Lo que si se puede comprobar. Ninguna de las tres comparaciones es evidencia
    # a favor de qang: "without" es una alternativa construida en el propio modulo.
    for theta_err in (hb["with_qang_mean_abs_err"], hb["pole_theta_0_02_with_qang_err"]):
        assert theta_err < 4 * 0.05 / 3 + 5 / math.sqrt(200)  # sesgo del canal + 5 sigma
    assert not hb["positive_finding"]  # reescalar por 1.15 compensa el ruido y gana
    q = 2 * 0.12 / 3  # probabilidad de que cada bit se invierta
    p_even = 1 - 2 * q * (1 - q)
    assert abs(bt["kept_fraction"] - p_even) < 5 * math.sqrt(p_even * (1 - p_even) / 400)
    assert bt["with_qang_abs_err"] == 0.0  # por construccion: se condiciona al sector
    ratio = br["with_qang_final_err"] / br["without_qang_final_err"]
    assert abs(ratio / (0.5 / 0.2) ** 15 - 1) < 1e-3  # factores de contraccion fijos
    assert not br["positive_finding"]  # la iteracion "with qang" converge mas lento
    companion = report["companion"]
    assert companion["ham_sandwich"]["split_imbalance"] == 0.0
    assert abs(companion["goodstein"]["transient_peak"] - 12 * math.log(12)) < 1e-12

    print("Ninguna comparacion with/without de este modulo muestra ventaja de qang:")
    print("  hairy ball y Brouwer salen peor; Banach-Tarski sale en 0 por construccion.")
    print("verify_theorems_lab: OK (simulated / unverified on real hardware)")


if __name__ == "__main__":
    main()
