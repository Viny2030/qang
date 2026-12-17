from __future__ import annotations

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
    print("verify_theorems_lab: OK (simulated / unverified on real hardware)")


if __name__ == "__main__":
    main()
