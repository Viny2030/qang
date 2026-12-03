from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qga import angle_sigma_qga, radians_from_qga
from qang.qshots import shot_angle_audit

THETA_QGA = 80.0
SHOTS = 8192
N_BOOTSTRAP = 400
E01 = 0.06
E10 = 0.02
SEED = 176401
READOUT_SEED = 176402
BOOTSTRAP_SEED = 176403


def _check(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def check() -> list[str]:
    errors: list[str] = []
    audit = shot_angle_audit(
        THETA_QGA,
        shots=SHOTS,
        n_bootstrap=N_BOOTSTRAP,
        e01=E01,
        e10=E10,
        seed=SEED,
        readout_seed=READOUT_SEED,
        bootstrap_seed=BOOTSTRAP_SEED,
    )

    truth_qg_z = math.cos(radians_from_qga(THETA_QGA))
    _check(audit["shots"] == SHOTS, "shot count mismatch", errors)
    _check(audit["n_bootstrap"] == N_BOOTSTRAP, "bootstrap count mismatch", errors)
    _check(abs(audit["qg_z_raw"] - truth_qg_z) > 0.05, "raw readout bias is too small", errors)
    _check(abs(audit["qg_z_corrected"] - truth_qg_z) < 0.02, "corrected readout bias is too large", errors)
    _check(audit["bias_reduction_qga"] > 10.0, "affine correction did not reduce the angular bias", errors)
    _check(audit["corrected_covers"], "corrected Wilson interval misses the true qg_Z", errors)
    _check(not audit["raw_covers"], "raw interval should miss the true qg_Z under this bias", errors)
    _check(
        audit["corrected_bootstrap_std_qga"] > 1.1 * audit["raw_bootstrap_std_qga"],
        "inversion should amplify shot noise",
        errors,
    )
    analytic = angle_sigma_qga(SHOTS)
    _check(
        abs(audit["raw_bootstrap_std_qga"] - analytic) < 0.35 * analytic,
        f"raw bootstrap std {audit['raw_bootstrap_std_qga']} far from angle_sigma_qga {analytic}",
        errors,
    )
    _check(audit["readout_shift_mqg"] < -100.0, "readout shift is not the expected sign/size", errors)

    if not errors:
        print("cap74 finite-shot Aer audit:")
        print(
            "estimator | qg_Z | m-qg | qga | bias_qga | boot_std_qga | covers_truth"
        )
        print(
            "raw | "
            f"{audit['qg_z_raw']:+.6f} | {audit['mqg_raw']:+.3f} | {audit['qga_raw']:.3f} | "
            f"{audit['raw_bias_qga']:+.3f} | {audit['raw_bootstrap_std_qga']:.3f} | "
            f"{audit['raw_covers']}"
        )
        print(
            "corrected | "
            f"{audit['qg_z_corrected']:+.6f} | {audit['mqg_corrected']:+.3f} | "
            f"{audit['qga_corrected']:.3f} | {audit['corrected_bias_qga']:+.3f} | "
            f"{audit['corrected_bootstrap_std_qga']:.3f} | {audit['corrected_covers']}"
        )
        print(f"bias_reduction_qga = {audit['bias_reduction_qga']:.6f}")
        print(f"angle_sigma_qga(N={SHOTS}) = {analytic:.6f}")
    return errors


def main() -> int:
    errors = check()
    if errors:
        print("cap74: FAIL")
        for error in errors:
            print(" -", error)
        return 1
    print("cap74: OK (Aer shots, qga/m-qg, affine readout correction)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
