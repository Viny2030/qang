import math

import numpy as np

from qang.qecho import invert_readout, mse_raw_vs_inverted, readout_affine, sector_readout_error_order
from qang.qfalsify import binom_upper
from qang.qga import QGA_PER_TURN, azimuth_qga, radians_from_qga
from qang.sectors import filter_distribution


def main() -> None:
    print("[1] affine readout inversion")
    observed = readout_affine(0.0, 0.02, 0.06)
    assert abs(observed - 40.0) < 1e-12
    assert abs(invert_readout(observed, 0.02, 0.06)) < 1e-12

    print("[2] azimuth from transverse components")
    assert abs(radians_from_qga(250.0) - math.pi / 2.0) < 1e-12
    assert abs(azimuth_qga(0.0, 980.0) - 250.0) < 1e-12
    assert abs(azimuth_qga(1.0, 0.0)) < 1e-12

    print("[3] MSE inversion gain")
    raw, inverted, bias, sigma = mse_raw_vs_inverted(0.0, 0.02, 0.06, 65_536, 65_536)
    assert abs(raw - 1615.234375) < 1e-6
    assert abs(inverted - 19.369143) < 1e-5
    assert abs(bias - 40.0) < 1e-12
    assert inverted < raw and raw / inverted > 83.0
    assert sigma > 0.0

    print("[4] sector filter and residual readout bias")
    filtered, kept = filter_distribution([0.4, 0.2, 0.2, 0.2], 2, 1)
    assert abs(kept - 0.4) < 1e-12
    assert abs(sum(filtered) - 1.0) < 1e-12
    p_uniform = np.full(4, 0.25)
    _, residual, bound = sector_readout_error_order(p_uniform, 0.02, 0.06)
    assert bound == 0.0012 and 0.0 <= residual <= bound

    print("[5] exact binomial control")
    p0 = 2.0 * 3.108 / QGA_PER_TURN
    assert binom_upper(600, 600, p0) == 0.0
    assert binom_upper(0, 600, p0) > 0.99

    print("verify_cap45: OK")


if __name__ == "__main__":
    main()
