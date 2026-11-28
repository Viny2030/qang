import math

from qang.qga import angle_sigma_qga, azimuth_qga, cone_phase_qga, radians_from_qga
from qang.qfalsify import binom_upper


def main() -> None:
    print("[1] polar resolution table")
    for n_shots, expected in ((16_384, 1.243), (32_768, 0.879), (65_536, 0.622)):
        sigma = angle_sigma_qga(n_shots)
        assert abs(sigma - expected) < 5e-4

    print("[2] azimuth and cone scales")
    theta = radians_from_qga(250.0)
    assert abs(math.sin(theta) - 1.0) < 1e-12
    azimuth_sigma = angle_sigma_qga(65_536) / abs(math.sin(theta))
    assert abs(azimuth_sigma - 0.621699) < 1e-5
    cone_sigma = 500.0 * math.sqrt(1.0 - 0.0 ** 2) / math.sqrt(65_536)
    assert abs(cone_sigma - 1.953125) < 1e-9
    assert abs(cone_phase_qga(0.0) - 500.0) < 1e-12
    assert abs(5.0 * cone_sigma - 9.765625) < 1e-9

    print("[3] phase conventions")
    assert abs(azimuth_qga(1.0, 0.0)) < 1e-12
    assert abs(azimuth_qga(0.0, 1.0) - 250.0) < 1e-12
    try:
        azimuth_qga(0.0, 0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("azimuth at the poles must be undefined")

    print("[4] readout inversion price")
    k = 1.0 - 0.02 - 0.06
    assert abs(k - 0.92) < 1e-12
    assert abs(1.0 / k ** 2 - 1.1815) < 1e-4

    print("[5] exact binomial tail at the 5-sigma threshold")
    assert binom_upper(600, 600, 2.0 * 0.621699 / 1000.0) == 0.0

    print("verify_cap46: OK")


if __name__ == "__main__":
    main()
