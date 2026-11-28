import math

from qang.probability import amplitudes_from_p0
from qang.qga import azimuth_qga, cone_phase_qga


def main() -> None:
    print("[1] amplitudes from p0")
    alpha, beta = amplitudes_from_p0(0.75)
    assert abs(alpha - math.sqrt(0.75)) < 1e-12
    assert abs(beta - 0.5) < 1e-12
    assert alpha > 0.0 and beta > 0.0

    print("[2] azimuth is not a global phase")
    assert abs(azimuth_qga(1.0, 0.0)) < 1e-12
    assert abs(azimuth_qga(0.0, 1.0) - 250.0) < 1e-12
    assert abs(azimuth_qga(-1.0, 0.0) - 500.0) < 1e-12

    print("[3] cone phase uses the 500 prefix")
    assert abs(cone_phase_qga(0.0) - 500.0) < 1e-12
    assert abs(cone_phase_qga(1.0)) < 1e-12
    assert abs(cone_phase_qga(-1.0)) < 1e-12
    assert abs(cone_phase_qga(0.5) - 750.0) < 1e-12

    print("[4] poles and domain")
    try:
        azimuth_qga(0.0, 0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("azimuth at the poles must be undefined")
    try:
        cone_phase_qga(1.5)
    except ValueError:
        pass
    else:
        raise AssertionError("cone phase must reject qg_Z outside [-1, 1]")

    print("verify_cap48: OK")


if __name__ == "__main__":
    main()
