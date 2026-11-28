import math

from qang.gradients import inverse_jacobian_clipped, inverse_jacobian_tikhonov, natural_gradient_step_qg, pole_damping_factor, signed_qg_step
from qang.qlimits import hoeffding_shots, sufficient_shots_entropy


def main() -> None:
    print("[1] jacobian regularization")
    assert abs(inverse_jacobian_clipped(0.0) + 20.0) < 1e-12
    assert abs(inverse_jacobian_clipped(math.pi / 2.0) + 1.0) < 1e-12
    assert abs(inverse_jacobian_tikhonov(0.0)) < 1e-12
    assert abs(inverse_jacobian_tikhonov(math.pi / 2.0) + 1.0 / (1.0 + 0.05 ** 2)) < 1e-12

    print("[2] natural step and pole damping")
    step = natural_gradient_step_qg(0.5, 1.0, 0.1)
    assert math.isfinite(step) and step > 0.0
    assert abs(pole_damping_factor(0.0) - 0.05) < 1e-12
    assert abs(pole_damping_factor(math.pi / 2.0) - 1.0) < 1e-12

    print("[3] branch sign across a pole")
    q, sign = signed_qg_step(0.5, 1, 0.1, 0.1)
    assert math.isfinite(q) and sign in (-1, 1)
    q_pole, sign_pole = signed_qg_step(1.0, 1, 0.1, 0.1)
    assert math.isfinite(q_pole) and sign_pole in (-1, 1)

    print("[4] distribution-free shot bounds")
    assert hoeffding_shots(0.05, 0.01) == 4239
    assert sufficient_shots_entropy(2, 0.05, 0.01) == 171_344
    assert sufficient_shots_entropy(2, 0.05, 0.01, target="C") > sufficient_shots_entropy(2, 0.05, 0.01)

    print("verify_cap50: OK")


if __name__ == "__main__":
    main()
