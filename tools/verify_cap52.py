import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang.qaudit import batch_z, holm_mask, lag1_autocorr, prereg_with_code, q_statistic
from qang.qcurvature import branch_sign_step, condition_number, pulse_curvature_mqg
from qang.qfalsify import verify_registration_with_code
from qang.qleakage_hetero import acceptance_fraction, hetero_filter_bias, t1_ratio_bias, zz_coherence_factor
from qang.qmitigation_alloc import mse_mqg, optimal_allocation, uniform_allocation, zne_variance, zne_weights
from qang.qprereg_v018 import prediction


def check_prereg(topics) -> None:
    lines = {}
    for line in (ROOT / "examples" / "data" / "v018.prereg").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5:
            lines[parts[0]] = parts
    for topic in topics:
        parts = lines[topic]
        payload = prediction(topic)
        code_path = str(ROOT / parts[3])
        assert verify_registration_with_code(payload, code_path, parts[1], parts[2])


def main() -> None:
    print("[1] zero-noise allocation")
    weights = zne_weights([1, 2, 3])
    assert abs(weights[0] - 3.0) < 1e-12
    assert abs(weights[1] + 3.0) < 1e-12
    assert abs(weights[2] - 1.0) < 1e-12
    assert abs(zne_variance(1.0, 0.01, [1, 2, 3]) - 19.3) < 1e-9
    assert uniform_allocation(10, 3) == [4, 3, 3]
    assert optimal_allocation(100, [1, 4, 9], [1, 1, 1]) == [17, 33, 50]
    assert mse_mqg(2.0, 3.0) == 11.0

    print("[2] curvature-aware pairing")
    assert abs(pulse_curvature_mqg(0.0, 1.0, 2.0, 0.0, 1.0, 4.0) - 2.0) < 1e-12
    q, sign = branch_sign_step(0.9, 1, 0.2)
    assert abs(q - 0.9) < 1e-12 and sign == -1
    assert abs(condition_number([[2.0, 0.0], [0.0, 1.0]]) - 2.0) < 1e-12

    print("[3] heterogeneous leakage")
    filtered, bias, bound = hetero_filter_bias([0.7, 0.3], 0.02, 0.06)
    assert abs(filtered.sum() - 1.0) < 1e-12
    assert 0.0 <= bias <= bound
    _, worst, limit = hetero_filter_bias([1.0] + [0.0] * 9, 0.1, 0.1)
    assert abs(worst - limit) < 1e-12 and abs(limit - 0.1) < 1e-12
    assert acceptance_fraction([0.25, 0.5, 0.25], [True, False, True]) == 0.5
    assert abs(zz_coherence_factor([0.5, 0.5]) - 0.5) < 1e-12
    assert t1_ratio_bias([1.0, 2.0, 3.0], 0.5) < 0.0

    print("[4] metrological audit")
    z = batch_z([6, 8], [10, 10], p0=0.5)
    assert abs(z[0] - 0.1 / (0.5 ** 2 / 10) ** 0.5) < 1e-12
    assert q_statistic([1.0, 2.0], [1.0, 1.0], [1.0, 1.0]) == 1.0
    assert lag1_autocorr([1.0, 1.0, 1.0, 1.0]) == 0.0
    assert holm_mask([0.01, 0.04, 0.6], 0.05).tolist() == [True, False, False]
    code = ROOT / "qang" / "qaudit.py"
    digest, code_digest = prereg_with_code(prediction("T08"), str(code))
    assert len(digest) == 64 and len(code_digest) == 64

    print("[5] preregistration T05-T08")
    check_prereg(("T05", "T06", "T07", "T08"))

    print("verify_cap52: OK")


if __name__ == "__main__":
    main()
