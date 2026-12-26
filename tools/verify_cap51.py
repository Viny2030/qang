import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang.qbayes_noniid import ar1_effective_n, drift_bias_mqg, drift_interval_mqg
from qang.qconcentration import haar_exceedance, levy_tail, tail_exponent
from qang.qestim_nonlinear import acceptance_fisher, delta_bias, delta_method_var, fisher_efficiency
from qang.qfalsify import verify_registration_with_code
from qang.qgeom_sector import azimuth_fisher_z, induced_metric_rbs, transverse_fisher_qga, z_fisher_polar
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
    print("[1] non-IID posterior width")
    assert ar1_effective_n(0.0, 1000) == 1000.0
    assert ar1_effective_n(0.5, 1000) < ar1_effective_n(0.0, 1000)
    assert drift_bias_mqg(2.0, 5) == 4.0
    assert drift_interval_mqg(1.0, 0.5, 65536, 2.0, 5) > drift_interval_mqg(1.0, 0.0, 65536, 0.0, 1)

    print("[2] nonlinear delta methods")
    assert abs(delta_method_var([2.0], [[0.25]]) - 1.0) < 1e-12
    assert abs(delta_bias([[2.0]], [[0.25]]) - 0.25) < 1e-12
    assert abs(fisher_efficiency([[4.0]], [[0.25]]) - 1.0) < 1e-12
    assert abs(acceptance_fisher(0.25, 0.5) - 4.0 / 3.0) < 1e-12

    print("[3] sector geometry")
    polar, azimuthal = induced_metric_rbs(250.0, 4, 2)
    assert abs(polar - azimuthal) < 1e-12
    assert z_fisher_polar(0.0, 100) == 100.0
    assert azimuth_fisher_z(250.0, 1000) == 0.0
    assert transverse_fisher_qga(250.0, 1000) > transverse_fisher_qga(0.0, 1000)

    print("[4] concentration")
    assert abs(levy_tail(1.0, 1.0) - 0.6826894921370859) < 1e-12
    assert levy_tail(100.0, 1.0) < levy_tail(1.0, 1.0)
    assert haar_exceedance([0.1, 0.5, 0.9], 0.5) == 1.0 / 3.0
    rng = np.random.default_rng(7)
    uniform = rng.uniform(1e-6, 1.0 - 1e-6, 20000)
    sample = (1.0 - uniform) ** (-1.0 / 1.4)
    assert abs(tail_exponent(sample, 0.1) - 1.4) < 0.2

    print("[5] preregistration T01-T04")
    check_prereg(("T01", "T02", "T03", "T04"))

    print("verify_cap51: OK")


if __name__ == "__main__":
    main()
