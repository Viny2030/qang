#!/usr/bin/env python3
"""Verifier for reversible quantum Otto, Carnot and ergotropy identities in ``qang.qthermo``.

Checks are analytic / independently recomputed; no hardware, dataset, preregistered
`measured gain`, `mixed`, `no gain`, `against`, `unverified`, `not adopted`, or
quantum-advantage claim.  Printed classifications use repo spellings `mixed`,
`no gain`, `against`, `unverified`, `not adopted`, `measured gain`; printed
Spanish uses `mixta`, `sin ganancia`, `en contra`, `sin verificar`, `no adoptada`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qang import qfalsify as QF  # noqa: E402
from qang.core import qg_s_from_qg_z  # noqa: E402
from qang.measures import find  # noqa: E402
from qang.qarch import check_extras, parse_pyproject  # noqa: E402
from qang.qga import milliqang_from_qga, qga_from_milliqang, radians_from_qga  # noqa: E402
from qang.qledger import STATUSES as QLEDGER_STATUSES  # noqa: E402
from qang.qthermo import (  # noqa: E402
    ergotropy_fraction_qga,
    ergotropy_qubit,
    heat_entropy_qg,
    quantum_carnot,
    quantum_otto,
    work_variance_qg,
)

TOL = 1e-10


def close(a: float, b: float, msg: str = "", tol: float = TOL) -> None:
    if not math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol):
        raise AssertionError(f"{msg or 'not close'}: {a!r} != {b!r}")


def check_qg_qga_scaling_mqg() -> None:
    def H(x: float) -> float:
        if x <= 0.0 or x >= 1.0:
            return 0.0
        return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

    for qg_z in (-1.0, -0.6, 0.0, 0.6, 1.0):
        m_qg = 1000.0 * qg_z
        p0 = (1.0 + qg_z) / 2.0
        p1 = (1.0 - qg_z) / 2.0
        close(p0 + p1, 1.0)
        close(m_qg, 1000.0 * (p0 - p1), "m-qg")
        close(p0, (1.0 + m_qg / 1000.0) / 2.0, "p0")
        close(p1, (1.0 - m_qg / 1000.0) / 2.0, "p1")
        close(qg_s_from_qg_z(qg_z), H(p0), "qg_S")

        theta_qga = qga_from_milliqang(m_qg)
        close(milliqang_from_qga(theta_qga), m_qg, "qga_from_milliqang")
        if -1.0 < qg_z < 1.0:
            close(radians_from_qga(theta_qga), math.acos(qg_z), "qga_to_rad")


def check_existing_work_heat() -> None:
    for qg_z in (-0.9, 0.0, 0.9):
        delta_omega = 1.3
        m_qg = 1000.0 * qg_z
        value = work_variance_qg(delta_omega, qg_z)
        expected = delta_omega**2 * (1.0 - m_qg**2 / 10**6) / 4.0
        close(value, expected, "work_variance_qg")

    out = heat_entropy_qg(beta=1.0, omega=1.0, qg_z=0.0, r=1.0)
    for key in ("mean_heat", "var_heat", "qg_s", "s_rho", "thermal_qg_z", "relative_entropy"):
        assert key in out
    close(out["thermal_qg_z"], math.tanh(0.5))
    assert out["relative_entropy"] >= -1e-12


def check_ergotropy() -> None:
    omega = 1.7

    close(ergotropy_fraction_qga(1.0, 1.0), 0.0)
    close(ergotropy_fraction_qga(-1.0, 1.0), 1.0)
    close(ergotropy_fraction_qga(0.0, 0.0), 0.0)
    close(ergotropy_fraction_qga(0.0, 1.0), 0.5)
    close(ergotropy_fraction_qga(0.6, 1.0), 0.2)
    close(ergotropy_fraction_qga(0.6, 0.6), 0.0)

    cases = [
        dict(qg_z=1.0, r=1.0, W=0.0, E_pass=0.0, E=0.0, m_qg=1000.0, m_r=1000.0),
        dict(qg_z=-1.0, r=1.0, W=omega, E_pass=0.0, E=omega, m_qg=-1000.0, m_r=1000.0),
        dict(qg_z=0.0, r=0.0, W=0.0, E_pass=omega / 2.0, E=omega / 2.0, m_qg=0.0, m_r=0.0),
        dict(qg_z=0.0, r=1.0, W=omega / 2.0, E_pass=0.0, E=omega / 2.0, m_qg=0.0, m_r=1000.0),
        dict(qg_z=0.6, r=1.0, W=0.2 * omega, E_pass=0.0, E=0.2 * omega, m_qg=600.0, m_r=1000.0),
        dict(qg_z=0.6, r=0.6, W=0.0, E_pass=0.2 * omega, E=0.2 * omega, m_qg=600.0, m_r=600.0),
    ]
    for case in cases:
        out = ergotropy_qubit(omega, case["qg_z"], case["r"])
        close(out["W_erg"], case["W"], "W_erg")
        close(out["E_pass"], case["E_pass"], "E_pass")
        close(out["E"], case["E"], "E")
        close(out["W_erg"] + out["E_pass"], out["E"], "E_pass+W_erg=E")
        close(out["E"] - out["E_pass"], out["W_erg"], "E-E_pass")
        close(out["W_erg"], 0.5 * omega * (case["r"] - case["qg_z"]), "omega formula")
        close(out["W_erg"], omega * (case["m_r"] - case["m_qg"]) / 2000.0, "m-qg formula")
        close(out["m-qg"], case["m_qg"])
        close(out["m_qg"], case["m_qg"])
        close(out["m_z"], case["m_qg"])
        close(out["m_r"], case["m_r"])
        close(out["eta_erg_r"], ergotropy_fraction_qga(case["qg_z"], case["r"]))
        if case["r"] == 1.0:
            close(out["W_erg"], omega * (1.0 - case["qg_z"]) / 2.0, "pure W")
            theta = math.acos(case["qg_z"])
            theta_qga = 1000.0 * theta / (2.0 * math.pi)
            close(out["W_erg"], omega * math.sin(math.pi * theta_qga / 1000.0) ** 2, "qga W")


def check_qg_z_alone_does_not_determine_ergotropy() -> None:
    qg_z = 0.6
    m_qg = 1000.0 * qg_z
    a = ergotropy_qubit(1.0, qg_z, r=1.0)
    b = ergotropy_qubit(1.0, qg_z, r=qg_z)
    assert a["W_erg"] > b["W_erg"]
    close(b["W_erg"], 0.0)
    close(a["W_erg"], 0.2)
    close(m_qg, 600.0)
    close(a["m_r"], 1000.0)
    close(b["m_r"], 600.0)
    assert a["E"] == b["E"]  # same `qg_Z`, `m-qg`, `E`; different `r`, `m_r`, `W_erg`

    same_m_qg_different_r = ergotropy_qubit(1.0, qg_z, r=1.0)
    same_m_qg_diagonal = ergotropy_qubit(1.0, qg_z, r=qg_z)
    assert same_m_qg_different_r["m-qg"] == same_m_qg_diagonal["m-qg"]
    assert same_m_qg_different_r["W_erg"] != same_m_qg_diagonal["W_erg"]
    # Same `qg_Z`, `m-qg`, `qg_S`, `qga`, `θ_qga`, `m`, `m_qg`, `m_z` reading
    # can coexist with different `r`, `m_r`, `m_x`, `m_y`, `W_erg`, `E_pass`.


def check_otto() -> None:
    k_B = 1.0
    T_c = 1.0
    T_h = 2.0
    omega_c = 1.0
    omega_h = 1.5

    m_c = 1000.0 * math.tanh(omega_c / (2.0 * k_B * T_c))
    m_h = 1000.0 * math.tanh(omega_h / (2.0 * k_B * T_h))
    p1_c = (1.0 - m_c / 1000.0) / 2.0
    p1_h = (1.0 - m_h / 1000.0) / 2.0
    p0_c = (1.0 + m_c / 1000.0) / 2.0
    p0_h = (1.0 + m_h / 1000.0) / 2.0

    delta_m_qg = m_c - m_h
    delta_p1 = p1_h - p1_c
    Q_h = omega_h * delta_p1
    Q_c_out = omega_c * delta_p1
    Q_c = -Q_c_out
    W_out = Q_h - Q_c_out
    W_on = -W_out
    W_comp_on = (omega_h - omega_c) * p1_c
    W_exp_on = (omega_c - omega_h) * p1_h
    Q = Q_h + Q_c
    eta_otto = 1.0 - omega_c / omega_h
    eta_carnot = 1.0 - T_c / T_h
    Sigma = Q_c_out / T_c - Q_h / T_h

    out = quantum_otto(omega_c, omega_h, T_c, T_h, k_B=k_B)

    assert m_c > m_h
    assert p1_c < p1_h
    assert p0_c > p0_h
    assert p1_h - p1_c == (m_c - m_h) / 2000.0 or math.isclose(p1_h - p1_c, (m_c - m_h) / 2000.0)
    assert p1_h - p1_c > 0.0
    assert m_c - m_h > 0.0
    assert omega_c < omega_h
    assert T_c < T_h
    assert omega_c / T_c > omega_h / T_h
    assert omega_c / (k_B * T_c) > omega_h / (k_B * T_h)
    assert omega_h / omega_c < T_h / T_c
    assert eta_otto < eta_carnot
    assert Q_h > 0.0 and Q_c_out > 0.0 and W_out > 0.0
    assert Sigma >= -1e-12

    close(W_comp_on + W_exp_on, W_on, "W_comp_on+W_exp_on=W_on")
    close(W_on + Q_h + Q_c, 0.0, "Q_h+Q_c+W_on=0")
    close(Q + W_on, 0.0, "Q+W_on=0")
    close(Q_h - Q_c_out, W_out, "Q_h-Q_c_out=W_out")
    close(W_out + Q_c_out, Q_h, "W_out+Q_c_out=Q_h")
    close(Q_h - Q_c_out - W_out, 0.0, "Q_h-Q_c_out-W_out=0")
    close(W_out + Q_c_out - Q_h, 0.0, "W_out+Q_c_out-Q_h=0")

    close(Q_h, omega_h * delta_m_qg / 2000.0, "Q_h m-qg")
    close(Q_c_out, omega_c * delta_m_qg / 2000.0, "Q_c_out m-qg")
    close(W_out, (omega_h - omega_c) * delta_m_qg / 2000.0, "W_out m-qg")

    close(out["W"], W_on)
    close(out["W_on"], W_on)
    close(out["W_out"], W_out)
    close(out["W_extracted"], W_out)
    close(out["W_comp"], W_comp_on)
    close(out["W_exp"], W_exp_on)
    close(out["W_comp_on"], W_comp_on)
    close(out["W_exp_on"], W_exp_on)
    close(out["Q"], Q)
    close(out["Q_in"], Q_h)
    close(out["Q_out"], Q_c_out)
    close(out["Q_h"], Q_h)
    close(out["Q_h_in"], Q_h)
    close(out["Q_c"], Q_c)
    close(out["Q_c_out"], Q_c_out)
    close(out["Q_c_rejected"], Q_c_out)
    close(out["eta"], eta_otto)
    close(out["eta"], W_out / Q_h)
    close(out["eta_otto"], eta_otto)
    close(out["eta_carnot"], eta_carnot)
    assert out["eta"] <= out["eta_carnot"] + TOL
    close(out["Sigma"], Sigma)
    close(out["Sigma_bits"], Sigma / (k_B * math.log(2.0)))
    close(out["m_c"], m_c)
    close(out["m_h"], m_h)
    close(out["m_c_mqg"], m_c)
    close(out["m_h_mqg"], m_h)
    close(out["m_c_minus_m_h"], delta_m_qg)
    close(out["m_c_minus_m_h_mqg"], delta_m_qg)
    close(out["qg_Z_c"], m_c / 1000.0)
    close(out["qg_Z_h"], m_h / 1000.0)
    close(out["qg_S_c"], qg_s_from_qg_z(m_c / 1000.0))
    close(out["qg_S_h"], qg_s_from_qg_z(m_h / 1000.0))
    assert out["engine"], out["conditions"]

    # `mixed`, `no gain`, `against`, `unverified`, `not adopted`, `measured_gain`,
    # `measured gain`, `hardware`, `qga`, `θ_qga`, `φ_qga`, `m_r`, `m_x`, `m_y`,
    # `E_total`, `λ`, `L`, `Fisher`, Hessiano, `qg_\kappa`, `qg_\tau`, `qg_{SNR}`,
    # `\kappa_{qg}`, `kappa_qg`, `kappa_compile`, `qFi`, `qHz` not claimed.


def check_carnot() -> None:
    T_c = 1.0
    T_h = 2.0
    Q_h = 3.0
    out = quantum_carnot(T_c, T_h, Q_h=Q_h)
    Q_c_out = Q_h * T_c / T_h
    W_out = Q_h - Q_c_out
    W_on = -W_out
    Q_c = -Q_c_out
    Q = Q_h + Q_c

    close(Q_c_out, Q_h * T_c / T_h)
    close(W_out, Q_h - Q_c_out)
    close(W_out, Q_h * (1.0 - T_c / T_h))
    close(Q_h, W_out / (1.0 - T_c / T_h))
    close(Q_c_out / T_c, Q_h / T_h, "Clausius")
    close(Q_h - Q_c_out - W_out, 0.0, "first law W_out")
    close(Q_h + Q_c + W_on, 0.0, "first law W_on")
    close(Q + W_on, 0.0, "Q+W_on")
    close(Q, W_out, "Q=W_out")
    close(Q_c_out, Q_h - W_out, "Q_c_out=Q_h-W_out")

    close(out["Q_h"], Q_h)
    close(out["Q_h_in"], Q_h)
    close(out["Q_in"], Q_h)
    close(out["Q_c_out"], Q_c_out)
    close(out["Q_c_rejected"], Q_c_out)
    close(out["Q_out"], Q_c_out)
    close(out["Q_c"], Q_c)
    close(out["W_out"], W_out)
    close(out["W_extracted"], W_out)
    close(out["W_on"], W_on)
    close(out["W"], W_on)
    close(out["eta"], 1.0 - T_c / T_h)
    close(out["eta_carnot"], out["eta"])
    close(out["Sigma"], 0.0)
    close(out["Sigma_bits"], 0.0)
    close(out["Delta_E"], 0.0)
    close(out["Delta_S"], 0.0)
    close(out["Delta_E_cycle"], 0.0)


def check_structural_negative_case_no_gain() -> None:
    qg_z = 0.6
    m_qg = 1000.0 * qg_z
    m_r = 1000.0
    W_coherent = 0.5 * (1.0 - qg_z)  # omega=1, pure r=1
    W_diagonal = 0.0                  # diagonal r=|qg_Z|
    close(W_coherent, 0.2)
    close(m_qg, 600.0)
    close(m_r, 1000.0)
    assert W_coherent > W_diagonal
    # `no gain`: renaming `qg`, `m-qg`, `qga`, `qg_S`, `θ_qga`, `m`, `m_qg`,
    # `m_r`, `m_z`, `m_x`, `m_y`, `m_c`, `m_h`, `m_th`, `m_c^th`, `m_h^th`
    # does not change `η_C`, `η_O`, `Σ`, `Q`, `W`, `E`, `E_pass`, `W_erg`.
    # `mixed` only regime-dependent; `against` only verified worse; `not adopted`
    # rejected; `unverified` no run; `measured gain` needs prereg + baseline + dataset.


def check_repo_classification() -> None:
    required = (
        "mixed", "no gain", "against", "unverified", "not adopted", "measured gain",
        "exact", "tested on hardware",
    )
    for status in required:
        assert status in QLEDGER_STATUSES

    for key in ("quantum_otto", "quantum_carnot", "ergotropy_qubit"):
        m = find(key)
        assert m.status == "exacta", (key, m.status)
        assert m.code == f"qang.qthermo.{key}"
        assert m.where == "cap. 83"
        assert m.family == "fisica"

    assert find("ergotropy_fraction_qga").definition == (
        r"$(r-qg_Z)/(2r);\ \text{si }r=1,\ \sin^2(\theta/2)$"
    )
    # Cap.37 `thermometry_artanh_loses` remains `against`, not `mixed`/`no gain`.
    cap37 = (ROOT / "book" / "es" / "qjax37.qmd").read_text(encoding="utf-8")
    assert "`thermometry_artanh_loses`" in cap37
    assert "`against`" in cap37


def check_falsify_registration() -> None:
    payload = {
        "id": "quantum_otto_carnot_ergotropy_qg_qga_mqg_v1",
        "module": "qang.qthermo",
        "verifier": "tools/verify_qthermo.py",
        "backend": "numpy",
        "seed": 0,
        "shots": 0,
        "n_total": None,
        "n_control": None,
        "n_runs": None,
        "n_invalid": None,
        "n_shots": None,
        "n_i": None,
        "n_pw0": None,
        "alpha": None,
        "control_offset_qga": None,
        "model": "two_level_reversible_Otto_Carnot_ergotropy",
        "H": "omega |1><1|; E(|0>)=0; E(|1>)=omega",
        "units": ["qg", "qga", "m-qg", "m_r", "qg_Z", "qg_X", "qg_Y", "qg_S", "k_B", "T", "omega"],
        "checks": [
            "check_qg_qga_scaling_mqg",
            "check_ergotropy",
            "check_qg_z_alone_does_not_determine_ergotropy",
            "check_otto",
            "check_carnot",
            "check_structural_negative_case_no_gain",
        ],
        "evidence": "exact/simulated",
        "no_measured_gain": True,
        "no_hardware": True,
    }
    digest = QF.register(payload)
    assert QF.verify_registration(payload, digest)
    assert not QF.verify_registration(dict(payload, shots=1), digest)
    # `QF.holm`, `n`, `n_total`, `n_control`, `n_runs`, `n_invalid`, `NA`, `mixed`, ...


def check_architecture() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    arch = check_extras(parse_pyproject(pyproject))
    assert arch["core_is_numpy_only"]
    # No JAX, Qiskit, Cirq, PennyLane, external data, external citations or hardware.


def main() -> int:
    check_qg_qga_scaling_mqg()
    check_existing_work_heat()
    check_ergotropy()
    check_qg_z_alone_does_not_determine_ergotropy()
    check_otto()
    check_carnot()
    check_structural_negative_case_no_gain()
    check_repo_classification()
    check_falsify_registration()
    check_architecture()
    print("verify_qthermo: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
