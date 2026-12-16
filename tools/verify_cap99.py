"""tools/verify_cap99.py - verificación reproducible del cap. 99 (agua).

Ejecuta la prueba rápida determinista de `qang.qocean` y contrasta la lectura
sin qang frente a la lectura con qang. Sólo imprime métricas resumen.

    python tools/verify_cap99.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang import qocean as O  # noqa: E402

NX = 64
DX = 250.0
DT = 10.0
N_STEPS = 30
GAUGE_IDX = 48
AMP_M = 0.5
CENTER_M = 8000.0
SIGMA_M = 1200.0
DEPTH_SHORE_M = 2.0
DEPTH_OFFSHORE_M = 30.0
DEPTH_BIAS = 1.01
PERIOD_S = 200.0
N_SHOTS = 10000


def _run(depth: np.ndarray) -> tuple[dict[str, float], float]:
    """Estado truth o medido: nivel en el mareógrafo y fase lineal al final."""
    eta = O.gaussian_surface(NX, AMP_M, CENTER_M, SIGMA_M, DX)
    u = np.zeros(NX + 1, dtype=float)
    peak = float(eta[GAUGE_IDX])
    for _ in range(N_STEPS):
        eta, u = O.shallow_water_step(eta, u, depth, DT, DX)
        peak = max(peak, float(eta[GAUGE_IDX]))
    c_gauge = O.celerity_m_s(float(depth[GAUGE_IDX]))
    omega = 2.0 * math.pi / PERIOD_S
    x_gauge = GAUGE_IDX * DX
    phase = (omega * x_gauge / c_gauge - omega * N_STEPS * DT) % (2.0 * math.pi)
    return {
        "eta_gauge_m": peak,
        "celerity_m_s": c_gauge,
        "arrival_phase_rad": phase,
    }, O.cfl_shallow_water(depth, DT, DX)


def experiment() -> tuple[dict[str, float], dict[str, float], float]:
    """Devuelve (baseline sin qang, lectura con qang, CFL truth)."""
    depth_truth = O.linear_depth(NX, DEPTH_SHORE_M, DEPTH_OFFSHORE_M)
    depth_meas = depth_truth * DEPTH_BIAS
    truth, cfl = _run(depth_truth)
    measured, _ = _run(depth_meas)
    return (
        O.compare_without_qang(truth, measured),
        O.compare_with_qang(truth, measured, 1.0, 10.0, N_SHOTS),
        cfl,
    )


def check() -> list[str]:
    """Errores de consistencia del contraste; lista vacía si todo está bien."""
    base, q, cfl = experiment()
    errors: list[str] = []
    if not math.isnan(base["common_scale"]):
        errors.append("sin qang: common_scale debería ser NaN")
    if not math.isnan(base["shot_budget_mqg"]):
        errors.append("sin qang: shot_budget_mqg debería ser NaN")
    if not math.isclose(cfl, 0.6862069658637983, abs_tol=1e-9):
        errors.append(f"cfl={cfl}")
    if not math.isclose(q["eta_error_mqg"], 0.05119071199462247, abs_tol=1e-6):
        errors.append(f"eta_error_mqg={q['eta_error_mqg']}")
    if not math.isclose(q["celerity_error_mqg"], 2.487577582194597, abs_tol=1e-6):
        errors.append(f"celerity_error_mqg={q['celerity_error_mqg']}")
    if not math.isclose(q["phase_error_qga"], 19.68139983666586, abs_tol=1e-6):
        errors.append(f"phase_error_qga={q['phase_error_qga']}")
    if not math.isclose(q["phase_shot_sigma_mqg"], 3.322495728863948, abs_tol=1e-6):
        errors.append(f"phase_shot_sigma_mqg={q['phase_shot_sigma_mqg']}")
    if q["n_shots"] != N_SHOTS:
        errors.append(f"n_shots={q['n_shots']}")
    return errors


def main() -> None:
    base, q, cfl = experiment()
    print("sin qang:", {k: round(v, 6) for k, v in base.items() if k != "common_scale"})
    print("con qang:", {
        k: round(v, 6)
        for k, v in q.items()
        if k in ("eta_error_mqg", "celerity_error_mqg", "phase_error_qga",
                 "phase_shot_sigma_mqg", "max_abs_error_mqg")
    })
    print("cfl:", round(cfl, 6), "n_shots:", q["n_shots"])
    errors = check()
    assert errors == [], errors
    print("verify_cap99: OK")


if __name__ == "__main__":
    main()
