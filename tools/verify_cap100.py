"""tools/verify_cap100.py - verificacion reproducible del cap. 100 (tierra).

Ejecuta la prueba rapida determinista de `qang.qseismo` y contrasta la lectura
sin qang frente a la lectura con qang. Solo imprime metricas resumen.

    python tools/verify_cap100.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang import qseismo as S  # noqa: E402

NX = 201
DX = 10.0
DT = 0.001
C = 2000.0
N_STEPS = 900
SOURCE_IDX = 20
RECV_IDX = 140
F0 = 8.0
T0 = 0.08
C_BIAS = 1.02
N_SHOTS = 10000
THRESH = 1e-8
DISP_REF = 1e-6
VEL_REF = 1e-5
ENERGY_REF = 1e-9


def _run(c: float) -> tuple[dict[str, float], float]:
    u = np.zeros(NX)
    up = np.zeros(NX)
    peak_u = 0.0
    peak_v = 0.0
    energy = 0.0
    trace = []
    for i in range(N_STEPS):
        src = S.ricker_source(i * DT, F0, T0)
        u, up = S.elastic_wave_step_1d(u, up, c, DT, DX, source=src, source_index=SOURCE_IDX)
        ui = float(u[RECV_IDX])
        vi = abs((float(u[RECV_IDX]) - float(up[RECV_IDX])) / DT)
        peak_u = max(peak_u, abs(ui))
        peak_v = max(peak_v, vi)
        energy += ui * ui
        trace.append(ui)
    arr_idx = S.arrival_sample(np.array(trace), THRESH)
    arr_s = (arr_idx * DT) if arr_idx >= 0 else float("nan")
    return {
        "peak_displacement_m": peak_u,
        "peak_velocity_m_s": peak_v,
        "arrival_s": arr_s,
        "energy_proxy": energy,
    }, S.cfl_1d_wave(c, DT, DX)


def experiment() -> tuple[dict[str, float], dict[str, float], float]:
    truth, cfl = _run(C)
    measured, _ = _run(C * C_BIAS)
    return (
        S.compare_without_qang(truth, measured),
        S.compare_with_qang(truth, measured, DISP_REF, VEL_REF, ENERGY_REF, N_SHOTS),
        cfl,
    )


def check() -> list[str]:
    base, q, cfl = experiment()
    errors: list[str] = []
    if not math.isnan(base["common_scale"]):
        errors.append("sin qang: common_scale deberia ser NaN")
    if not math.isnan(base["shot_budget_mqg"]):
        errors.append("sin qang: shot_budget_mqg deberia ser NaN")
    if not math.isclose(cfl, 0.2, abs_tol=1e-12):
        errors.append(f"cfl={cfl}")
    # deterministic smoke values (from this setup, N_STEPS=900)
    if not math.isclose(q["displacement_error_mqg"], -11.031093843318109, abs_tol=1e-6):
        errors.append(f"displacement_error_mqg={q['displacement_error_mqg']}")
    if not math.isclose(q["velocity_error_mqg"], -8.423743037533962, abs_tol=1e-6):
        errors.append(f"velocity_error_mqg={q['velocity_error_mqg']}")
    if not math.isclose(q["arrival_error_mqg"], -9.847806624888102, abs_tol=1e-6):
        errors.append(f"arrival_error_mqg={q['arrival_error_mqg']}")
    if not math.isclose(q["energy_error_mqg"], 53.83561583457515, abs_tol=1e-6):
        errors.append(f"energy_error_mqg={q['energy_error_mqg']}")
    if q["n_shots"] != N_SHOTS:
        errors.append(f"n_shots={q['n_shots']}")
    return errors


def main() -> None:
    base, q, cfl = experiment()
    print("sin qang:", {k: round(v, 9) for k, v in base.items() if k not in ("common_scale", "shot_budget_mqg")})
    print("con qang:", {k: round(v, 6) for k, v in q.items() if k in ("displacement_error_mqg","velocity_error_mqg","arrival_error_mqg","energy_error_mqg","shot_sigma_mqg","max_abs_error_mqg")})
    print("cfl:", round(cfl, 6), "n_shots:", q["n_shots"])
    errors = check()
    assert errors == [], errors
    print("verify_cap100: OK")


if __name__ == "__main__":
    main()
