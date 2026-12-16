"""tools/verify_cap101.py - verificación reproducible del cap. 101 (tiempo).

Contrasta la lectura sin qang frente a la lectura con qang (`qang.qchronos`)
para un reloj Ramsey con desfase markoviano y una evolución en tiempo
imaginario. Imprime sólo métricas resumen.

    python tools/verify_cap101.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang import qchronos as Q  # noqa: E402

OMEGA = 1.0            # rad/s, parámetro declarado por el llamante
T = math.pi / 2.0      # s, tiempo de Ramsey (punto óptimo phi = pi/2)
T2 = 10.0              # s, tiempo de desfase
BIAS = 0.02            # sesgo relativo en omega
TAU = 1.0              # tiempo imaginario
DH = 1.0               # m, separación de relojes (sólo en el módulo)
N_SHOTS = 10000


def _state(omega: float) -> dict[str, float]:
    contrast = Q.contrast_ramsey(T, T2)
    phi = omega * T
    return {
        "phase_rad": phi,
        "qg_z": contrast * math.cos(phi),
        "imag_time_qz": Q.imaginary_time_qz(omega, TAU),
    }


def experiment() -> tuple[dict[str, float], dict[str, float], float]:
    truth = _state(OMEGA)
    measured = _state(OMEGA * (1.0 + BIAS))
    contrast = Q.contrast_ramsey(T, T2)
    return (
        Q.compare_without_qang(truth, measured),
        Q.compare_with_qang(truth, measured, contrast, N_SHOTS),
        contrast,
    )


def check() -> list[str]:
    base, q, contrast = experiment()
    errors: list[str] = []
    if not math.isnan(base["common_scale"]) or not math.isnan(base["shot_budget_qga"]):
        errors.append("sin qang: escala común y presupuesto deberían ser NaN")
    if not math.isclose(contrast, 0.8546359991532334, abs_tol=1e-12):
        errors.append(f"contrast={contrast}")
    expected = {
        "phase_error_qga": 5.000000000000007,
        "qg_z_reading_mqg": -26.844765468897656,
        "qg_z_error_mqg": -26.84476546889771,
        "imag_time_error_mqg": -8.272379953135566,
        "fisher_phase_per_shot": 0.7302082679482266,
        "shot_sigma_qga": 1.8625020465129822,
        "max_abs_error_mqg": 26.84476546889771,
        "max_abs_error_qga": 5.000000000000007,
    }
    for key, value in expected.items():
        if not math.isclose(q[key], value, abs_tol=1e-6):
            errors.append(f"{key}={q[key]}")
    if q["n_shots"] != N_SHOTS:
        errors.append(f"n_shots={q['n_shots']}")
    # humo: trayectoria varQTE concuerda con la solución analítica
    var_end = Q.varqte_ry_trajectory(OMEGA, TAU, 200)[-1]
    if not math.isclose(float(var_end), Q.imaginary_time_qz(OMEGA, TAU), abs_tol=5e-3):
        errors.append(f"varqte_end={var_end}")
    return errors


def main() -> None:
    base, q, contrast = experiment()
    print("sin qang:", {k: round(v, 9) for k, v in base.items() if k not in ("common_scale", "shot_budget_qga")})
    print("con qang:", {k: round(v, 6) for k, v in q.items() if k != "n_shots"})
    print("contrast:", round(contrast, 6), "n_shots:", q["n_shots"])
    print("clock_redshift_qga:", round(Q.clock_redshift_qga(OMEGA, T, DH), 18))
    errors = check()
    assert errors == [], errors
    print("verify_cap101: OK")


if __name__ == "__main__":
    main()
