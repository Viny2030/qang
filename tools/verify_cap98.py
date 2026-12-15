"""tools/verify_cap98.py - verificación reproducible del cap. 98 (aire).

Ejecuta la prueba rápida determinista de `qang.qatmos` y contrasta la lectura
sin qang frente a la lectura con qang. Sólo imprime métricas resumen.

    python tools/verify_cap98.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang import qatmos as A  # noqa: E402

NX = NY = 32
DX = DY = 1000.0
U, V = 8.0, 3.0
DT = 60.0
N_STEPS = 5
KAPPA_BASE, KAPPA_MEAS = 0.0, 50.0
N_SHOTS = 10000


def experiment() -> tuple[dict[str, float], dict[str, float]]:
    """Devuelve (baseline sin qang, lectura con qang) para el mismo estado."""
    f0 = A.gaussian_blob_2d(
        NX,
        NY,
        10.0,
        (15000.0, 15000.0),
        (4000.0, 4000.0),
        dx=DX,
        dy=DY,
    )
    truth_f, meas_f = f0.copy(), f0.copy()
    for _ in range(N_STEPS):
        truth_f = A.advection_diffusion_step(
            truth_f, U, V, DT, DX, DY, KAPPA_BASE
        )
        meas_f = A.advection_diffusion_step(
            meas_f, U, V, DT, DX, DY, KAPPA_MEAS
        )
    truth = {
        "field_mean": float(truth_f.mean()),
        "wind_speed": math.hypot(U, V),
        "wind_dir_rad": math.atan2(V, U),
    }
    measured = {
        "field_mean": float(meas_f.mean()),
        "wind_speed": 8.6,
        "wind_dir_rad": 0.37,
    }
    return (
        A.compare_without_qang(truth, measured),
        A.compare_with_qang(truth, measured, 1.0, 10.0, N_SHOTS),
    )


def check() -> list[str]:
    """Errores de consistencia del contraste; lista vacía si todo está bien."""
    base, q = experiment()
    errors: list[str] = []
    if not math.isnan(base["common_scale"]):
        errors.append("sin qang: common_scale debería ser NaN")
    if not math.isnan(base["shot_budget_mqg"]):
        errors.append("sin qang: shot_budget_mqg debería ser NaN")
    if not math.isclose(q["wind_dir_error_qga"], 1.7872033340472286, abs_tol=1e-6):
        errors.append(f"wind_dir_error_qga={q['wind_dir_error_qga']}")
    if not math.isclose(q["wind_error_mqg"], 3.2662297275666012, abs_tol=1e-6):
        errors.append(f"wind_error_mqg={q['wind_error_mqg']}")
    if not math.isclose(
        q["wind_dir_shot_sigma_mqg"], 3.6161543196496186, abs_tol=1e-6
    ):
        errors.append(f"wind_dir_shot_sigma_mqg={q['wind_dir_shot_sigma_mqg']}")
    if q["n_shots"] != N_SHOTS:
        errors.append(f"n_shots={q['n_shots']}")
    return errors


def main() -> None:
    base, q = experiment()
    print("sin qang:", {k: round(v, 6) for k, v in base.items() if k != "common_scale"})
    print(
        "con qang:",
        {
            k: round(v, 6)
            for k, v in q.items()
            if k in ("field_error_mqg", "wind_error_mqg", "wind_dir_error_qga",
                     "wind_dir_shot_sigma_mqg", "max_abs_error_mqg")
        },
    )
    errors = check()
    assert errors == [], errors
    print("verify_cap98: OK")


if __name__ == "__main__":
    main()
