# tools/verify_cap95.py
"""Cap. 95 — verifica: lectura vectorial NV, resta de sesgo, mapa fase-inercial,
grávimetro atómico, inversión afín de lectura, ruido de disparo y fracción
mantenida T1 (`qang.qsensors`).

No afirma ventaja de sensor, parámetros orbitales/inerciales ni hardware.

    python tools/verify_cap95.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang import qsensors as S  # noqa: E402

SEED = 175002


def _close(a: float, b: float, tol: float = 1e-9) -> None:
    assert math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol), (a, b)


def main() -> None:
    # Vector NV: devuelve (qg_X, qg_Y, qg_Z, r) con r = norma
    qx, qy, qz, r = S.nv_vector_reading_qg(0.3, -0.4, 0.5)
    _close(qx, 0.3) and _close(qy, -0.4) and _close(qz, 0.5)
    _close(r, math.sqrt(0.3**2 + 0.4**2 + 0.5**2))
    _close(r, 0.7071067811865476)
    _close(S.nv_vector_reading_qg(0.0, 0.0, 1.0)[3], 1.0)
    _close(S.nv_vector_reading_qg(0.0, 0.0, 0.0)[3], 0.0)

    # Resta de sesgo: lectura corregida = medida - sesgo, en qg y m-qg
    _close(S.nv_magnetometer_bias_qg(0.5, 0.1), 0.4)
    _close(S.nv_magnetometer_bias_qg(-0.2, 0.3), -0.5)
    _close(1000.0 * S.nv_magnetometer_bias_qg(0.5, 0.1), 400.0)

    # Mapa fase-inercial: qg_Z = cos(Phi)
    for phase in (0.0, math.pi / 3, math.pi / 2, math.pi):
        _close(S.inertial_phase_to_qg(phase), math.cos(phase))
    _close(S.inertial_phase_to_qg(0.0), 1.0)

    # Grávimetro atómico: (g - g_ref)/(g + g_ref) para cada lectura
    top, bottom = S.atomic_gradiometer_reading_qg(10.0, 5.0, g_ref=9.8)
    _close(top, (10.0 - 9.8) / (10.0 + 9.8))
    _close(bottom, (5.0 - 9.8) / (5.0 + 9.8))
    _close(S.atomic_gradiometer_reading_qg(9.8, 9.8, g_ref=9.8)[0], 0.0)
    assert -1.0 <= top <= 1.0 and -1.0 <= bottom <= 1.0

    # Inversión afín: m_crudo = (1-e01-e10) m + 1000(e10-e01) se revierte
    e01, e10 = 0.02, 0.03
    for m_true in (-500.0, 0.0, 100.0, 800.0):
        m_raw = (1.0 - e01 - e10) * m_true + 1000.0 * (e10 - e01)
        _close(S.readout_affine_invert(m_raw, e01, e10), m_true)
    # Alias de eco idéntico
    _close(S.echo_invert_readout(100.0, 0.02, 0.03), S.readout_affine_invert(100.0, 0.02, 0.03))

    # Ruido de disparo: sigma_m = 1000 sqrt(1-qg^2)/sqrt(N)
    for qg_z in (-0.6, 0.0, 0.8):
        for shots in (100, 10_000):
            expected = 1000.0 * math.sqrt(1.0 - qg_z**2) / math.sqrt(shots)
            _close(S.shot_noise_sensor_milliqang(qg_z, shots), expected)
    assert S.shot_noise_sensor_milliqang(0.0, 100) > S.shot_noise_sensor_milliqang(0.0, 10_000)

    # Fracción mantenida T1: K = (1-gamma)^(k d)
    _close(S.kept_fraction_t1_sensor(0.01, 2, 10), 0.99**20)
    _close(S.kept_fraction_t1_sensor(0.0, 5, 5), 1.0)
    assert S.kept_fraction_t1_sensor(0.1, 1, 1) > S.kept_fraction_t1_sensor(0.1, 1, 2)

    print({
        "media": 0.0, "desvio": 0.0, "varianza": 0.0,
        "qg": "qg vectorial/m-qg; m-qg no es Tesla, m/s^2 ni metro",
        "backend": "exact-numpy", "seed": SEED,
        "r": round(r, 9), "qg_Z_inercial": S.inertial_phase_to_qg(0.0),
        "sigma_m": S.shot_noise_sensor_milliqang(0.0, 10_000),
        "K_T1": round(S.kept_fraction_t1_sensor(0.01, 2, 10), 9),
        "m_verdadero": round(S.readout_affine_invert(100.0, 0.02, 0.03), 6),
    })
    print("verify_cap95: OK; datos de sensores reales y hardware siguen sin_verificar")


if __name__ == "__main__":
    main()
