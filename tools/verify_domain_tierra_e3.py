"""tools/verify_domain_tierra_e3.py - Contraste sin qang vs. con qang en E3.

Cierra el renglón `ciencias de la Tierra (E1-E3)` sobre la API real de dominio
`qang.qseismo` (onda elastica/acustica 1D en medio homogeneo; cap. 100), con
seed=175004. Verifica identidades de lectura qg/m-qg, presupuesto de disparos
y barrido determinista de sesgo de celeridad; reporta media/desvio/varianza.

Simulación física estándar / exact para conversiones, simulado para diferencias
finitas. Sin inversion sismica, datos reales ni hardware; sin `measured_gain`;
la geofisica real sigue `sin_verificar`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang import qseismo as S  # noqa: E402

SEED = 175004
NX, DX, DT = 201, 10.0, 0.001
C_TRUE = 2000.0
N_STEPS, SOURCE_IDX, RECV_IDX = 900, 20, 140
F0, T0 = 8.0, 0.08
THRESH = 1e-8
DISP_REF, VEL_REF, ENERGY_REF = 1e-6, 1e-5, 1e-9
N_SHOTS = 10000
BIASES = (1.00, 1.02, 1.05)


def _stats(values):
    a = np.asarray(values, dtype=float)
    return float(np.mean(a)), float(np.std(a)), float(np.var(a))


def _run(c: float) -> dict[str, float]:
    u = np.zeros(NX)
    up = np.zeros(NX)
    peak_u = peak_v = energy = 0.0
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
    return {
        "peak_displacement_m": peak_u,
        "peak_velocity_m_s": peak_v,
        "arrival_s": (arr_idx * DT) if arr_idx >= 0 else float("nan"),
        "energy_proxy": energy,
    }


def verify() -> dict:
    truth = _run(C_TRUE)
    cfl = S.cfl_1d_wave(C_TRUE, DT, DX)
    speed_gap = abs(S.wave_speed_m_s(8.0e9, 2000.0) - C_TRUE)
    ricker_sin = (1.0 - 2.0 * (math.pi * F0 * (T0 - T0)) ** 2) * math.exp(-(math.pi * F0 * (T0 - T0)) ** 2)
    ricker_gap = abs(S.ricker_source(T0, F0, T0) - ricker_sin)

    errs = []
    sin_errs = []
    con_errs = []
    identity_gap = 0.0
    base_gap = 0.0
    for bias in BIASES:
        measured = _run(C_TRUE * bias)
        sin_out = S.compare_without_qang(truth, measured)
        con_out = S.compare_with_qang(truth, measured, DISP_REF, VEL_REF, ENERGY_REF, N_SHOTS)
        assert math.isnan(sin_out["common_scale"]) and math.isnan(sin_out["shot_budget_mqg"])
        base_gap = max(base_gap, abs(sin_out["abs_err_peak_displacement_m"]
                                     - abs(measured["peak_displacement_m"] - truth["peak_displacement_m"])))
        pairs = (
            ("peak_displacement_m", "displacement_reading_qg", "displacement_error_mqg", DISP_REF),
            ("peak_velocity_m_s", "velocity_reading_qg", "velocity_error_mqg", VEL_REF),
            ("energy_proxy", "energy_reading_qg", "energy_error_mqg", ENERGY_REF),
            ("arrival_s", None, "arrival_error_mqg", None),
        )
        for key, read_key, err_key, ref in pairs:
            if read_key is not None:
                qg_sin = (measured[key] - ref) / (measured[key] + ref)
                identity_gap = max(identity_gap, abs(con_out[read_key] - qg_sin))
            m_sin = 1000.0 * ((measured[key] - truth[key]) / (measured[key] + truth[key]))
            identity_gap = max(identity_gap, abs(con_out[err_key] - m_sin))
        sigma_sin = 1000.0 * math.sqrt(max(0.0, 1.0 - con_out["displacement_reading_qg"] ** 2)) / math.sqrt(N_SHOTS)
        identity_gap = max(identity_gap, abs(con_out["shot_sigma_mqg"] - sigma_sin))
        errs.append(abs(con_out["displacement_error_mqg"]))
        sin_errs.append(sin_out["abs_err_peak_displacement_m"])
        con_errs.append(con_out["displacement_error_mqg"])

    qg_grid = np.linspace(-0.9, 0.9, 19)
    sigmas = np.asarray([S.shot_noise_milliqang_seismo(float(q), N_SHOTS) for q in qg_grid])
    sigma_gap = float(np.max(np.abs(sigmas - 1000.0 * np.sqrt(1.0 - qg_grid ** 2) / math.sqrt(N_SHOTS))))
    delta = 10.0
    n_req = S.shots_for_resolution_seismo(delta, 0.5)
    budget_gap = abs(S.shot_noise_milliqang_seismo(0.5, n_req) - delta)
    budget_prev = S.shot_noise_milliqang_seismo(0.5, n_req - 1)
    budget_ok = budget_gap < 1e-9 and budget_prev > delta

    total_gap = max(speed_gap, ricker_gap, base_gap, identity_gap, sigma_gap, 0.0 if budget_ok else 1.0)
    return {
        "cfl": cfl, "speed_gap": speed_gap, "ricker_gap": ricker_gap,
        "base_gap": base_gap, "identity_gap": identity_gap, "sigma_gap": sigma_gap,
        "n_req": n_req, "budget_ok": budget_ok,
        "errs": (errs, sin_errs, con_errs),
        "sigma_stats": _stats(sigmas),
        "max_err_stats": _stats(errs),
        "total_gap": total_gap,
    }


def main() -> None:
    r = verify()
    errs, sin_errs, con_errs = r["errs"]
    sm, ss, sv = r["sigma_stats"]
    em, es, ev = r["max_err_stats"]
    print(f"backend=python-numpy seed={SEED} status=exact (sin qang vs con qang; qang.qseismo)")
    print(f"total_max_gap={r['total_gap']:.3e} domain_api=qang.qseismo sin_datos_reales sin_hardware sin_measured_gain")
    print(f"onda_1d: c={C_TRUE:.1f} m/s cfl={r['cfl']:.6f} speed_gap={r['speed_gap']:.3e} ricker_gap={r['ricker_gap']:.3e}")
    print("sin_qang: common_scale=NaN shot_budget_mqg=NaN (escalas fisicas mixtas)")
    print(
        "barrido_celeridad: "
        f"abs_err_disp(media={float(np.mean(sin_errs)):.3e},desvio={float(np.std(sin_errs)):.3e},"
        f"varianza={float(np.var(sin_errs)):.3e}); "
        f"disp_error_mqg(media={em:.6f},desvio={es:.6f},varianza={ev:.6e}); "
        f"baseline_gap={r['base_gap']:.3e}"
    )
    print(
        "identidades_qg: "
        f"readings_y_mqg_gap={r['identity_gap']:.3e} shot_sigma_gap={r['sigma_gap']:.3e} "
        f"sigma_mqg(media={sm:.6f},desvio={ss:.6f},varianza={sv:.6e}) "
        f"N_delta(10 m-qg, qg=0.5)={r['n_req']} minimal={r['budget_ok']}"
    )
    print("limite: medio homogeneo sintetico; sin inversion sismica ni Tierra real; geofisica `sin_verificar`")
    assert r["total_gap"] < 1e-9, "sin qang y con qang no coinciden"
    print("verify_domain_tierra_e3: OK (exact re-expression; no measured gain)")


if __name__ == "__main__":
    main()
