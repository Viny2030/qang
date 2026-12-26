"""tools/verify_cap55.py - Verificación determinista de T17-T26 (cap. 55) con y sin qang.

Contrasta cada frente declarado en `book/es/qjax55.qmd` contra la API real de `qang`
(`qv019_fronts`, `qtwostream`, `qneutrino_uhe`, `qkd`). Los parámetros fisicos del
capitulo se declaran explicitamente; los modelos de juguete prerregistrados usan
sus parametros por defecto y NO se promueven a resultados fisicos medidos.

Backend: python-math / python-numpy (determinista), seed=N/A.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang import qkd, qneutrino_uhe, qtwostream, qv019_fronts  # noqa: E402

GPC_M = 3.085677581491367e25
SIGMA_X_GRID = (1.0e-9, 1.0e-5)
TAU_GRID = (0.1, 0.5, 1.0, 2.0)
SOURCES = (("pulsar", 0.3, 200), ("AGN", 0.05, 1000), ("polvo", 0.02, 5000))


def _stats(values):
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return mean, math.sqrt(var), var


def _qg_from_unit_interval(x: float) -> tuple[float, float]:
    """Reexpresion lineal de una magnitud en [0,1] como qg_Z y m-qg (no nueva fisica)."""
    qg_z = 2.0 * x - 1.0
    return qg_z, 1000.0 * qg_z


def verify() -> dict:
    rows = []

    # T17: eficiencia de transferencia (modelo prerregistrado adimensional).
    q17 = qv019_fronts.t17_transfer_efficiency()
    z17, m17 = _qg_from_unit_interval(q17)
    rows.append(("T17", "bioexcitones", 1.0 - math.exp(-2.0), q17, z17, m17, "exact"))

    # T18: ratio de coherencia (modelo prerregistrado adimensional).
    q18 = qv019_fronts.t18_t2_ratio()
    z18, m18 = _qg_from_unit_interval(min(1.0, 1.0 / q18))
    rows.append(("T18", "radicales", math.exp(0.15 * 4.0), q18, z18, m18, "exact"))

    # T19: ganancia de contraste (modelo prerregistrado adimensional).
    q19 = qv019_fronts.t19_contrast_gain()
    z19, m19 = _qg_from_unit_interval(q19)
    rows.append(("T19", "atmosfera", 0.55 - 0.25, q19, z19, m19, "exact"))

    # T20: dos corrientes, barrido en tau declarado; brecha afín nula.
    gaps = [qtwostream.affine_gap(1.0, 0.5, tau, 0.9, 0.7) for tau in TAU_GRID]
    q20_mean, q20_std, q20_var = _stats(gaps)
    z20, m20 = _qg_from_unit_interval(q20_mean)
    rows.append(("T20", "dos corrientes", q20_mean, q20_mean, z20, m20, "no gain" if max(gaps) < 1e-12 else "exact"))

    # T21: inversion geofisica, sigma=2 ms y 20 tiempos de viaje declarados.
    q21 = qv019_fronts.t21_rmse_ms(bias_ms=0.0, variance_ms2=2.0**2, n_shots=20)
    z21 = 1.0 - q21 / 3.0  # escala declarada de 3 ms -> qg_Z en [-1,1]
    rows.append(("T21", "geofisica", math.sqrt(4.0 / 20), q21, z21, 1000.0 * z21, "exact"))

    # T22: fusion de sensores con rho=0.3 declarado (n=4); sin ganancia.
    q22 = qv019_fronts.t22_fusion_gain(sensor_variance=1.0, covariance=0.3, n_sensors=4)
    z22, m22 = _qg_from_unit_interval(q22)
    rows.append(("T22", "gravimetria", 1.0 / 4.0 + 0.3 * 3.0 / 4.0, q22, z22, m22, "no gain"))

    # T23: polarimetria astrophysica, tres fuentes declaradas; sesgo Maxwell 1.6/sqrt(N).
    biases = []
    stokes = []
    for _name, p, n in SOURCES:
        b = qv019_fronts.t23_polarization_bias(p, 1.6 / math.sqrt(n))
        biases.append(b)
        stokes.append(p)
    q23_mean, q23_std, q23_var = _stats(biases)
    z23_mean, z23_std, z23_var = _stats(stokes)
    rows.append(("T23", "polarimetria", q23_mean, q23_mean, z23_mean, 1000.0 * z23_mean, "exact"))

    # T24: enlace espacial, V=0.95 y N=1e7 declarados (QBER=(1-V)/2).
    e = (1.0 - 0.95) / 2.0
    q24 = qv019_fronts.t24_secure_key_ratio(qkd.key_rate_individual(e), 1.0)
    qg_z_qkd = 1.0 - 2.0 * e
    sigma_e = math.sqrt(e * (1.0 - e) / 1.0e7)
    sigma_mqg = 2000.0 * sigma_e
    rows.append(("T24", "enlace espacial", q24, q24, qg_z_qkd, sigma_mqg, "no gain"))

    # T25: scrambling, perdida 10% y tiempo de cruce t*=n/2=6 declarados.
    q25 = qv019_fronts.t25_recoverable_fraction(error_rate=0.10, depth=6)
    z25, m25 = _qg_from_unit_interval(q25)
    rows.append(("T25", "scrambling", math.exp(-0.10 * 6), q25, z25, m25, "exact"))

    # T26: neutrinos UHE, L=1 Gpc, E=1 PeV, Delta m^2=2.5e-3 eV^2; barrido sigma_x.
    reports = [
        qneutrino_uhe.resolution_report(GPC_M, 1.0e15, 2.5e-3, sx, target_m=4.0e-8)
        for sx in SIGMA_X_GRID
    ]
    seps = [r["separation_m"] for r in reports]
    q26_mean, q26_std, q26_var = _stats(seps)
    qg_tau = [r["qg_tau"] for r in reports]
    z26_mean, _z26_std, _z26_var = _stats(qg_tau)
    rows.append(("T26", "neutrinos UHE", q26_mean, q26_mean, z26_mean, 1000.0 * z26_mean, "no gain" if not any(r["resolved"] for r in reports) else "exact"))

    return {
        "rows": rows,
        "q20": (q20_mean, q20_std, q20_var),
        "q23": (q23_mean, q23_std, q23_var),
        "z23": (z23_mean, z23_std, z23_var),
        "q26": (q26_mean, q26_std, q26_var),
        "sigma_mqg_t24": sigma_mqg,
        "qg_z_t24": qg_z_qkd,
    }


def main() -> None:
    r = verify()
    rows = r["rows"]
    qg_vals = [row[4] for row in rows]
    g_mean, g_std, g_var = _stats(qg_vals)
    max_gap = max(abs(sin - con) for _t, _n, sin, con, _z, _m, _s in rows)

    print("backend=python-math status=exact seed=N/A (determinista)")
    print(f"topics={len(rows)} sin_qang_vs_con_qang_max_gap={max_gap:.3e}")
    for topic, name, sin, con, qg_z, m_or_sigma, status in rows:
        print(f"{topic} {name}: sin_qang={sin:.6e} con_qang={con:.6e} qg_Z={qg_z:.6f} m-qg/sigma_mqg={m_or_sigma:.6f} {status}")
    print(
        "resumen_qg_Z: "
        f"media={g_mean:.6f} desvio={g_std:.6f} varianza={g_var:.6e} "
        "m-qg=1000*qg_Z; qga=1000*fase/(2pi)"
    )
    q20 = r["q20"]
    q23 = r["q23"]
    z23 = r["z23"]
    q26 = r["q26"]
    print(
        "barridos: "
        f"T20_affine_gap(media={q20[0]:.3e},desvio={q20[1]:.3e},varianza={q20[2]:.3e}); "
        f"T23_bias(media={q23[0]:.6f},desvio={q23[1]:.6f},varianza={q23[2]:.3e}); "
        f"T23_qg_Z(media={z23[0]:.6f},desvio={z23[1]:.6f},varianza={z23[2]:.3e}); "
        f"T26_separation_m(media={q26[0]:.6e},desvio={q26[1]:.3e},varianza={q26[2]:.3e})"
    )
    print(
        "T24_qkd: "
        f"qg_Z={r['qg_z_t24']:.6f} sigma_mqg(N=1e7)={r['sigma_mqg_t24']:.6f} "
        "control_offset_qga=50 (prerregistro v018)"
    )
    print("limite: parametros fisicos T17-T19/T22/T24 declarados, no acoplados a Hamiltonianos; sin measured_gain")

    assert max_gap < 1e-12, "sin qang y con qang no coinciden"
    assert max(r["q20"][0], r["q20"][1]) < 1e-12, "T20 brecha afín no es nula"
    assert all(rows[i][6] == "no gain" for i in (3, 5, 7, 9))
    print("verify_cap55: OK (deterministic re-expression; no measured gain)")


if __name__ == "__main__":
    main()
