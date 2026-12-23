"""tools/verify_domain_fluidos.py - Contraste sin qang vs. con qang en fluidos (F1-F4).

Verifica los ganchos declarados en `book/es/apendice_h.qmd` (fila fluidos F1-F4)
con API real: `qang.qfluids` (hidrodinamica 2D y lecturas qg),
`qang.integrations.jax` (F1/F2), `qang.qstring` (F2), `qang.channels` (F3)
y `qang.geometric` (F4). Determinista, seed=175002, sin dataset ni hardware.

Sin `measured_gain`: identidades de reexpresion y cierre de Kraus; los modelos
fisicos de fluidos reales siguen `sin_verificar`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang import channels, geometric, qfluids, qstring  # noqa: E402
from qang.integrations import jax as qj  # noqa: E402

SEED = 175002
N = 8
DX = DY = 0.1
QS = (-0.75, -0.5, 0.0, 0.5, 0.75)
PAULI = (
    np.array([[0, 1], [1, 0]], complex),
    np.array([[0, -1j], [1j, 0]], complex),
    np.array([[1, 0], [0, -1]], complex),
)


def _stats(values):
    a = np.asarray(values, dtype=float)
    return float(np.mean(a)), float(np.std(a)), float(np.var(a))


def _grid():
    x = np.arange(N) * DX
    xx, yy = np.meshgrid(x, x, indexing="ij")
    return xx, yy


def verify() -> dict:
    rng = np.random.default_rng(SEED)
    xx, yy = _grid()

    # --- A. qang.qfluids: Navier-Stokes / calor / onda + lecturas qg (Agua, cap. 92)
    u = np.sin(2.0 * math.pi * xx) * np.cos(2.0 * math.pi * yy)
    v = -np.cos(2.0 * math.pi * xx) * np.sin(2.0 * math.pi * yy)
    omega = qfluids.vorticity(u, v, DX, DY)
    omega_fd = np.gradient(v, DX, axis=1) - np.gradient(u, DY, axis=0)
    omega_exact = 4.0 * math.pi * np.sin(2.0 * math.pi * xx) * np.sin(2.0 * math.pi * yy)
    T = 300.0 * (1.0 + 0.5 * (0.5 + 0.5 * np.sin(2.0 * math.pi * xx)))
    T_ref = 300.0
    p = 101325.0 * (1.0 + 0.01 * np.cos(2.0 * math.pi * yy))
    p_ref = 101325.0
    qg_T = qfluids.temperature_reading_qg(T, T_ref)
    qg_p = qfluids.pressure_reading_qg(p, p_ref)
    sigma = qfluids.shot_noise_milliqang_fluid(qg_T, 10000)
    n_shots = qfluids.shots_for_resolution_fluid(10.0, qg_T)
    T_next = qfluids.heat_equation_step(T, alpha=1e-3, dt=0.01, dx=DX, dy=DY)
    p_next, vx_next, vy_next = qfluids.acoustic_wave_step(
        1e3 * np.cos(2.0 * math.pi * xx), u, v, c=1500.0, dt=1e-5, dx=DX, dy=DY
    )
    fluid_sin = {
        "K": 0.5 * np.mean(u * u + v * v),
        "Omega": float(np.mean(omega_fd ** 2)),
        "qg_T": float(np.mean((T - T_ref) / (T + T_ref))),
        "qg_p": float(np.mean((p - p_ref) / (p + p_ref))),
        "sigma_mqg": 1000.0 * math.sqrt(1.0 - qg_T ** 2) / math.sqrt(10000),
    }
    fluid_con = {
        "K": qfluids.kinetic_energy_qg(u, v, rho=1.0),
        "Omega": qfluids.enstrophy_qg(omega),
        "qg_T": qg_T,
        "qg_p": qg_p,
        "sigma_mqg": sigma,
    }
    fluid_gap = max(abs(fluid_sin[k] - fluid_con[k]) for k in fluid_sin)
    omega_gap = float(np.max(np.abs(omega - omega_exact)))
    heat_mean, heat_std, heat_var = _stats(T_next - T)
    wave_mean, wave_std, wave_var = _stats(p_next - 1e3 * np.cos(2.0 * math.pi * xx))

    # --- B. F1: transicion y lectura qg_Z sin/con trigonometria explicita
    sin_T, con_T = [], []
    for q in QS:
        theta = math.acos(q)
        c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
        sin_T.append(np.array([[c * c, s * s], [s * s, c * c]]))
        con_T.append(np.asarray(qj.transition_matrix(q), dtype=float))
    f1_gap = max(float(np.max(np.abs(a - b))) for a, b in zip(sin_T, con_T))
    p0s = np.linspace(0.1, 0.9, 9)
    f1_p0_gap = max(abs(float(qj.qg_from_p0(float(p))) - (2.0 * float(p) - 1.0)) for p in p0s)

    # --- C. F2: filtro de peso, curvatura y deficit disipativo
    probs = rng.random(2 ** 4)
    probs /= probs.sum()
    bits = np.array([[(idx >> (3 - k)) & 1 for k in range(4)] for idx in range(16)], dtype=float)
    mask = bits.sum(axis=1) == 2
    sin_qz = 1.0 - 2.0 * (probs * mask) @ bits / (probs @ mask)
    con_qz, kept = qj.filtered_qg_z(probs, 4, 2)
    f2_filter_gap = float(np.max(np.abs(sin_qz - np.asarray(con_qz))))
    f2_kept_gap = abs(float(kept) - float(probs @ mask))
    f2_curv_gap = max(
        abs(float(qj.information_curvature(q)) - 1.0 / (math.log(2.0) * (1.0 - q * q)))
        for q in QS
    )
    rs = np.array([[0.3, 0.2, q] for q in QS])
    f2_def_gap = float(np.max(np.abs(np.asarray(qj.dissipative_deficit(rs)) - np.sqrt(1.0 - np.sum(rs * rs, axis=1)))))
    states = np.arange(2 ** 8)
    p8 = rng.random(2 ** 8)
    p8 /= p8.sum()
    w4 = sum((states >> (7 - k)) & 1 for k in range(4))
    sin_var = float(np.sum(p8 * w4 * w4) - np.sum(p8 * w4) ** 2)
    f2_var_gap = abs(qstring.block_weight_variance(states, p8, 8, 4) - sin_var)

    # --- D. F3: canales como mapas afines del vector qg y cierre de Kraus
    r = np.array([0.4, -0.2, 0.5])
    sin_rho = (np.eye(2) + sum(r[i] * PAULI[i] for i in range(3))) / 2.0
    cases = [
        ("amplitude_damping", channels.amplitude_damping(0.1), (1 - 0.1) * r[2] + 0.1),
        ("phase_damping", channels.phase_damping(0.05), r[2]),
        ("thermal_relaxation", channels.thermal_relaxation(1.0, 10.0, 5.0, 0.2),
         math.exp(-0.1) * r[2] + (1 - math.exp(-0.1)) * (1 - 2 * 0.2)),
    ]
    f3_gaps = {}
    for name, kraus, closed_z in cases:
        cp = np.eye(2) - sum(K.conj().T @ K for K in kraus)
        err_cp = float(np.max(np.abs(cp)))
        out = channels.apply_kraus(kraus, sin_rho)
        sin_z = float(np.real(np.trace(PAULI[2] @ out)))
        con_z = float(channels.qg_after(kraus, r)[2])
        f3_gaps[name] = (err_cp, abs(sin_z - con_z), abs(con_z - closed_z))

    # --- E. F4: fase geometrica como angulo solido y como fraccion de vuelta qg_Phi
    path = np.array([[math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]
                     for th, ph in [(math.pi / 3, 0.0), (math.pi / 3, 2 * math.pi / 3),
                                    (math.pi / 3, 4 * math.pi / 3)]])
    omega = geometric.solid_angle(path)
    gamma = geometric.berry_phase_from_solid_angle(omega)
    spinors = [
        np.array([
            math.cos(math.acos(float(z)) / 2.0),
            np.exp(1j * math.atan2(float(y), float(x))) * math.sin(math.acos(float(z)) / 2.0),
        ])
        for x, y, z in path
    ]
    prod = 1.0 + 0.0j
    for k in range(len(spinors)):
        prod *= np.vdot(spinors[k], spinors[(k + 1) % len(spinors)])
    sin_turns = (-float(np.angle(prod)) / (2.0 * math.pi)) % 1.0
    con_turns = geometric.geometric_phase_qg(path).phi
    f4_gap = max(abs(sin_turns - con_turns), abs(sin_turns - (gamma / (2.0 * math.pi)) % 1.0))

    total_gap = max(
        fluid_gap, f1_gap, f1_p0_gap, f2_filter_gap, f2_kept_gap,
        f2_curv_gap, f2_def_gap, f2_var_gap,
        *(max(v) for v in f3_gaps.values()),
        f4_gap,
    )
    return {
        "fluid_sin": fluid_sin, "fluid_con": fluid_con, "fluid_gap": fluid_gap,
        "omega_gap": omega_gap, "heat": (heat_mean, heat_std, heat_var),
        "wave": (wave_mean, wave_std, wave_var), "n_shots": n_shots,
        "f1_gap": f1_gap, "f1_p0_gap": f1_p0_gap,
        "f2": (f2_filter_gap, f2_kept_gap, f2_curv_gap, f2_def_gap, f2_var_gap, sin_var),
        "f3": f3_gaps, "f4": (omega, gamma, sin_turns, con_turns, f4_gap),
        "total_gap": total_gap,
    }


def main() -> None:
    r = verify()
    fs, fc = r["fluid_sin"], r["fluid_con"]
    print(f"backend=python-numpy seed={SEED} status=exact (sin qang vs con qang)")
    print(f"total_max_gap={r['total_gap']:.3e} sin_dataset sin_hardware sin_measured_gain")
    for k in fs:
        print(f"qfluids.{k}: sin_qang={fs[k]:.6f} con_qang={fc[k]:.6f} gap={abs(fs[k]-fc[k]):.3e}")
    print(f"vorticia_discreta_vs_analitica_max={r['omega_gap']:.6e} (discretizacion, no identidad)")
    heat, wave = r["heat"], r["wave"]
    print(
        "evolucion_1_paso: "
        f"calor(media={heat[0]:.3e},desvio={heat[1]:.3e},varianza={heat[2]:.3e}); "
        f"onda(media={wave[0]:.3e},desvio={wave[1]:.3e},varianza={wave[2]:.3e})"
    )
    print(
        "F1_F2: "
        f"transition_gap={r['f1_gap']:.3e} qg_from_p0_gap={r['f1_p0_gap']:.3e} "
        f"filter_gap={r['f2'][0]:.3e} kept_gap={r['f2'][1]:.3e} "
        f"curv_gap={r['f2'][2]:.3e} deficit_gap={r['f2'][3]:.3e} "
        f"block_var_gap={r['f2'][4]:.3e} block_var={r['f2'][5]:.6f}"
    )
    for name, (cp, sag, cfd) in r["f3"].items():
        print(f"F3.{name}: kraus_cp={cp:.3e} sin_vs_con_gap={sag:.3e} closed_form_gap={cfd:.3e}")
    om, gam, st, ct, gap = r["f4"]
    print(f"F4: Omega={om:.6f} rad gamma={gam:.6f} qg_Phi_sin={st:.6f} qg_Phi_con={ct:.6f} gap={gap:.3e}")
    print(f"qg_Z(T)={fc['qg_T']:.6f} m-qg={1000.0*fc['qg_T']:.6f} N_delta(10 m-qg)={r['n_shots']}")
    print("limite: identidades/QFT sobre ganchos internos; sin dataset ni benchmark de fluidos reales")
    assert r["total_gap"] < 1e-12, "sin qang y con qang no coinciden"
    assert math.isfinite(r["omega_gap"]), "vorticia discreta no finita"
    print("verify_domain_fluidos: OK (exact re-expression; no measured gain)")


if __name__ == "__main__":
    main()
