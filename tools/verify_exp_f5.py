"""F5 — pares radicales: verificacion de la fase de Larmor a 50 microtesla y
del singlete de peso 1 en 2 qubits, con resolucion angular 65536 shots.

Hipotesis H5 (propuesta, `unverified`): la fase de Larmor a 50 microtesla es
1.40 MHz y el rendimiento de singlete depende de la orientacion del campo;
la magnetorrecepcion in vivo permanece sin verificar.
Teorema T5 (`exact`): omega_L/2pi = g*mu_B*B/h ~ 28.0 GHz/T * B. En el modelo
de Ritz et al. 2000 (dos electrones y dos nucleos de espin 1/2, k = 1/us,
theta = 68 grados) el rendimiento de TRIPLETE Phi_T pasa de 0.562 a campo cero
a 0.715 a 0.5 G; se calcula aqui. El texto del articulo dice 0.74 a 0.5 G, pero
su figura 3 llega a unos 0.715.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qang.sectors import filter_distribution
from tools.verify_exp_common import (
    DELTA_5SIGMA_QGA,
    N_ESTIMATES,
    SEED,
    SHOTS,
    circular_distance_qga,
    emit,
    falsify_angular,
    noisy_phase_samples,
    signal_phase_qga,
)

MU_B_J_PER_T = 9.2740100783e-24
H_J_S = 6.62607015e-34
G_FACTOR = 2.0
B_TESLA = 50e-6
A1_DIAG_MT = (1.0, 1.0, 0.0)
A2_ISO_MT = 0.5
K_INV_US = 1.0
TAU_US = 1.0
THETA_DEG = 68.0
LARMOR_MHZ_STATED = 1.40


def triplet_yield(theta_deg: float, b_tesla: float) -> float:
    """Phi_T = 1 - k int e^{-kt} <P_S>(t) dt, con estado inicial singlete."""
    half = [np.array(m, dtype=complex) / 2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]

    def site(op: np.ndarray, k: int) -> np.ndarray:
        out = np.array([[1.0 + 0j]])
        for i in range(4):
            out = np.kron(out, op if i == k else np.eye(2))
        return out

    s1, s2, i1, i2 = ([site(o, k) for o in half] for k in range(4))
    gamma = 2.0 * np.pi * G_FACTOR * MU_B_J_PER_T / H_J_S / 1e6  # rad/us/T
    theta = np.radians(theta_deg)
    b = b_tesla * np.array([np.sin(theta), 0.0, np.cos(theta)])
    ham = sum(gamma * b[x] * (s1[x] + s2[x]) for x in range(3))
    ham = ham + sum(gamma * A1_DIAG_MT[x] * 1e-3 * s1[x] @ i1[x] for x in range(3))
    ham = ham + sum(gamma * A2_ISO_MT * 1e-3 * s2[x] @ i2[x] for x in range(3))
    proj = np.eye(16) / 4 - sum(a @ c for a, c in zip(s1, s2))
    energy, vec = np.linalg.eigh(ham)
    rho = vec.conj().T @ (proj / np.trace(proj).real) @ vec
    obs = vec.conj().T @ proj @ vec
    weight = K_INV_US / (K_INV_US + 1j * (energy[:, None] - energy[None, :]))
    return float(1.0 - np.real(np.sum(rho * obs.T * weight)))


def main() -> None:
    """Ejecuta la verificacion F5 y emite filas con etiqueta de evidencia."""
    rng = np.random.default_rng(SEED)
    gamma_ghz_per_t = G_FACTOR * MU_B_J_PER_T / H_J_S / 1e9
    larmor_mhz_derived = gamma_ghz_per_t * 1e9 * B_TESLA / 1e6
    larmor_cycles = LARMOR_MHZ_STATED * TAU_US
    signal = round(larmor_cycles % 1.0, 12)
    prediction = signal_phase_qga(signal)
    control_signal = (signal + 0.05) % 1.0
    control_prediction = signal_phase_qga(control_signal)
    control_separation = circular_distance_qga(prediction, control_prediction)
    samples = noisy_phase_samples(signal, rng)
    verdict, hits, p_value = falsify_angular(prediction, samples)
    control_verdict, control_hits, control_p = falsify_angular(control_prediction, samples)

    phi_t_0g = triplet_yield(THETA_DEG, 0.0)
    phi_t_0p5g = triplet_yield(THETA_DEG, B_TESLA)
    phi_t_axis = triplet_yield(0.0, B_TESLA)

    singlet = np.array([0.0, 0.5, 0.5, 0.0])
    filtered, kept = filter_distribution(singlet, 2, 1)

    emit(
        "verify_exp_f5 — pares radicales / Larmor",
        [
            ("shots", SHOTS, "exact"),
            ("5sigma_qga", round(DELTA_5SIGMA_QGA, 6), "exact"),
            ("g_factor", G_FACTOR, "exact"),
            ("B_uT", 50.0, "exact"),
            ("gamma_L_over_2pi_GHz_per_T", round(gamma_ghz_per_t, 9), "exact"),
            ("f_L_derived_MHz", round(larmor_mhz_derived, 9), "exact"),
            ("f_L_stated_MHz", LARMOR_MHZ_STATED, "exact"),
            ("A1_diag_mT", list(A1_DIAG_MT), "exact"),
            ("A2_iso_mT", A2_ISO_MT, "exact"),
            ("k_inv_us", K_INV_US, "exact"),
            ("tau_us", TAU_US, "exact"),
            ("theta_deg", THETA_DEG, "exact"),
            ("Phi_T_0G", round(phi_t_0g, 3), "simulado"),
            ("Phi_T_0p5G", round(phi_t_0p5g, 3), "simulado"),
            ("Phi_T_0p5G_theta0", round(phi_t_axis, 3), "simulado"),
            ("larmor_cycles", round(larmor_cycles, 12), "exact"),
            ("signal_mod1", signal, "exact"),
            ("phase_pred_qga", round(prediction, 6), "exact"),
            ("control_pred_qga", round(control_prediction, 6), "exact"),
            ("control_separation_qga", round(control_separation, 6), "exact"),
            ("phase_mean_qga", round(float(np.mean(samples)), 6), "simulado"),
            ("hits", f"{hits}/{N_ESTIMATES}", "simulado"),
            ("p_upper", p_value, "simulado"),
            ("decision", verdict, "simulado"),
            ("control_hits", f"{control_hits}/{N_ESTIMATES}", "simulado"),
            ("control_p_upper", control_p, "simulado"),
            ("control_decision", control_verdict, "simulado"),
            ("singlet_kept_fraction", round(float(kept), 6), "exact"),
            ("singlet_kept_count", int(np.count_nonzero(filtered > 0)), "exact"),
            ("singlet_filtered_sum", round(float(filtered.sum()), 6), "exact"),
            (
                "in_vivo_magnetoreception",
                "orientacion del rendimiento de singlete no verificada in vivo",
                "unverified",
            ),
        ],
    )
    assert abs(gamma_ghz_per_t - 27.992489872) < 1e-8
    assert abs(larmor_mhz_derived - 1.399624494) < 1e-8
    assert round(larmor_mhz_derived, 2) == LARMOR_MHZ_STATED
    assert abs(signal - 0.40) < 1e-12
    assert abs(prediction - 400.0) < 1e-6
    assert abs(control_separation - 50.0) < 1e-6
    assert abs(float(kept) - 1.0) < 1e-12
    assert abs(float(filtered.sum()) - 1.0) < 1e-12
    assert int(np.count_nonzero(filtered > 0)) == 2
    assert abs(phi_t_0g - 0.562) < 1e-3
    assert abs(phi_t_0p5g - 0.715) < 1e-3
    assert abs(phi_t_axis - 0.563) < 1e-3
    assert verdict == "confirmada" and control_verdict == "refutada"
    print("verify_exp_f5: OK")


if __name__ == "__main__":
    main()
