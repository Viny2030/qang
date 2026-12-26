"""F8 — Floquet discrete time crystal: verificacion del desplazamiento de
500 qga entre periodos consecutivos y del sector weight 2 en 4 qubits, con
resolucion angular 65536 shots.

Hipotesis H8 (propuesta): la duplicacion de periodo desplaza la fase de
lectura 500 qga entre periodos consecutivos y eps<0.15 no la destruye en el
modelo de juguete. Resultado con J0*t2=0.02 y eps=0.1: RECHAZADA; la
alternancia falla en el periodo 8. Las afirmaciones fisicas de DTC permanecen
sin verificar.
Teorema T8 (`exact` en el juguete): con eps=0, m(n) = (-1)^n en cada qubit.

El circuito se simula sobre |0000>: RX(pi(1-eps)), acoplos ZZ J0/|i-j|^ALPHA,
desorden RZ(D_i) con D_i uniforme en [0, W*T3] y lectura Z, promediado sobre
N_DISORDER realizaciones.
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
    QGA_PER_TURN,
    SEED,
    SHOTS,
    circular_distance_qga,
    emit,
    falsify_angular,
    noisy_phase_samples,
    signal_phase_qga,
)

N_IONS = 10
T_DRIVE_US = 74.0
EPSILON = 0.1
EPSILON_LIMIT = 0.15
J0_OVER_2PI_KHZ = 0.1
W_T3 = np.pi
J0_T2 = 0.02
N_PERIODS = 100
DETECTION_FIDELITY = 0.98
N_QUBITS = 4
ALPHA_RANGE = 1.5
N_DISORDER = 50
J0_T2_RIGID = 0.5


def dtc_magnetisation(epsilon: float, j0_t2: float, periods: int = N_PERIODS) -> np.ndarray:
    """<Z> medio por periodo del circuito de Floquet, promediado sobre el desorden."""
    z = np.array([[1 - 2 * ((s >> i) & 1) for i in range(N_QUBITS)] for s in range(2**N_QUBITS)])
    theta = np.pi * (1.0 - epsilon)
    rx = np.array(
        [[np.cos(theta / 2), -1j * np.sin(theta / 2)], [-1j * np.sin(theta / 2), np.cos(theta / 2)]]
    )
    drive = rx
    for _ in range(N_QUBITS - 1):
        drive = np.kron(drive, rx)
    total = np.zeros(periods)
    for draw in range(N_DISORDER):
        fields = np.random.default_rng(1000 + draw).uniform(0.0, float(W_T3), N_QUBITS)
        phase = z @ fields / 2.0
        for i in range(N_QUBITS):
            for j in range(i + 1, N_QUBITS):
                phase = phase + j0_t2 / (j - i) ** ALPHA_RANGE * z[:, i] * z[:, j]
        step = np.exp(-1j * phase)
        psi = np.zeros(2**N_QUBITS, dtype=complex)
        psi[0] = 1.0
        for n in range(periods):
            psi = step * (drive @ psi)
            total[n] += float((np.abs(psi) ** 2 @ z).mean())
    return total / N_DISORDER


def first_broken_period(magnetisation: np.ndarray) -> int | None:
    """Primer periodo (desde 1) cuyo signo no es (-1)^n; None si todos alternan."""
    signs = (-1.0) ** np.arange(1, len(magnetisation) + 1)
    broken = np.flatnonzero(magnetisation * signs <= 0.0)
    return int(broken[0]) + 1 if broken.size else None


def main() -> None:
    """Ejecuta la verificacion F8 y emite filas con etiqueta de evidencia."""
    rng = np.random.default_rng(SEED)
    drive_khz = 1000.0 / T_DRIVE_US
    odd_signal = 0.5
    even_signal = 0.0
    odd_prediction = signal_phase_qga(odd_signal)
    even_prediction = signal_phase_qga(even_signal)
    separation = circular_distance_qga(odd_prediction, even_prediction)
    signs = (-1.0) ** np.arange(1, N_PERIODS + 1)
    ideal = dtc_magnetisation(0.0, J0_T2)
    weak = dtc_magnetisation(EPSILON, J0_T2)
    rigid = dtc_magnetisation(EPSILON, J0_T2_RIGID)
    broken_weak = first_broken_period(weak)
    broken_rigid = first_broken_period(rigid)
    control_signal = (odd_signal + 0.05) % 1.0
    control_prediction = signal_phase_qga(control_signal)
    control_separation = circular_distance_qga(odd_prediction, control_prediction)
    samples = noisy_phase_samples(odd_signal, rng)
    verdict, hits, p_value = falsify_angular(odd_prediction, samples)
    control_verdict, control_hits, control_p = falsify_angular(control_prediction, samples)
    even_verdict, even_hits, even_p = falsify_angular(even_prediction, samples)

    probs = np.full(16, 1.0 / 16.0)
    filtered, kept = filter_distribution(probs, 4, 2)
    kept_fraction = 6.0 / 16.0

    emit(
        "verify_exp_f8 — Floquet DTC / period doubling",
        [
            ("shots", SHOTS, "exact"),
            ("5sigma_qga", round(DELTA_5SIGMA_QGA, 6), "exact"),
            ("N_ions", N_IONS, "exact"),
            ("T_drive_us", T_DRIVE_US, "exact"),
            ("drive_kHz", round(drive_khz, 6), "exact"),
            ("epsilon", EPSILON, "exact"),
            ("epsilon_limit", EPSILON_LIMIT, "exact"),
            ("J0_over_2pi_kHz", J0_OVER_2PI_KHZ, "exact"),
            ("W_T3", round(float(W_T3), 6), "exact"),
            ("J0_t2", J0_T2, "exact"),
            ("n_periods", N_PERIODS, "exact"),
            ("detection_fidelity", DETECTION_FIDELITY, "exact"),
            ("odd_pred_qga", round(odd_prediction, 6), "exact"),
            ("even_pred_qga", round(even_prediction, 6), "exact"),
            ("odd_even_separation_qga", round(separation, 6), "exact"),
            ("eps0_max_error", float(np.max(np.abs(ideal - signs))), "exact"),
            ("eps_first_broken_period", broken_weak, "simulado"),
            ("eps_subharmonic", round(float(abs(np.mean(weak * signs))), 3), "simulado"),
            ("rigid_J0_t2", J0_T2_RIGID, "exact"),
            ("rigid_first_broken_period", broken_rigid, "simulado"),
            ("rigid_subharmonic", round(float(abs(np.mean(rigid * signs))), 3), "simulado"),
            ("hypothesis_H8", "rechazada con J0*t2=0.02", "simulado"),
            ("control_pred_qga", round(control_prediction, 6), "exact"),
            ("control_separation_qga", round(control_separation, 6), "exact"),
            ("phase_mean_qga", round(float(np.mean(samples)), 6), "simulado"),
            ("hits", f"{hits}/{N_ESTIMATES}", "simulado"),
            ("p_upper", p_value, "simulado"),
            ("decision", verdict, "simulado"),
            ("control_hits", f"{control_hits}/{N_ESTIMATES}", "simulado"),
            ("control_p_upper", control_p, "simulado"),
            ("control_decision", control_verdict, "simulado"),
            ("even_hits", f"{even_hits}/{N_ESTIMATES}", "simulado"),
            ("even_p_upper", even_p, "simulado"),
            ("even_decision", even_verdict, "simulado"),
            ("sector_weight2_kept_fraction", round(kept_fraction, 6), "exact"),
            ("filter_distribution_kept", round(float(kept), 6), "exact"),
            ("sector_weight2_kept_count", int(np.count_nonzero(filtered > 0)), "exact"),
            ("sector_weight2_sum", round(float(filtered.sum()), 6), "exact"),
            (
                "physical_dtc_claim",
                "no verificada; solo modelo de juguete Floquet",
                "unverified",
            ),
        ],
    )
    assert EPSILON < EPSILON_LIMIT
    assert np.max(np.abs(ideal - signs)) < 1e-9
    assert broken_weak == 8 and broken_rigid is None
    assert abs(odd_prediction - 500.0) < 1e-6
    assert abs(even_prediction - 0.0) < 1e-6
    assert abs(separation - 500.0) < 1e-6
    assert abs(control_separation - 50.0) < 1e-6
    assert abs(float(kept) - kept_fraction) < 1e-12
    assert abs(float(filtered.sum()) - 1.0) < 1e-12
    assert int(np.count_nonzero(filtered > 0)) == 6
    assert verdict == "confirmada"
    assert control_verdict == "refutada" and even_verdict == "refutada"
    print("verify_exp_f8: OK")


if __name__ == "__main__":
    main()
