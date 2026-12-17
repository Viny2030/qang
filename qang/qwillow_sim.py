from __future__ import annotations

import math
from typing import Iterable


def p0_to_qg_z(p0: float) -> float:
    return 2.0 * p0 - 1.0


def qg_z_to_milliqang(qg_z: float) -> float:
    return 1000.0 * qg_z


def shot_sigma_milliqang(p0: float, n_shots: int) -> float:
    if n_shots <= 0:
        raise ValueError('n_shots must be positive')
    return 2000.0 * math.sqrt(max(0.0, p0 * (1.0 - p0) / n_shots))


def t1_damping_milliqang_shift(initial_qg_z: float, t_gate_us: float, t1_us: float) -> float:
    if t1_us <= 0:
        raise ValueError('t1_us must be positive')
    decay = math.exp(-t_gate_us / t1_us)
    after_qg_z = decay * initial_qg_z - (1.0 - decay)
    return qg_z_to_milliqang(after_qg_z - initial_qg_z)


def simulate_t1_and_sector_filter(
    bitstrings: Iterable[str],
    valid_states: set[str],
    target_qg_z: float | None = None,
) -> dict[str, float | None]:
    shots = list(bitstrings)
    total = len(shots)
    if total == 0:
        raise ValueError('bitstrings cannot be empty')
    p0_raw = sum(1 for b in shots if b[0] == '0') / total
    qg_z_raw = p0_to_qg_z(p0_raw)
    m_qg_raw = qg_z_to_milliqang(qg_z_raw)
    filtered = [b for b in shots if b in valid_states]
    kept_fraction = len(filtered) / total
    if filtered:
        p0_filt = sum(1 for b in filtered if b[0] == '0') / len(filtered)
        qg_z_filt: float | None = p0_to_qg_z(p0_filt)
        m_qg_filt: float | None = qg_z_to_milliqang(qg_z_filt)
    else:
        qg_z_filt = None
        m_qg_filt = None
    return {
        'n_shots_total': float(total),
        'kept_fraction': kept_fraction,
        'p0_raw': p0_raw,
        'qg_z_raw': qg_z_raw,
        'm_qg_raw': m_qg_raw,
        'qg_z_filtered': qg_z_filt,
        'm_qg_filtered': m_qg_filt,
        'abs_err_without_qang': abs(qg_z_raw - target_qg_z) if target_qg_z is not None else None,
        'abs_err_with_qang': (
            abs(qg_z_filt - target_qg_z)
            if (target_qg_z is not None and qg_z_filt is not None)
            else None
        ),
        'sigma_m_qg_raw': shot_sigma_milliqang(p0_raw, total),
    }


def simulate_cirq_circuit_sector_filter(
    circuit: object,
    valid_states: set[str],
    *,
    repetitions: int = 1024,
    target_qg_z: float | None = None,
    seed: int | None = None,
) -> dict[str, float | None]:
    try:
        import cirq
    except ImportError as exc:
        raise ImportError('cirq is required for simulate_cirq_circuit_sector_filter; install qang[cirq].') from exc
    sim = cirq.Simulator(seed=seed)
    result = sim.run(circuit, repetitions=repetitions)
    if not result.measurements:
        raise ValueError('Cirq circuit must include measurement gates.')
    key = next(iter(result.measurements.keys()))
    arr = result.measurements[key]
    bitstrings = [''.join(str(int(bit)) for bit in row) for row in arr]
    return simulate_t1_and_sector_filter(
        bitstrings=bitstrings,
        valid_states=valid_states,
        target_qg_z=target_qg_z,
    )
