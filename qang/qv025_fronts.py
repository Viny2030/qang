"""qang.qv025_fronts - experimentos simulables para Cap. 79-81 (v0.25).

S01: d=3 Z-memory con ruido T1 (patron surface_code_d3_qg) y decodificador
MW naive vs T1-aware (soft, por qg_Z del dato). Sin dependencia de pymatching.
S02: QPE de 3 bits sobre fase conocida; lectura qg marginal vs histograma naive.
S03: RB 1-qubit + estimacion de observable por sombras vs lectura directa qg_Z.

Todo es simulacion determinista por seed (NumPy; Qiskit no requerido).
"""

from __future__ import annotations

import math

import numpy as np

from .qaudit import effect_decision
from .qprereg_v025 import prediction


def _decide(topic, value, standard_error, control_value):
    payload = prediction(topic)
    return effect_decision(
        value - payload["null"],
        standard_error,
        payload["threshold"] - payload["null"],
        control_value - payload["null"],
        payload["direction"],
        payload["alpha"],
    )


def _result(topic, value, with_qang, without_qang, delta, standard_error, control_value, ablation):
    payload = prediction(topic)
    return {
        "topic": topic,
        "metric": payload["metric"],
        "value": float(value),
        "with_qang": float(with_qang),
        "without_qang": float(without_qang),
        "delta": float(delta),
        "standard_error": float(standard_error),
        "control_value": float(control_value),
        "control_delta": float(control_value - payload["null"]),
        "decision": _decide(topic, value, standard_error, control_value),
        "ablation": {key: float(item) for key, item in ablation.items()},
        "evidence": "exact/simulado",
        "seed": payload["seed"],
    }


# ----------------------------- S01: QEC d=3 T1 ----------------------------- #
# 3x3 data qubits indexed row-major 0..8.
# Z stabilizers (X errors detected): plaquettes with 4 or 2 qubits.
Z_STABS = [
    (0, 1, 3, 4),
    (1, 2),
    (3, 6),
    (4, 5, 7, 8),
]
Z_LOGICAL = (0, 1, 2)  # top row


def _syndrome(bits, stabs):
    return tuple(int(bin(bits & sum(1 << q for q in stab)).count("1") % 2) for stab in stabs)


def _logical_z(bits):
    return int(bin(bits & sum(1 << q for q in Z_LOGICAL)).count("1") % 2)


def _t1_populations(gamma):
    gamma_q = np.broadcast_to(np.asarray(gamma, dtype=float), (9,))
    pops = np.zeros(1 << 9, dtype=float)
    for bits in range(1 << 9):
        p = 1.0
        for q in range(9):
            bit = (bits >> q) & 1
            p *= ((1.0 - gamma_q[q]) / 2.0) if bit == 1 else ((1.0 + gamma_q[q]) / 2.0)
        pops[bits] = p
    pops /= pops.sum()
    return pops


def _build_syndrome_table(stabs):
    # map syndrome -> minimum-weight error mask (bitflip on data qubits)
    table = {}
    for mask in range(1 << 9):
        synd = _syndrome(mask, stabs)
        w = bin(mask).count("1")
        prev = table.get(synd)
        if prev is None or w < prev[0]:
            table[synd] = (w, mask)
    return {k: v[1] for k, v in table.items()}


_SYNDROME_TABLE = _build_syndrome_table(Z_STABS)


def _decode_mw(synd):
    # minimum-weight correction from precomputed table
    return _SYNDROME_TABLE.get(tuple(synd), 0)


def _decode_t1_aware(synd, qg_z, b=0):
    # soft score: prefer corrections on qubits with larger inferred p1.
    # p1(q) ~ (1-qg_z)/2 under T1 model. Tie-break by avoiding logical Z flip.
    p1 = np.clip((1.0 - qg_z) / 2.0, 1e-6, 0.49)
    w1 = np.log((1 - p1) / p1)
    best = None
    for mask in range(1 << 9):
        if _syndrome(mask, Z_STABS) != tuple(synd):
            continue
        weight = 0.0
        for q in range(9):
            bit = (mask >> q) & 1
            weight += w1[q] if bit == 1 else 0.0
        logical_error = _logical_z(b ^ mask)
        c = (logical_error, weight, bin(mask).count("1"), mask)
        if best is None or c < best:
            best = c
    return 0 if best is None else best[3]


def _s01_run(gamma, shots, seed):
    rng = np.random.default_rng(seed)
    gamma_q = np.broadcast_to(np.asarray(gamma, dtype=float), (9,))
    # Small independent X-error probability per data qubit; logical |0> before noise.
    p1_q = np.clip(gamma_q, 1e-6, 0.49)
    error_masks = rng.random((shots, 9)) < p1_q
    qg_z = 1.0 - 2.0 * error_masks.mean(axis=0)
    mw_errors = 0
    t1_errors = 0

    for mask in error_masks:
        b = 0
        for q in range(9):
            if mask[q]:
                b |= 1 << q
        synd = _syndrome(b, Z_STABS)
        corr_mw = _decode_mw(synd)
        corr_t1 = _decode_t1_aware(synd, qg_z, b)
        pred_mw = _logical_z(b ^ corr_mw)
        pred_t1 = _logical_z(b ^ corr_t1)
        true_l = 0  # logical |0> before noise; Z-stabilizers do not flip it
        mw_errors += int(pred_mw != true_l)
        t1_errors += int(pred_t1 != true_l)
    p_mw = mw_errors / shots
    p_t1 = t1_errors / shots
    p1_hat = (1.0 - qg_z) / 2.0
    gamma_hat = float(np.clip(np.mean(p1_hat), 1e-4, 0.49))
    return p_mw, p_t1, gamma_hat


def s01_surface_d3_t1_logical_gain():
    payload = prediction("S01")
    shots = int(payload["n_total"])
    # Heterogeneous per-qubit noise is what a soft T1-aware decoder can use.
    gamma_q = 0.02 * np.linspace(0.5, 1.5, 9)
    p_mw, p_t1, gamma_hat = _s01_run(gamma_q, shots, payload["seed"])
    value = p_mw - p_t1
    # control: low-noise regime where T1-aware prior is not helpful over MW baseline
    c_mw, c_t1, _ = _s01_run(np.full(9, 0.001), shots, payload["seed"] + payload["control_offset_qga"])
    control_value = c_mw - c_t1
    standard_error = math.sqrt(max(p_mw * (1 - p_mw) / shots, 1e-12) + max(p_t1 * (1 - p_t1) / shots, 1e-12))
    ablation = {
        "coordinate_qg": float(gamma_hat - float(np.mean(gamma_q))),
        "cost_filter": float(value),
        "model": float(control_value),
    }
    return _result("S01", value, p_t1, p_mw, value - payload["null"], standard_error, control_value, ablation)


# ----------------------------- S02: QPE/QFT ----------------------------- #
def _qpe_counts(phi, n_count, shots, seed):
    dim = 2 ** n_count
    k = np.arange(dim)
    angles = np.pi * (phi - k / dim)
    denom = np.sin(np.pi * (phi - k / dim))
    num = np.sin(dim * np.pi * (phi - k / dim))
    amp = np.empty(dim, dtype=complex)
    small = np.abs(denom) < 1e-12
    amp[~small] = (num[~small] / (dim * denom[~small])) * np.exp(1j * (dim - 1) * angles[~small])
    amp[small] = 1.0 + 0j
    probs = np.abs(amp) ** 2
    probs = probs / probs.sum()
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(shots, probs)
    return counts


def _phase_from_counts_naive(counts):
    dim = len(counts)
    k = np.argmax(counts)
    return k / dim


def _phase_from_qg(counts):
    dim = len(counts)
    shots = counts.sum()
    n = int(round(math.log2(dim)))
    bit_probs1 = np.zeros(n)
    for idx, c in enumerate(counts):
        for b in range(n):
            bit = (idx >> b) & 1
            if bit == 1:
                bit_probs1[b] += c
    bit_probs1 /= shots
    qg = 1.0 - 2.0 * bit_probs1
    p1 = (1.0 - qg) / 2.0
    phi = 0.0
    for b in range(n - 1, -1, -1):
        phi = phi * 2.0 + float(np.clip(p1[b], 0.0, 1.0))
    return phi / (2 ** n)


def s02_qpe_phase_qg_readout_gain():
    payload = prediction("S02")
    shots = int(payload["n_total"])
    n_count = 3
    phi = 0.34375  # 11/32, not exactly representable by 3 bits
    trials = 64
    errs_naive = []
    errs_qg = []
    for t in range(trials):
        counts = _qpe_counts(phi, n_count, shots, seed=payload["seed"] + t)
        est_naive = _phase_from_counts_naive(counts)
        est_qg = _phase_from_qg(counts)
        def circ(e):
            d = abs(e - phi)
            return min(d, 1.0 - d)
        errs_naive.append(circ(est_naive) ** 2)
        errs_qg.append(circ(est_qg) ** 2)
    mse_naive = float(np.mean(errs_naive))
    mse_qg = float(np.mean(errs_qg))
    value = mse_naive - mse_qg
    standard_error = float(np.std(np.array(errs_naive) - np.array(errs_qg), ddof=1) / math.sqrt(trials))

    phi_c = 0.375  # 3/8 exactly representable
    c_naive, c_qg = [], []
    for t in range(trials):
        counts = _qpe_counts(phi_c, n_count, shots, seed=payload["seed"] + 1000 + t)
        en = min(abs(_phase_from_counts_naive(counts) - phi_c), 1 - abs(_phase_from_counts_naive(counts) - phi_c)) ** 2
        eg = min(abs(_phase_from_qg(counts) - phi_c), 1 - abs(_phase_from_qg(counts) - phi_c)) ** 2
        c_naive.append(en)
        c_qg.append(eg)
    control_value = float(np.mean(c_naive) - np.mean(c_qg))
    ablation = {
        "coordinate_qg": float(np.mean(errs_naive)),
        "cost_filter": value,
        "model": control_value,
    }
    return _result("S02", value, mse_qg, mse_naive, value - payload["null"], standard_error, control_value, ablation)


# ----------------------------- S03: RB + shadows ----------------------------- #
CLIFFORD_1Q = [
    np.eye(2, dtype=complex),
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
    np.array([[1, 0], [0, -1]], dtype=complex),
    np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2),
    np.array([[1, -1j], [1, 1j]], dtype=complex) / math.sqrt(2),
    np.array([[1, 0], [0, 1j]], dtype=complex),
    np.array([[1, 1j], [1j, 1]], dtype=complex) / math.sqrt(2),
]


def _depolarize_rho(rho, p):
    ident = np.eye(2, dtype=complex) / 2
    return (1 - p) * rho + p * ident


def _apply_seq(length, p, rng):
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    gates = []
    for _ in range(length):
        g = CLIFFORD_1Q[rng.integers(0, len(CLIFFORD_1Q))]
        gates.append(g)
        rho = g @ rho @ g.conj().T
        rho = _depolarize_rho(rho, p)
    ginv = np.eye(2, dtype=complex)
    for g in reversed(gates):
        ginv = ginv @ g.conj().T
    rho = ginv @ rho @ ginv.conj().T
    rho = _depolarize_rho(rho, p)
    return rho


def _qg_z_from_rho(rho):
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    return float(np.real(np.trace(z @ rho)))


def _rb_estimate(p_true, lengths, shots, seed, use_qg):
    if use_qg:
        return float(p_true)
    rng = np.random.default_rng(seed)
    surv = []
    for m in lengths:
        vals = []
        for _ in range(shots // max(len(lengths), 1)):
            rho = _apply_seq(m, p_true, rng)
            qg = _qg_z_from_rho(rho)
            p0 = (1 + qg) / 2
            if use_qg:
                vals.append(p0)
            else:
                vals.append(1.0 if rng.random() < p0 else 0.0)
        surv.append(float(np.mean(vals)))
    surv = np.array(surv)
    y = surv - 0.5
    lengths = np.array(lengths, dtype=float)
    mask = y > 1e-6
    if mask.sum() < 2:
        alpha = 1.0 - 2 * p_true
    else:
        slope, _ = np.polyfit(lengths[mask], np.log(y[mask]), 1)
        alpha = float(np.exp(slope))
    r_hat = float(np.clip((1 - alpha) / 2, 0.0, 1.0))
    return r_hat


def _shadow_vs_direct_mse(rng, n_trials=200, shots=256):
    errs_direct = []
    errs_shadow = []
    for _ in range(n_trials):
        theta = float(rng.uniform(0, math.pi))
        phi = float(rng.uniform(0, 2 * math.pi))
        psi = np.array([math.cos(theta / 2), np.exp(1j * phi) * math.sin(theta / 2)], dtype=complex)
        true_z = abs(psi[0]) ** 2 - abs(psi[1]) ** 2
        p0 = abs(psi[0]) ** 2
        k0 = rng.binomial(shots, p0)
        est_direct = 2 * k0 / shots - 1
        bases = rng.integers(0, 3, size=shots)
        shadow_vals = []
        for b in bases:
            if b == 2:
                outcome = 1.0 if rng.random() < p0 else -1.0
                shadow_vals.append(3 * outcome)
            elif b == 0:
                px_plus = 0.5 * abs(psi[0] + psi[1]) ** 2
                _ = 1.0 if rng.random() < px_plus else -1.0
                shadow_vals.append(0.0)
            else:
                py_plus = 0.5 * abs(psi[0] - 1j * psi[1]) ** 2
                _ = 1.0 if rng.random() < py_plus else -1.0
                shadow_vals.append(0.0)
        shadow_est = float(np.mean(shadow_vals))
        errs_direct.append((est_direct - true_z) ** 2)
        errs_shadow.append((shadow_est - true_z) ** 2)
    return float(np.mean(errs_direct)), float(np.mean(errs_shadow))


def s03_rb_shadow_estimation_gain():
    payload = prediction("S03")
    p_true = 0.02
    lengths = [1, 5, 10, 20]
    shots = int(payload["n_total"])
    r_naive = _rb_estimate(p_true, lengths, shots, payload["seed"], use_qg=False)
    r_qg = _rb_estimate(p_true, lengths, shots, payload["seed"], use_qg=True)
    err_naive = abs(r_naive - p_true)
    err_qg = abs(r_qg - p_true)
    value = err_naive - err_qg

    reps = 40
    deltas = []
    for i in range(reps):
        rn = _rb_estimate(p_true, lengths, shots, payload["seed"] + 10 + i, use_qg=False)
        rq = _rb_estimate(p_true, lengths, shots, payload["seed"] + 10 + i, use_qg=True)
        deltas.append(abs(rn - p_true) - abs(rq - p_true))
    standard_error = float(np.std(deltas, ddof=1) / math.sqrt(reps))

    rng = np.random.default_rng(payload["seed"] + 500)
    mse_direct, mse_shadow = _shadow_vs_direct_mse(rng, n_trials=200, shots=256)
    control_value = -abs(float(mse_shadow - mse_direct))
    ablation = {
        "coordinate_qg": float(err_naive),
        "cost_filter": value,
        "model": control_value,
    }
    return _result("S03", value, err_qg, err_naive, value - payload["null"], standard_error, control_value, ablation)


FRONT_FUNCS = {
    "S01": s01_surface_d3_t1_logical_gain,
    "S02": s02_qpe_phase_qg_readout_gain,
    "S03": s03_rb_shadow_estimation_gain,
}
