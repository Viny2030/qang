from __future__ import annotations

import math

import numpy as np

from .fisher import fisher_qg, fisher_theta
from .gradients import inverse_jacobian_clipped
from .kernels import alignment, exact_kernel, kernel_from_counts, kernel_qang_angle, normalize_gram, unary_embedding
from .qaudit import effect_decision
from .qconcentration import moment_ratio, tail_exponent
from .qprereg_v022 import prediction


def _clipped_q(q):
    return float(np.clip(q, -0.999999, 0.999999))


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


def t01_chemistry_fisher_qg_gain():
    payload = prediction("T01")
    rng = np.random.default_rng(payload["seed"])
    n, target, gamma, shots, trials = 4, 3, 0.05, 4096, 200
    q_star = 1.0 - 2.0 * target / n
    theta_star = math.acos(q_star)
    without_qang = fisher_theta(theta_star)

    q_estimates = np.empty(trials)
    raw_bias = np.empty(trials)
    filtered_bias = np.empty(trials)
    for trial in range(trials):
        occupied = target - rng.binomial(target, gamma, size=shots)
        q_hat = 1.0 - 2.0 * occupied / n
        kept = occupied == target
        q_estimates[trial] = float(np.mean(q_hat[kept])) if kept.any() else q_star
        raw_bias[trial] = abs(float(np.mean(q_hat)) - q_star)
        filtered_bias[trial] = abs(q_estimates[trial] - q_star)

    fisher_estimates = np.array([fisher_qg(_clipped_q(q)) for q in q_estimates])
    with_qang = float(np.mean(fisher_estimates))
    slope = 2.0 * q_star / (1.0 - q_star ** 2) ** 2
    standard_error = abs(slope) * math.sqrt((1.0 - q_star ** 2) / shots) / math.sqrt(trials)

    control_estimates = np.empty(trials)
    for trial in range(trials):
        occupied = 2 - rng.binomial(2, gamma, size=shots)
        kept = occupied == 2
        control_estimates[trial] = float(np.mean(1.0 - 2.0 * occupied[kept] / n)) if kept.any() else 0.0
    control_value = float(np.mean([fisher_qg(_clipped_q(q)) for q in control_estimates]))

    ablation = {
        "coordinate_qg": with_qang - without_qang,
        "cost_filter": 1000.0 * float(np.mean(raw_bias) - np.mean(filtered_bias)),
        "model": control_value - 1.0,
    }
    return _result(
        "T01",
        with_qang,
        with_qang,
        without_qang,
        with_qang - payload["null"],
        standard_error,
        control_value,
        ablation,
    )


def t02_chemistry_vqe_t1_bias():
    from .multiqubit import per_qubit_qg_z
    from .qchem import apply_t1_all, filtered_energy, ground_state_sector, hubbard_dimer, sector_projector, witness_mqg

    payload = prediction("T02")
    rng = np.random.default_rng(payload["seed"])
    gamma, shots, trials = 0.05, 8192, 120
    H, _, _, N, _ = hubbard_dimer()
    E0, psi = ground_state_sector(H, N, 2)
    rho0 = np.outer(psi, psi.conj())
    projector = sector_projector(N, [2])
    rho_noisy = apply_t1_all(rho0, gamma, 4)
    e_raw = filtered_energy(rho_noisy, H, None)[0]
    e_filtered = filtered_energy(rho_noisy, H, projector)[0]
    value = abs(e_raw - E0) - abs(e_filtered - E0)

    probabilities = np.real(np.diag(rho_noisy)).clip(0.0, None)
    probabilities = probabilities / probabilities.sum()
    gains = np.empty(trials)
    for trial in range(trials):
        counts = rng.multinomial(shots, probabilities) / shots
        rho_sample = np.diag(counts.astype(complex))
        sample_raw = filtered_energy(rho_sample, H, None)[0]
        sample_filtered = filtered_energy(rho_sample, H, projector)[0]
        gains[trial] = abs(sample_raw - E0) - abs(sample_filtered - E0)
    standard_error = float(np.std(gains, ddof=1) / math.sqrt(trials))

    rho_control = apply_t1_all(rho0, 0.0, 4)
    control_value = abs(filtered_energy(rho_control, H, None)[0] - E0) - abs(
        filtered_energy(rho_control, H, projector)[0] - E0
    )

    projected = projector @ rho_noisy @ projector
    filtered_rho = projected / np.real(np.trace(projected))
    coordinate_gain = abs(witness_mqg(per_qubit_qg_z(rho_noisy, 4), 2)) - abs(
        witness_mqg(per_qubit_qg_z(filtered_rho, 4), 2)
    )
    E3, psi3 = ground_state_sector(H, N, 3)
    rho3 = apply_t1_all(np.outer(psi3, psi3.conj()), gamma, 4)
    model_gain = abs(filtered_energy(rho3, H, None)[0] - E3) - abs(
        filtered_energy(rho3, H, projector)[0] - E3
    )

    ablation = {
        "coordinate_qg": float(coordinate_gain),
        "cost_filter": float(value),
        "model": float(model_gain),
    }
    return _result(
        "T02",
        value,
        e_filtered,
        e_raw,
        value - payload["null"],
        standard_error,
        control_value,
        ablation,
    )


def _kernel_counts(rng, target, gamma, shots):
    target = float(np.clip(target, 0.0, 1.0))
    probabilities = np.array([(1.0 - gamma) * target, (1.0 - gamma) * (1.0 - target), gamma])
    counts = rng.multinomial(shots, probabilities)
    return {"00001": int(counts[0]), "00010": int(counts[1]), "00000": int(counts[2])}


def _kernel_grams(rng, exact, gamma, shots):
    size = exact.shape[0]
    raw = np.zeros((size, size))
    filtered = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            estimate = kernel_from_counts(_kernel_counts(rng, float(exact[i, j]), gamma, shots))
            raw[i, j] = estimate["raw"]
            filtered[i, j] = estimate["filtered"]
    raw_norm = normalize_gram(raw, np.diag(raw), np.diag(raw))
    filtered_norm = normalize_gram(filtered, np.diag(filtered), np.diag(filtered))
    return raw, raw_norm, filtered, filtered_norm


def t03_kernel_gram_repair():
    payload = prediction("T03")
    rng = np.random.default_rng(payload["seed"])
    gamma, shots, trials, samples = 0.20, 2000, 100, 8
    X = rng.uniform(-1.0, 1.0, size=(samples, 4))
    exact = exact_kernel(unary_embedding(X), unary_embedding(X))
    pairs = np.triu_indices(samples, 1)

    gains = np.empty(trials)
    angle_gains = np.empty(trials)
    errors = np.empty((trials, 4))
    for trial in range(trials):
        raw, raw_norm, filtered, filtered_norm = _kernel_grams(rng, exact, gamma, shots)
        errors[trial] = [np.mean(np.abs(raw[pairs] - exact[pairs])), np.mean(np.abs(raw_norm[pairs] - exact[pairs])),
                         np.mean(np.abs(filtered[pairs] - exact[pairs])), np.mean(np.abs(filtered_norm[pairs] - exact[pairs]))]
        gains[trial] = errors[trial, 0] - errors[trial, 3]
        angle_gains[trial] = np.mean(np.abs(kernel_qang_angle(raw)[pairs] - kernel_qang_angle(exact)[pairs])) - np.mean(
            np.abs(kernel_qang_angle(filtered)[pairs] - kernel_qang_angle(exact)[pairs])
        )

    raw_control, _, _, filtered_control = _kernel_grams(rng, exact, 0.0, shots)
    control_value = float(np.mean(np.abs(raw_control[pairs] - exact[pairs])) - np.mean(
        np.abs(filtered_control[pairs] - exact[pairs])
    ))

    labels = np.where(X[:, 0] >= 0.0, 1.0, -1.0)
    alignment_gap = alignment(exact, labels) - alignment(raw, labels)
    standard_error = float(np.std(gains, ddof=1) / math.sqrt(trials))
    value = float(np.mean(errors[:, 0]) - np.mean(errors[:, 3]))
    ablation = {
        "coordinate_qg": float(np.mean(angle_gains)),
        "cost_filter": float(np.mean(errors[:, 1]) - np.mean(errors[:, 2])),
        "model": float(alignment_gap),
    }
    return _result(
        "T03",
        value,
        float(np.mean(errors[:, 3])),
        float(np.mean(errors[:, 0])),
        value - payload["null"],
        standard_error,
        control_value,
        ablation,
    )


def _apply_1q(psi, matrices, qubit, n):
    batch = psi.shape[0]
    view = psi.reshape(batch, 2 ** (n - 1 - qubit), 2, 2 ** qubit)
    if matrices.ndim == 2:
        view = np.einsum("ij,bajc->baic", matrices, view)
    else:
        view = np.einsum("bij,bajc->baic", matrices, view)
    return view.reshape(batch, 2 ** n)


def _ry(angles):
    angles = np.asarray(angles, float)
    cosine, sine = np.cos(angles / 2.0), np.sin(angles / 2.0)
    return np.stack([np.stack([cosine, -sine], -1), np.stack([sine, cosine], -1)], -2).astype(complex)


def _rz(angles):
    angles = np.asarray(angles, float)
    phase = np.exp(-0.5j * angles)
    zero = np.zeros_like(phase)
    return np.stack([np.stack([phase, zero], -1), np.stack([zero, np.conj(phase)], -1)], -2)


def _cz_diagonal(n):
    basis = np.arange(2 ** n)
    signs = np.ones(2 ** n)
    for qubit in range(n - 1):
        mask = ((basis >> qubit) & 1) & ((basis >> (qubit + 1)) & 1) == 1
        signs[mask] *= -1.0
    return signs


def _output_probabilities(params, target, n, layers):
    P = np.asarray(params, float).reshape(-1, layers + 1, n, 2)
    batch = P.shape[0]
    psi = np.zeros((batch, 2 ** n), dtype=complex)
    psi[:, 0] = 1.0
    cz = _cz_diagonal(n)
    for layer in range(layers + 1):
        if layer > 0 and n > 1:
            psi = psi * cz
        for qubit in range(n):
            psi = _apply_1q(psi, _ry(P[:, layer, qubit, 0]), qubit, n)
            psi = _apply_1q(psi, _rz(P[:, layer, qubit, 1]), qubit, n)
    for qubit in range(n):
        psi = _apply_1q(psi, _ry(-target[qubit]), qubit, n)
    return np.abs(psi) ** 2


def _z_signs(n):
    basis = np.arange(2 ** n)
    return np.array([1.0 - 2.0 * ((basis >> qubit) & 1) for qubit in range(n)])


def _cost(probabilities, n, kind):
    if kind == "global":
        return 1.0 - probabilities[:, 0]
    return (1.0 - (probabilities @ _z_signs(n).T).mean(axis=1)) / 2.0


def _gradient_sample(n, layers, kind, samples, seed):
    rng = np.random.default_rng(seed)
    params = rng.uniform(0.0, 2.0 * math.pi, size=(samples, 2 * n * (layers + 1)))
    target = np.random.default_rng(123).uniform(0.0, math.pi, size=n)
    plus, minus = params.copy(), params.copy()
    plus[:, 0] += math.pi / 2.0
    minus[:, 0] -= math.pi / 2.0
    gradients = (_cost(_output_probabilities(plus, target, n, layers), n, kind)
                 - _cost(_output_probabilities(minus, target, n, layers), n, kind)) / 2.0
    return gradients, target


def _variance_ratio(n, layers, seed):
    global_gradients, _ = _gradient_sample(n, layers, "global", 200, seed)
    local_gradients, target = _gradient_sample(n, layers, "qg_local", 200, seed)
    return float(np.var(local_gradients) / np.var(global_gradients)), global_gradients, local_gradients, target


def t04_barren_plateau_variance_ratio():
    payload = prediction("T04")
    seed = payload["seed"]
    ratio, global_gradients, local_gradients, target = _variance_ratio(8, 2, seed)
    control_ratio, _, _, _ = _variance_ratio(4, 2, seed)
    rng = np.random.default_rng(seed + 1)
    bootstrap = np.empty(200)
    for trial in range(200):
        indexes = rng.integers(0, len(local_gradients), size=len(local_gradients))
        bootstrap[trial] = np.var(local_gradients[indexes]) / np.var(global_gradients[indexes])
    standard_error = float(np.std(bootstrap, ddof=1) / math.sqrt(len(bootstrap)))
    theta_probe = float(target[0])
    coordinate_factor = inverse_jacobian_clipped(theta_probe, 0.05) ** 2
    ablation = {
        "coordinate_qg": float(ratio * coordinate_factor),
        "cost_filter": ratio,
        "model": control_ratio - 1.0,
        "moment_ratio": float(moment_ratio(local_gradients, 3.0)),
        "tail_exponent": float(tail_exponent(global_gradients)),
    }
    return _result(
        "T04",
        ratio,
        float(np.var(local_gradients)),
        float(np.var(global_gradients)),
        ratio - payload["null"],
        standard_error,
        control_ratio,
        ablation,
    )


FRONT_FUNCS = {
    "T01": t01_chemistry_fisher_qg_gain,
    "T02": t02_chemistry_vqe_t1_bias,
    "T03": t03_kernel_gram_repair,
    "T04": t04_barren_plateau_variance_ratio,
}
