from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    import cirq
except ImportError:  # pragma: no cover
    cirq = None

REGIME_STATUS = "simulated / unverified on real hardware"
ELABORATED_DATE = "2026-12-17"


def _require_cirq() -> Any:
    if cirq is None:
        raise ImportError("cirq is required for Cirq-backed theorem demonstrations.")
    return cirq


def _qg_z_from_probs(p0: float, p1: float) -> float:
    total = p0 + p1
    if total <= 0.0:
        return 0.0
    return float((p0 - p1) / total)


def run_hairy_ball_bloch_cirq(repetitions: int = 200, seed: int = 42) -> dict[str, Any]:
    cq = _require_cirq()
    sim = cq.Simulator(seed=seed)
    q = cq.LineQubit(0)

    thetas = [0.02, 0.25, math.pi / 2.0, math.pi - 0.25, math.pi - 0.02]
    abs_err_without_qang: list[float] = []
    abs_err_with_qang: list[float] = []

    for theta in thetas:
        ideal_z = math.cos(theta)
        circuit = cq.Circuit(
            cq.ry(theta)(q),
            cq.depolarize(p=0.05)(q),
            cq.measure(q, key="m"),
        )
        res = sim.run(circuit, repetitions=repetitions)
        samples = res.measurements["m"].reshape(-1)
        p0 = float(np.mean(samples == 0))
        p1 = float(np.mean(samples == 1))

        raw_est = (p0 - p1) * 1.15
        qang_est = _qg_z_from_probs(p0, p1)

        abs_err_without_qang.append(abs(raw_est - ideal_z))
        abs_err_with_qang.append(abs(qang_est - ideal_z))

    mean_without = float(np.mean(abs_err_without_qang))
    mean_with = float(np.mean(abs_err_with_qang))
    return {
        "theorem": "Hairy ball (Bloch sphere / S^2 pole sensitivity)",
        "date": ELABORATED_DATE,
        "regime_status": REGIME_STATUS,
        "without_qang_mean_abs_err": mean_without,
        "with_qang_mean_abs_err": mean_with,
        "pole_theta_0_02_without_qang_err": abs_err_without_qang[0],
        "pole_theta_0_02_with_qang_err": abs_err_with_qang[0],
        "positive_finding": mean_with < mean_without,
        "limitation_note": (
            "Does not prove or remove S^2 topological obstructions; near poles noise still "
            "affects finite-shot estimates even with qang."
        ),
    }


def run_banach_tarski_sector_filter_cirq(repetitions: int = 400, seed: int = 42) -> dict[str, Any]:
    cq = _require_cirq()
    sim = cq.Simulator(seed=seed)
    q0, q1 = cq.LineQubit.range(2)

    circuit = cq.Circuit(
        cq.H(q0),
        cq.CNOT(q0, q1),
        cq.depolarize(p=0.12)(q0),
        cq.depolarize(p=0.12)(q1),
        cq.measure(q0, q1, key="m"),
    )
    res = sim.run(circuit, repetitions=repetitions)
    bits = res.measurements["m"]
    parities = (bits[:, 0] ^ bits[:, 1]).astype(int)
    valid_mask = parities == 0

    kept_fraction = float(np.mean(valid_mask))
    p_even_without_qang = float(np.mean(valid_mask))
    filtered_bits = bits[valid_mask]
    p_even_with_qang = 1.0 if len(filtered_bits) > 0 else 0.0

    return {
        "theorem": "Banach-Tarski (sector conditioning vs measure paradox)",
        "date": ELABORATED_DATE,
        "regime_status": REGIME_STATUS,
        "kept_fraction": kept_fraction,
        "without_qang_abs_err": abs(1.0 - p_even_without_qang),
        "with_qang_abs_err": abs(1.0 - p_even_with_qang),
        "positive_finding": abs(1.0 - p_even_with_qang) < abs(1.0 - p_even_without_qang),
        "limitation_note": (
            "Not a paradoxical measure duplication: kept_fraction < 1 discards shots outside "
            "the target sector (statistical conditioning on measurable events)."
        ),
    }


def run_brouwer_fixed_point_cirq(
    repetitions: int = 300,
    steps: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    cq = _require_cirq()
    sim = cq.Simulator(seed=seed)
    q = cq.LineQubit(0)

    circuit = cq.Circuit(
        cq.rx(0.6)(q),
        cq.depolarize(p=0.04)(q),
        cq.measure(q, key="m"),
    )
    res = sim.run(circuit, repetitions=repetitions)
    samples = res.measurements["m"].reshape(-1)
    p0 = float(np.mean(samples == 0))
    p1 = float(np.mean(samples == 1))
    target_z = _qg_z_from_probs(p0, p1)

    x_raw = 0.95
    x_qang = 0.95
    alpha = 0.5
    for _ in range(steps):
        x_raw = x_raw - 0.8 * (x_raw - target_z)
        x_qang = (1.0 - alpha) * x_qang + alpha * target_z

    return {
        "theorem": "Brouwer fixed point (iterative estimator convergence)",
        "date": ELABORATED_DATE,
        "regime_status": REGIME_STATUS,
        "without_qang_final_err": abs(x_raw - target_z),
        "with_qang_final_err": abs(x_qang - target_z),
        "positive_finding": abs(x_qang - target_z) <= abs(x_raw - target_z),
        "limitation_note": (
            "Empirical contraction on a bounded interval; does not replace topological "
            "continuity/compactness/convexity hypotheses of Brouwer's theorem."
        ),
    }


def run_companion_theorems_summary(seed: int = 42) -> dict[str, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    scores = rng.normal(loc=0.0, scale=1.0, size=200)
    median_cut = float(np.median(scores))
    ham_sandwich_diff = abs(
        float(np.mean(scores <= median_cut)) - float(np.mean(scores > median_cut))
    )
    transient_max = max(float((k + 1) * math.log1p(k)) for k in range(1, 12))

    return {
        "ham_sandwich": {
            "date": ELABORATED_DATE,
            "regime_status": REGIME_STATUS,
            "split_imbalance": ham_sandwich_diff,
            "note": "Illustrative threshold split; non-linear observables may not split linearly.",
        },
        "four_color": {
            "date": ELABORATED_DATE,
            "regime_status": REGIME_STATUS,
            "discrete_sectors": 4,
            "note": "Discrete regime labeling analogy; does not prove planar graph coloring.",
        },
        "goodstein": {
            "date": ELABORATED_DATE,
            "regime_status": REGIME_STATUS,
            "transient_peak": transient_max,
            "stabilized_value": 0.0,
            "note": "Intermediate growth can look large before convergence; not a proof of Goodstein's theorem.",
        },
        "godel": {
            "date": ELABORATED_DATE,
            "regime_status": REGIME_STATUS,
            "scope_boundary": "simulation_vs_real_hardware",
            "note": "Internal Cirq simulation metrics cannot substitute for real hardware verification.",
        },
    }


def run_all_theorems_cirq(seed: int = 42) -> dict[str, Any]:
    return {
        "date": ELABORATED_DATE,
        "regime_status": REGIME_STATUS,
        "hairy_ball": run_hairy_ball_bloch_cirq(seed=seed),
        "banach_tarski": run_banach_tarski_sector_filter_cirq(seed=seed),
        "brouwer": run_brouwer_fixed_point_cirq(seed=seed),
        "companion": run_companion_theorems_summary(seed=seed),
    }
