"""Quantum compression-autoencoder anomaly audit for NPPAD/PCTRAN classical time series.

Eight normalized inputs; four latent + four trash qubits; score D=1-P(0000_trash).
Synthetic smoke only. No NPPAD/PCTRAN, LOCA results, hardware, or quantum-advantage claim.
"""
from __future__ import annotations

import numpy as np
import pennylane as qml

from qang.core import MILLIQANG_PER_QANG


def qg_s_from_p0(p0):
    p0 = np.clip(p0, 0, 1)
    p1 = 1 - p0
    with np.errstate(divide="ignore", invalid="ignore"):
        return -(np.where(p0 > 0, p0 * np.log2(p0), 0) + np.where(p1 > 0, p1 * np.log2(p1), 0))


def qang_discard_diagnostic(discard, n_shots=None):
    """D=1-P(0000_trash); event P0000=1-D; qang readings; no invented results."""
    D = np.asarray(discard, dtype=float)
    if np.any(~np.isfinite(D)) or np.any((D < 0) | (D > 1)):
        raise ValueError("discard must be finite in [0,1]")
    P0000 = 1 - D
    qg_z = P0000 - D
    m_qg = MILLIQANG_PER_QANG * qg_z
    sigma_D = np.sqrt(D * (1 - D) / n_shots) if n_shots else None
    return {
        "D_discard": D,
        "P0000": P0000,
        "qg_Z": qg_z,
        "m_qg": m_qg,
        "qg_S": qg_s_from_p0(P0000),
        "D_mqg_scale": MILLIQANG_PER_QANG * D,  # derived, NOT native m-qg
        "sigma_D": sigma_D,
        "sigma_m_qg": 2 * MILLIQANG_PER_QANG * sigma_D if sigma_D is not None else None,
    }


def persistent_alarm(score, threshold, k=3):
    """k consecutive samples above threshold; non-finite scores reset run, never alarm."""
    score = np.asarray(score, dtype=float)
    flag = np.isfinite(score) & (score > threshold)
    alarm = np.zeros(score.shape, dtype=bool)
    run = 0
    for i, value in enumerate(flag):
        run = run + 1 if value else 0
        alarm[i] = run >= k
    return alarm


def evaluate_detector(score, labels, calibration_mask, test_mask, k=3, percentile=95):
    """Percentile + k + sample evaluation. Calibration normal-only; event/LR/cost separate."""
    score = np.asarray(score, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    calibration_mask = np.asarray(calibration_mask, dtype=bool)
    test_mask = np.asarray(test_mask, dtype=bool)
    if not (score.shape == labels.shape == calibration_mask.shape == test_mask.shape):
        raise ValueError("shape mismatch")
    if np.any(labels[calibration_mask]):
        raise ValueError("calibration data must be normal-only")

    calibration = score[calibration_mask & np.isfinite(score)]
    if calibration.size == 0:
        raise ValueError("empty normal calibration")
    threshold = float(np.percentile(calibration, percentile))
    alarm = persistent_alarm(score, threshold, k=k)

    valid = test_mask & np.isfinite(score)
    y = labels[valid]
    pred = alarm[valid]
    tp = int(np.sum(y & pred))
    fp = int(np.sum(~y & pred))
    fn = int(np.sum(y & ~pred))
    tn = int(np.sum(~y & ~pred))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall and precision + recall else None
    n_invalid = int(np.sum(test_mask & ~np.isfinite(score)))
    return {
        "threshold": threshold,
        "k": k,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_total": int(np.sum(test_mask)),
        "n_invalid": n_invalid,
        "n_kept": int(np.sum(valid)),
        "n": int(np.sum(valid)),
        "n_runs": None,
        "n_control": None,
        "n_shots": None,
        "n_i": None,
        "n_pw0": None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "sample_false_alarm_rate": fp / (fp + tn) if fp + tn else None,
        "event_false_alarm_rate": None,   # normal-event windows + event onset required
        "event_recall": None,             # event-level onset/detection timestamps required
        "detection_latency": None,        # event onset + sampling dt required; NA, not 0
        "backend": "default.qubit",
        "hardware": False,
        "seed": None,
        "NA": None,
    }


class QuantumAutoencoderAudit:
    """n=8 → 4 latent + 4 trash; L=2 RY+IsingXX; D=1-P(0000_trash); explicit pairing."""

    def __init__(self, n_shots=None, seed=175002, n_layers=2, pairs=None):
        self.n = 8
        self.n_latent = 4
        self.n_trash = 4
        self.trash_wires = list(range(self.n_latent, self.n))
        self.n_layers = n_layers
        self.pairs = [(i, i + 1) for i in range(self.n - 1)] if pairs is None else list(pairs)
        self.weights_shape = (n_layers, self.n + len(self.pairs))
        self.n_weights = int(np.prod(self.weights_shape))
        self.n_shots = n_shots
        self.seed = seed
        self.dev = qml.device("default.qubit", wires=self.n, shots=n_shots, seed=seed)

        @qml.qnode(self.dev, interface="numpy", diff_method=None)
        def circuit(angles, weights):
            for i in range(self.n):
                qml.RY(angles[i], wires=i)
            for layer in range(self.n_layers):
                for i in range(self.n):
                    qml.RY(weights[layer, i], wires=i)
                for j, (a, b) in enumerate(self.pairs):
                    qml.IsingXX(weights[layer, self.n + j], wires=[a, b])
            return qml.probs(wires=self.trash_wires)

        self.circuit = circuit

    @staticmethod
    def angles(z):
        z = np.asarray(z, dtype=float)
        if z.shape[-1] != 8 or not np.all(np.isfinite(z)):
            raise ValueError("z must be finite shape (...,8)")
        return np.arctan(z)

    def discard_scores(self, z, weights):
        """z shape (n_samples,8), normalized on normal-train only; returns D per row."""
        z = np.asarray(z, dtype=float)
        one = z.ndim == 1
        if one:
            z = z[None, :]
        if z.shape[1] != self.n or not np.all(np.isfinite(z)):
            raise ValueError("z must be finite shape (n_samples,8)")
        weights = np.asarray(weights, dtype=float)
        if weights.shape != self.weights_shape:
            raise ValueError(f"weights shape must be {self.weights_shape}")

        scores = []
        for row in z:
            angles = self.angles(row)
            probs = np.asarray(self.circuit(angles, weights), dtype=float)
            scores.append(1.0 - float(probs[0]))
        scores = np.asarray(scores)
        return scores[0] if one else scores

    def diagnostic(self, discard):
        return qang_discard_diagnostic(discard, n_shots=self.n_shots)


def run_fair_benchmark(D_quantum, score_classical, labels, calibration_mask, test_mask, k=3):
    """Same percentile95 + k + evaluation; separate equal-FPR, cost, shots, capacity, prereg."""
    quantum = evaluate_detector(D_quantum, labels, calibration_mask, test_mask, k=k)
    classical = evaluate_detector(score_classical, labels, calibration_mask, test_mask, k=k)
    return {
        "classical_dense": classical,
        "quantum_discard": quantum,
        "same_calibration": calibration_mask,
        "same_test": test_mask,
        "same_k": k,
        "match_false_alarm_rate": None,   # scan thresholds on calibration; evaluate test once
        "match_event_false_alarm_rate": None,
        "match_detection_latency": None,
        "equal_capacity": None,           # P_c vs P_q; NA until measured
        "equal_shots_or_time_budget": None,
        "equal_cost": None,
        "ablation_qang_metrics": None,    # D only vs D + qg_Z/m-qg/qg_S vs classical
        "preregistration_sha256": None,
        "metric_direction": "higher recall at matched FPR + latency + cost; no universal advantage",
    }


if __name__ == "__main__":
    rng = np.random.default_rng(175002)
    qae = QuantumAutoencoderAudit(n_shots=None)
    weights = rng.normal(0, 0.01, size=qae.weights_shape)
    x = rng.normal(size=(16, 8))
    D = qae.discard_scores(x, weights)
    print("n_weights", qae.n_weights)
    print("score_range", float(D.min()), float(D.max()))
    print("qang_discard_diagnostic", sorted(qae.diagnostic(D).keys()))
