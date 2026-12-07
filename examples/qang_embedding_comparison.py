"""Minimal reproducible comparison for scalar real embeddings.

Assumes standardized scalar real inputs, one qubit per sample, no entanglement,
PennyLane ``default.qubit``. No result is asserted.

Baseline angle:  theta = pi * sigmoid(x), in (0, pi).
qg scaling:      qg_Z = tanh(x); theta = arccos(qg_Z) = Qang(qg_Z).to_theta().
Hybrid:          original x + measured qg_Z + qg_S; extra capacity must be ablated.

Hypotheses, to register before results:
1. qg scaling improves downstream score vs baseline at equal shots/seed/model.
2. lowering saturation improves score only when saturation causes degradation.
3. hybrid qg features add value only if ablated against equal-capacity baseline.

Metrics: downstream accuracy/MSE, mean(qg_S), Var(qg_Z), m-qg, saturation,
sigma_m, gradient variance, shots, seed. Apply Holm across registered tests.
Reject if there is no downstream gain, or diagnostics do not predict harm.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import pennylane as qml
from qang import Qang

KINDS = ("classical_euclid", "baseline_angle", "qg_tanh", "hybrid_qg_tanh")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def baseline_angle(x):
    """Traditional angle in [0, pi]."""
    return np.pi * sigmoid(x)


def qg_angle(x):
    """qg_Z=tanh(x); theta=arccos(qg_Z), elementwise."""
    qg_z = np.tanh(np.asarray(x, dtype=float))
    return np.array([Qang(float(value)).to_theta() for value in qg_z.ravel()]).reshape(qg_z.shape)


def h2(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def one_qubit_embedding(theta: float, shots=None, seed: int = 176001) -> float:
    """RY(theta); measure Z. Returns qg_Z in [-1,1]."""
    dev = qml.device("default.qubit", wires=1, shots=None, seed=seed)

    @qml.qnode(dev)
    def circuit(angle):
        qml.RY(angle, wires=0)
        return qml.expval(qml.PauliZ(0))

    if shots is None:
        value = circuit(float(theta))
    else:
        value = qml.set_shots(circuit, shots=shots)(float(theta))
    return float(np.clip(value, -1.0, 1.0))


def quantum_features_1d(X, kind="qg_tanh", shots=None, seed=176001):
    """Features for scalar X. `kind`: baseline_angle, qg_tanh, hybrid_qg_tanh."""
    X = np.asarray(X, dtype=float).ravel()
    if kind not in {"baseline_angle", "qg_tanh", "hybrid_qg_tanh"}:
        raise ValueError(f"unknown kind: {kind!r}")

    theta = baseline_angle(X) if kind == "baseline_angle" else qg_angle(X)
    z = np.array([one_qubit_embedding(t, shots=shots, seed=seed + i) for i, t in enumerate(theta)])

    if kind != "hybrid_qg_tanh":
        return z.reshape(-1, 1)

    p0 = (1.0 + z) / 2.0
    qg_s = np.array([h2(float(value)) for value in p0])
    return np.column_stack([X, z, qg_s])


def diagnostics_1d(X, kind="qg_tanh", shots=None, seed=176001) -> Dict[str, float]:
    X = np.asarray(X, dtype=float).ravel()
    theta = baseline_angle(X) if kind == "baseline_angle" else qg_angle(X)
    z = quantum_features_1d(X, kind=kind, shots=shots, seed=seed)
    measured_z = z[:, 1] if kind == "hybrid_qg_tanh" else z[:, 0]
    p0 = (1.0 + measured_z) / 2.0
    qg_s = np.array([h2(float(value)) for value in p0])
    sigma_m = np.zeros_like(measured_z) if shots is None else 1000.0 * np.abs(np.sin(theta)) / math.sqrt(shots)
    return {
        "mean_qg_s": float(np.mean(qg_s)),
        "var_qg_z": float(np.var(measured_z)),
        "m_qg_mean": float(np.mean(1000.0 * measured_z)),
        "saturation": float(np.mean(np.abs(measured_z) > 0.99)),
        "mean_sigma_m": float(np.mean(sigma_m)),
    }


def compare_embeddings_1d(X, y, test_size=0.3, shots=None, seed=176001, equal_capacity_hybrid=False):
    """Same scalar data, split, seed and classifier; accuracy + diagnostics."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(X, dtype=float).ravel()
    y = np.asarray(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    def model():
        return make_pipeline(StandardScaler(), LogisticRegression(random_state=seed))

    def score(Xtr, Xte, kind):
        m = model()
        m.fit(Xtr, y_train)
        accuracy = float(accuracy_score(y_test, m.predict(Xte)))
        diag = diagnostics_1d(X_test, kind=kind, shots=shots, seed=seed + 20_000)
        return {"accuracy": accuracy, **diag}

    results = {
        "classical_euclid": score(X_train.reshape(-1, 1), X_test.reshape(-1, 1), "baseline_angle"),
        "baseline_angle": score(
            quantum_features_1d(X_train, kind="baseline_angle", shots=shots, seed=seed),
            quantum_features_1d(X_test, kind="baseline_angle", shots=shots, seed=seed + 10_000),
            "baseline_angle",
        ),
        "qg_tanh": score(
            quantum_features_1d(X_train, kind="qg_tanh", shots=shots, seed=seed),
            quantum_features_1d(X_test, kind="qg_tanh", shots=shots, seed=seed + 10_000),
            "qg_tanh",
        ),
        "hybrid_qg_tanh": score(
            quantum_features_1d(X_train, kind="hybrid_qg_tanh", shots=shots, seed=seed),
            quantum_features_1d(X_test, kind="hybrid_qg_tanh", shots=shots, seed=seed + 10_000),
            "hybrid_qg_tanh",
        ),
    }

    # Classical diagnostics must not borrow a quantum reading. Remove quantum-only
    # diagnostics for classical_euclid; accuracy remains comparable only after
    # checking equal capacity, especially for hybrid.
    results["classical_euclid"] = {
        key: value for key, value in results["classical_euclid"].items() if key == "accuracy"
    }
    if not equal_capacity_hybrid:
        results["hybrid_qg_tanh"]["note"] = "extra features; require equal-capacity ablation"  # type: ignore[assignment]
    return results


if __name__ == "__main__":
    x = np.linspace(-3.0, 3.0, 32)
    print("baseline diagnostics", diagnostics_1d(x, kind="baseline_angle"))
    print("qg diagnostics", diagnostics_1d(x, kind="qg_tanh"))
    print("qang theta sample", qg_angle(x[:4]))
