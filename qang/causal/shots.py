from __future__ import annotations

from typing import Dict, Tuple
import numpy as np

from .types import BlochCounts
from .metrics import PAULIS


def bloch_from_density(rho: np.ndarray) -> Tuple[float, float, float]:
    """Extrae (ex, ey, ez) de una matriz densidad de 1 qubit."""
    return tuple(float(np.real(np.trace(rho @ PAULIS[a]))) for a in ("X", "Y", "Z"))


def simulate_bloch_shots(
    ex: float,
    ey: float,
    ez: float,
    shots: int = 4096,
    seed: int = 42,
    readout_flip: float = 0.0,
) -> BlochCounts:
    """Genera disparos (shots) en {X, Y, Z} con ruido opcional de lectura (SPAM)."""
    rng = np.random.default_rng(seed)
    out: Dict[str, Tuple[int, int]] = {}
    for axis, exp_val in (("X", ex), ("Y", ey), ("Z", ez)):
        p_pos = float(np.clip(0.5 * (1.0 + exp_val), 0.0, 1.0))
        if readout_flip > 0.0:
            p_pos = (1.0 - readout_flip) * p_pos + readout_flip * (1.0 - p_pos)
        n_pos = int(rng.binomial(n=shots, p=p_pos))
        out[axis] = (n_pos, shots - n_pos)
    return BlochCounts(X=out["X"], Y=out["Y"], Z=out["Z"])


def qiskit_circuit_shots(
    prep_fn,
    shots: int = 4096,
    backend=None,
    seed: int = 42,
) -> BlochCounts:
    """Ejecuta disparos en Qiskit/Aer midiendo en {X, Y, Z}."""
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    sim = backend if backend is not None else AerSimulator(seed_simulator=seed)
    out: Dict[str, Tuple[int, int]] = {}
    for axis in ("X", "Y", "Z"):
        qc = QuantumCircuit(1, 1)
        prep_fn(qc)
        if axis == "X":
            qc.h(0)
        elif axis == "Y":
            qc.sdg(0)
            qc.h(0)
        qc.measure(0, 0)
        counts = sim.run(qc, shots=shots, seed_simulator=seed).result().get_counts()
        out[axis] = (int(counts.get("0", 0)), int(counts.get("1", 0)))
    return BlochCounts(X=out["X"], Y=out["Y"], Z=out["Z"])
