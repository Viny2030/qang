"""qang.qshots - finite-shot audits from Qiskit Aer memory.

The functions in this module turn a single-qubit polar angle into an actual
Z-basis measurement record, optionally apply an asymmetric readout confusion,
and report the qang readings in qg_Z, m-qg and qga. They are intentionally
lazy: importing qang does not require Qiskit, and the core package still runs
with NumPy only.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from .qecho import invert_readout, readout_affine
from .qga import qga_from_radians, radians_from_qga
from .qmitigation_alloc import zne_weights
from .statistics import wilson_qg_estimate

DEFAULT_SHOTS = 4096
DEFAULT_BOOTSTRAP = 400


def _check_readout(e01: float, e10: float) -> None:
    if not 0.0 <= e01 < 1.0 or not 0.0 <= e10 < 1.0:
        raise ValueError(f"e01 and e10 must lie in [0, 1), got {e01} and {e10}.")
    if e01 + e10 >= 1.0:
        raise ValueError(f"e01 + e10 must be < 1, got {e01 + e10}.")


def aer_z_memory(
    theta_qga: float,
    shots: int = DEFAULT_SHOTS,
    seed: Optional[int] = None,
    noise_p: float = 0.0,
) -> np.ndarray:
    """Return the 0/1 memory of one RY(theta) + measure circuit on Aer.

    ``noise_p`` adds a one-qubit depolarizing channel after the RY gate.
    """
    if shots < 1:
        raise ValueError(f"shots must be positive, got {shots}.")
    if not 0.0 <= noise_p <= 0.75:
        raise ValueError(f"noise_p must lie in [0, 0.75], got {noise_p}.")
    try:
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator
    except ImportError as exc:
        raise ImportError(
            "qang.qshots.aer_z_memory requires Qiskit + qiskit-aer. "
            "Install with `pip install qiskit qiskit-aer`."
        ) from exc

    circuit = QuantumCircuit(1, 1)
    circuit.ry(radians_from_qga(theta_qga), 0)
    circuit.measure(0, 0)
    if noise_p > 0.0:
        from qiskit_aer.noise import NoiseModel, depolarizing_error

        noise_model = NoiseModel()
        noise_model.add_all_qubit_quantum_error(depolarizing_error(noise_p, 1), ["ry"])
        simulator = AerSimulator(noise_model=noise_model, seed_simulator=seed)
    else:
        simulator = AerSimulator(seed_simulator=seed)
    result = simulator.run(circuit, shots=shots, memory=True).result()
    memory = result.get_memory()
    return np.asarray([1 if str(bit).strip() == "1" else 0 for bit in memory], dtype=np.int8)


def aer_z_memory_thermal(
    theta_qga: float,
    shots: int = DEFAULT_SHOTS,
    seed: Optional[int] = None,
    t1_s: float = 1.0,
    t2_s: Optional[float] = None,
    duration_s: float = 0.0,
) -> np.ndarray:
    """Return the 0/1 memory of one RY(theta) plus thermal relaxation on Aer.

    The relaxation channel is applied after the RY gate for ``duration_s``.
    When ``t2_s`` is omitted, the pure-T1 limit ``t2_s = 2 t1_s`` is used.
    """
    if shots < 1:
        raise ValueError(f"shots must be positive, got {shots}.")
    if t1_s <= 0.0:
        raise ValueError(f"t1_s must be positive, got {t1_s}.")
    if t2_s is None:
        t2_s = 2.0 * t1_s
    if t2_s <= 0.0 or t2_s > 2.0 * t1_s:
        raise ValueError(f"t2_s must lie in (0, 2 t1_s], got {t2_s}.")
    if duration_s < 0.0:
        raise ValueError(f"duration_s must be >= 0, got {duration_s}.")
    try:
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import NoiseModel, thermal_relaxation_error
    except ImportError as exc:
        raise ImportError(
            "qang.qshots.aer_z_memory_thermal requires Qiskit + qiskit-aer. "
            "Install with `pip install qiskit qiskit-aer`."
        ) from exc

    circuit = QuantumCircuit(1, 1)
    circuit.ry(radians_from_qga(theta_qga), 0)
    circuit.measure(0, 0)
    noise_model = NoiseModel()
    if duration_s > 0.0:
        error = thermal_relaxation_error(float(t1_s), float(t2_s), float(duration_s))
        noise_model.add_all_qubit_quantum_error(error, ["ry"])
    simulator = AerSimulator(noise_model=noise_model, seed_simulator=seed)
    result = simulator.run(circuit, shots=shots, memory=True).result()
    memory = result.get_memory()
    return np.asarray([1 if str(bit).strip() == "1" else 0 for bit in memory], dtype=np.int8)


def apply_readout_confusion(
    bits: np.ndarray,
    e01: float = 0.0,
    e10: float = 0.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Apply P(1|0)=e01 and P(0|1)=e10 to a shot record."""
    _check_readout(e01, e10)
    bits = np.asarray(bits, dtype=np.int8)
    if e01 == 0.0 and e10 == 0.0:
        return bits.copy()
    rng = np.random.default_rng(seed)
    u = rng.random(bits.size)
    flip = np.where(bits == 0, u < e01, u < e10)
    return bits ^ flip.astype(np.int8)


def qg_z_from_bits(bits: np.ndarray) -> float:
    """qg_Z = 2 p0 - 1 from a 0/1 shot record."""
    bits = np.asarray(bits, dtype=np.int8)
    if bits.size == 0:
        raise ValueError("bits must contain at least one shot.")
    return float(1.0 - 2.0 * np.mean(bits))


def theta_qga_from_bits(bits: np.ndarray) -> float:
    """Polar angle in qga from a Z-basis shot record."""
    qg_z = float(np.clip(qg_z_from_bits(bits), -1.0, 1.0))
    return qga_from_radians(math.acos(qg_z))


def corrected_qg_z_from_bits(bits: np.ndarray, e01: float, e10: float) -> float:
    """Invert the affine readout map on a shot record."""
    _check_readout(e01, e10)
    raw_m = 1000.0 * qg_z_from_bits(bits)
    return float(np.clip(invert_readout(raw_m, e01, e10) / 1000.0, -1.0, 1.0))


def corrected_theta_qga_from_bits(bits: np.ndarray, e01: float, e10: float) -> float:
    """Polar angle in qga after affine readout inversion."""
    qg_z = corrected_qg_z_from_bits(bits, e01, e10)
    return qga_from_radians(math.acos(qg_z))


def bootstrap_theta_qga(
    bits: np.ndarray,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    e01: float = 0.0,
    e10: float = 0.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Bootstrap the angle estimator by resampling the shot record."""
    bits = np.asarray(bits, dtype=np.int8)
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}.")
    rng = np.random.default_rng(seed)
    out = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        sample = bits[rng.integers(0, bits.size, bits.size)]
        out[index] = corrected_theta_qga_from_bits(sample, e01, e10)
    return out


def shot_angle_audit(
    theta_qga: float,
    shots: int = DEFAULT_SHOTS,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    e01: float = 0.0,
    e10: float = 0.0,
    seed: Optional[int] = None,
    readout_seed: Optional[int] = None,
    bootstrap_seed: Optional[int] = None,
) -> Dict[str, float]:
    """Run one Aer shot record and compare raw and readout-corrected readings."""
    _check_readout(e01, e10)
    memory = aer_z_memory(theta_qga, shots=shots, seed=seed)
    observed = apply_readout_confusion(memory, e01=e01, e10=e10, seed=readout_seed)

    raw_qg_z = qg_z_from_bits(observed)
    corrected_qg_z = corrected_qg_z_from_bits(observed, e01, e10)
    raw_theta = qga_from_radians(math.acos(float(np.clip(raw_qg_z, -1.0, 1.0))))
    corrected_theta = qga_from_radians(math.acos(float(np.clip(corrected_qg_z, -1.0, 1.0))))

    raw_boot = bootstrap_theta_qga(observed, n_bootstrap, 0.0, 0.0, bootstrap_seed)
    corrected_boot = bootstrap_theta_qga(
        observed,
        n_bootstrap,
        e01,
        e10,
        None if bootstrap_seed is None else bootstrap_seed + 1,
    )

    k0 = int(np.sum(observed == 0))
    raw_interval = wilson_qg_estimate(k0, shots)
    corrected_low = float(np.clip(invert_readout(1000.0 * raw_interval.low, e01, e10) / 1000.0, -1.0, 1.0))
    corrected_high = float(np.clip(invert_readout(1000.0 * raw_interval.high, e01, e10) / 1000.0, -1.0, 1.0))

    raw_bias = raw_theta - theta_qga
    corrected_bias = corrected_theta - theta_qga
    return {
        "theta_qga": float(theta_qga),
        "shots": int(shots),
        "n_bootstrap": int(n_bootstrap),
        "e01": float(e01),
        "e10": float(e10),
        "qg_z_raw": raw_qg_z,
        "mqg_raw": 1000.0 * raw_qg_z,
        "qga_raw": raw_theta,
        "qg_z_corrected": corrected_qg_z,
        "mqg_corrected": 1000.0 * corrected_qg_z,
        "qga_corrected": corrected_theta,
        "raw_bias_qga": raw_bias,
        "corrected_bias_qga": corrected_bias,
        "bias_reduction_qga": abs(raw_bias) - abs(corrected_bias),
        "raw_bootstrap_std_qga": float(np.std(raw_boot, ddof=1)),
        "corrected_bootstrap_std_qga": float(np.std(corrected_boot, ddof=1)),
        "raw_interval_low_qg_z": float(raw_interval.low),
        "raw_interval_high_qg_z": float(raw_interval.high),
        "corrected_interval_low_qg_z": corrected_low,
        "corrected_interval_high_qg_z": corrected_high,
        "raw_covers": bool(raw_interval.low <= math.cos(radians_from_qga(theta_qga)) <= raw_interval.high),
        "corrected_covers": bool(
            corrected_low <= math.cos(radians_from_qga(theta_qga)) <= corrected_high
        ),
        "readout_shift_mqg": float(readout_affine(1000.0 * math.cos(radians_from_qga(theta_qga)), e01, e10) - 1000.0 * math.cos(radians_from_qga(theta_qga))),
    }


def theta_qga_from_qg_z(qg_z: float) -> float:
    """Polar angle in qga from a qg_Z value, clipped to [-1, 1]."""
    return qga_from_radians(math.acos(float(np.clip(qg_z, -1.0, 1.0))))


def zne_qg_z(memories, orders=(1.0, 2.0, 3.0)) -> float:
    """Richardson extrapolation of qg_Z from one shot record per noise order."""
    weights = zne_weights(orders)
    if len(memories) != weights.size:
        raise ValueError("memories and orders must have the same length.")
    estimates = np.asarray([qg_z_from_bits(memory) for memory in memories], dtype=float)
    return float(np.dot(weights, estimates))


def bootstrap_qg_z(
    memory: np.ndarray,
    shots: int,
    n_bootstrap: int,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Bootstrap qg_Z from one shot record at a fixed shot count."""
    bits = np.asarray(memory, dtype=np.int8)
    if shots < 1:
        raise ValueError(f"shots must be positive, got {shots}.")
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}.")
    rng = np.random.default_rng(seed)
    out = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        out[index] = qg_z_from_bits(bits[rng.integers(0, bits.size, shots)])
    return out


def bootstrap_zne_qg_z(
    memories,
    allocation,
    n_bootstrap: int,
    seed: Optional[int] = None,
    orders=(1.0, 2.0, 3.0),
) -> np.ndarray:
    """Bootstrap a Richardson-extrapolated qg_Z with a fixed shot allocation."""
    weights = zne_weights(orders)
    if len(memories) != weights.size or len(allocation) != weights.size:
        raise ValueError("memories, allocation and orders must have the same length.")
    if any(int(shots) < 1 for shots in allocation):
        raise ValueError("every allocation entry must be positive.")
    if n_bootstrap < 1:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}.")
    rng = np.random.default_rng(seed)
    bits = [np.asarray(memory, dtype=np.int8) for memory in memories]
    out = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        estimates = np.empty(weights.size, dtype=float)
        for position, (memory, shots) in enumerate(zip(bits, allocation)):
            estimates[position] = qg_z_from_bits(
                memory[rng.integers(0, memory.size, int(shots))]
            )
        out[index] = float(np.dot(weights, estimates))
    return out
